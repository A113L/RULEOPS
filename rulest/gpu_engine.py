"""
Single-GPU OpenCL engine: kernel compile/cache/retry, bloom-filter build and
upload, and the single-rule / rule-chain search kernels launches. Also owns
driver-hang recovery (kernel build timeout + retry with the optimizer
disabled, and full context recreation after a fatal kernel error).
"""
import time
import shutil
import random
import bisect
import os
import sys
import threading
import itertools
import warnings
from collections import Counter, defaultdict

import numpy as np
import pyopencl as cl
from tqdm import tqdm

from .common import (
    log_info, log_warn, log_error, log_debug, bold, green, cyan, _kb,
    STANDARD_PROGRESS_BAR_FORMAT,
    fnv1a_32, HashcatRuleValidator, _fmt_speed, _stage_s_speed_postfix, set_global_seed,
    MAX_WORD_LEN, MAX_RULE_LEN, MAX_OUTPUT_LEN, MAX_CHAIN_STRING_LEN,
    MAX_HASHCAT_CHAIN, BLOOM_HASH_FUNCTIONS, HOT_RULE_RATIO,
    MAX_ATTEMPTS_MULTIPLIER, _BLOOM_ALREADY_ON_GPU,
    FNV1A_SEED1, FNV1A_SEED2, SPECIAL_CHARS_TOP, SPECIAL_CHARS_CORE, LEET_OPS, split_rule_chain,
)
from .devices import estimate_free_vram, get_max_allocation, get_device_by_spec
from .a_string_family import (
    DEFAULT_STAGE_S_A_STRING_MAX_RULES,
    pack_a_string_rule_batch,
)
from .chain_pool import (
    collect_atomic_rule_tokens, build_chain_sequence_indices,
)
from .hashing import table_size_for_count
from .token_strip import _OffsetRuleBuffer
from .kernel_source import GPU_KERNEL_TEMPLATE
from .stage_s_gpu import (
    build_stage_s_gpu_manifest, build_stage_s_date_manifest,
    count_stage_s_fixed_sequences, iter_stage_s_fixed_sequences,
)
from .validation_workers import validate_stage2_candidates
from . import state
from .progress import ActivityHeartbeat  # CELF_PROGRESS_DIAGNOSTICS_PATCH_V2
from .celf_utils import target_ids_from_seen_words
from .profiling import GpuPhaseProfile
from utilities.hashcat_rule_validation import (
    parse_hashcat_rule, contains_a_string_operator,
)

class _KernelBuildTimeout(Exception):
    """Raised by GPUEngine._safe_build_program when the OpenCL driver's
    build() call doesn't return within the watchdog timeout."""
    pass


def _read_opencl_buffer(queue, device_buffer, host_array):
    """Read a device buffer into an exactly-sized, contiguous NumPy array.

    PyOpenCL's buffer-to-host ``enqueue_copy`` overload infers the transfer
    size from ``host_array.nbytes``.  It does not accept ``byte_count`` (that
    keyword belongs to the buffer-to-buffer overload), so callers must size
    the destination array to the number of bytes they want to read.
    """
    if not isinstance(host_array, np.ndarray):
        raise TypeError("host_array must be a NumPy ndarray")
    if not host_array.flags.c_contiguous or not host_array.flags.writeable:
        raise ValueError("host_array must be writable and C-contiguous")
    event = cl.enqueue_copy(queue, host_array, device_buffer)
    if event is not None:
        event.wait()
    return host_array


class GPUEngine:
    def __init__(self, params):
        self.params = params
        # Re-applies the run's --seed inside this GPUEngine. Redundant with
        # cli.main()'s own set_global_seed() call in the single-GPU/main-
        # process case, but required in multi-GPU mode: each device's
        # GPUEngine is built from scratch inside its own spawned worker
        # process (see gpu_worker._gpu_worker_entry), which does not inherit
        # the parent's already-seeded `random`/numpy RNG state — only
        # `params` (passed explicitly as a process argument) crosses that
        # boundary. A no-op when RNG_SEED is None (default/legacy behavior).
        set_global_seed(params.get('RNG_SEED'))
        self.context = self.queue = self.device = self.program = None
        self.max_work_group_size = 512
        self.local_work_size = params.get('LOCAL_WORK_SIZE', 512)
        self.bloom_buf = None
        self.bloom_np = None
        self.rule_index = {}
        self._gpu_rules = []
        self._rules_version = 0
        self.kernel_single = None
        self.kernel_a_string = None
        self.kernel_a_string_generate = None
        self.kernel_stage2_generate = None
        self.kernel_stage2_compact = None
        self.kernel_stage_s_generate = None
        self.kernel_stage_s_dates = None
        self.kernel_chain = None
        self.kernel_chain_count = None
        self.kernel_bloom = None
        self.kernel_verify = None
        self.kernel_celf_score = None
        self.kernel_celf_clear = None
        self.kernel_celf_compact = None
        self.kernel_celf_build_target_table = None
        self.kernel_celf_build_occupied_bitmap = None
        self.kernel_celf_gather_target_ids = None
        self.kernel_celf_clear_target_ids = None
        self._consecutive_errors = 0
        self._MAX_CONSECUTIVE_ERRORS = 5
        self._cached_free_vram = None
        self._cached_max_alloc = None
        self.disabled = False  # set True if a kernel build hangs/times out — this
                                # device's driver may be stuck holding an internal
                                # lock, so we stop issuing further work to it rather
                                # than risk every subsequent call blocking forever.
        self._program_cache = {}  # MAX_CHAIN_DEPTH -> compiled program + reusable kernel handles
        self._rules_buf = None
        self._rules_offsets_buf = None
        self._rules_lengths_buf = None
        self._rules_buf_key = None
        self._bloom_recovery_fn = None
        self._bloom_target_owner = None  # pins attached TARGET while recovery callback exists
        self._compiled_depth = None   # track compiled MAX_CHAIN_DEPTH
        self._base_words_precomputed = None  # (wf, wo, wl)
        self._base_words_owner = None  # pins SharedWordList while wf exports its mmap
        self._base_word_device_buffers = None  # full BASE resident on GPU for exact batch verification
        self._base_word_device_cache_key = None
        self._celf_target_hashes_buf = None
        self._celf_slot_target_ids_buf = None
        self._celf_target_slots_buf = None
        self._celf_occupied_buf = None
        self._celf_active_buf = None
        self._celf_target_bytes_buf = None
        self._celf_target_offsets_buf = None
        self._celf_target_lengths_buf = None
        self._celf_target_count = 0
        self._celf_table_size = self._celf_table_mask = self._celf_bitmap_words = 0
        self._celf_targets = []
        self._celf_candidate_rules = []
        self._celf_candidate_index = {}
        self._celf_candidate_count = 0
        self._celf_last_exact_indices = None
        self._last_generated_atomic_rules = None
        self._celf_last_exact_row = None
        self._celf_last_exact_generation = 0
        self._celf_winner_snapshot_valid = False
        self._celf_winner_snapshot_version = None
        self._celf_winner_snapshot_generation = 0
        self._celf_seen_epochs_buf = None
        self._celf_winner_seen_buf = None
        self._celf_winner_epochs_buf = None
        self._celf_winner_ids_buf = None
        self._celf_winner_count_buf = None
        self._celf_winner_count_host = np.zeros(1, dtype=np.int32)
        self._celf_winner_ids_host = np.zeros(0, dtype=np.int32)
        self._celf_seen_epoch = 0
        # Epoch-based first-touch clearing is experimental. It can reduce
        # memset traffic, but an OpenCL driver/kernel race can make the exact
        # gain counter disagree with both the winner bitmap and the recording
        # pass. Keep the deterministic full-clear path as the default; users
        # may opt in to the epoch path for controlled A/B testing.
        self._celf_lazy_bitmap_init = str(
            params.get("CELF_LAZY_BITMAP_INIT", os.environ.get("RULEST_CELF_LAZY_BITMAP_INIT", "0"))
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._celf_pending_clear_buffers = []
        self._celf_pending_clear_host_arrays = []
        self._celf_clear_slots_buf = None
        self._celf_kernel_dispatch_totals = {
            "total": 0, "score": 0, "winner_compaction": 0, "clear": 0,
        }
        self._celf_kernel_dispatch_last = {
            "total": 0, "score": 0, "winner_compaction": 0, "clear": 0,
        }
        self._celf_profile = {
            "calls": 0, "batch_calls": 0, "singleton_calls": 0, "candidate_scores": 0,
            "wall_s": 0.0, "host_enqueue_s": 0.0, "host_alloc_s": 0.0, "wait_wall_s": 0.0,
            "kernel_gpu_s": 0.0, "h2d_gpu_s": 0.0, "fill_gpu_s": 0.0,
            "readback_gpu_s": 0.0, "exact_record_s": 0.0,
            "winner_bitmap_calls": 0, "winner_bitmap_bytes": 0, "winner_bitmap_wall_s": 0.0,
            "winner_snapshot_calls": 0, "winner_snapshot_bytes": 0, "winner_snapshot_wall_s": 0.0,
            "winner_compaction_calls": 0, "winner_compaction_bytes": 0, "winner_compaction_wall_s": 0.0,
            "seen_clear_calls": 0, "seen_clear_bytes": 0, "seen_clear_gpu_s": 0.0,
            "upper_calls": 0, "upper_candidates": 0, "upper_singletons": 0,
            "exact_calls": 0, "exact_candidates": 0, "exact_singletons": 0,
            "record_calls": 0, "record_candidates": 0, "record_singletons": 0,
        }
        self._celf_last_exact_indices = None
        self._celf_base_words_buf = None
        self._celf_base_offsets_buf = None
        self._celf_base_lengths_buf = None
        self._celf_word_flat_upload_buf = None
        self._celf_word_offsets_upload_buf = None
        self._celf_word_lengths_upload_buf = None
        self._celf_words_resident = False

    @property
    def gpu_rules(self):
        return self._gpu_rules

    @gpu_rules.setter
    def gpu_rules(self, value):
        # Any wholesale replacement of the rule list bumps the version
        # counter so _get_rules_buffers() can detect the change with a
        # cheap (int, int) comparison instead of materializing/comparing a
        # tuple() of the whole (~thousands-of-rules) list on every kernel
        # launch.
        self._gpu_rules = value
        self._rules_version += 1

    def get_free_vram(self): return estimate_free_vram(self.device)
    def get_max_allocation(self): return get_max_allocation(self.device)

    def _refresh_cached_limits(self):
        self._cached_free_vram = estimate_free_vram(self.device)
        self._cached_max_alloc = get_max_allocation(self.device)

    def safe_output_buffer_size(self, words_count, chains_count):
        fv = self._cached_free_vram or self.get_free_vram()
        ma = self._cached_max_alloc or self.get_max_allocation()
        avail = min(fv, ma) - 5*1024**2
        # Must match the kernel constant MAX_CHAINS_TO_FIND = MAX_SAFE_RESULTS_PER_BATCH;
        # do NOT cap below that value or the kernel will write past the end of fo.
        return max(1, min(avail//MAX_CHAIN_STRING_LEN,
                          self.params['MAX_SAFE_RESULTS_PER_BATCH'],
                          words_count*chains_count))

    def initialize_gpu(self, device_spec):
        try:
            self.device = get_device_by_spec(device_spec)
            self.context = cl.Context([self.device])
            self.queue = cl.CommandQueue(self.context, properties=(cl.command_queue_properties.PROFILING_ENABLE if os.environ.get("RULEST_CELF_PROFILE") == "1" else 0))
            self.max_work_group_size = self.device.get_info(cl.device_info.MAX_WORK_GROUP_SIZE)
            self.local_work_size = min(self.local_work_size, self.max_work_group_size)
            while self.max_work_group_size % self.local_work_size != 0 and self.local_work_size > 32:
                self.local_work_size //= 2
            self._refresh_cached_limits()
            log_info(f"[GPU]  {bold(self.device.name.strip())}")
            vgb = self._cached_free_vram/1024**3
            log_debug(f"       WGS={self.local_work_size}, VRAM budget~{vgb:.1f}GB (98% of reported global memory), CU={self.device.get_info(cl.device_info.MAX_COMPUTE_UNITS)}")
            return True
        except Exception as e: log_error(f"GPU init failed: {e}"); return False

    def compile_kernel(self, force=False):
        current_depth = self.params.get('MAX_CHAIN_DEPTH', 2)
        if not force and self.program is not None and self._compiled_depth == current_depth:
            log_debug("kernel already compiled with same depth")
            return self.program
        # Reuse a previously-built program for this exact depth if we have
        # one cached. The pipeline flips MAX_CHAIN_DEPTH back and forth
        # (e.g. Stage2 depth -> Seed-pass depth -> back to Stage2 depth), so
        # this avoids re-triggering a slow/flaky driver compile — a real fix
        # for the "hang after seed pass" case, since the Stage 2 recompile is
        # very often just reusing what was already built at pipeline start.
        cached = self._program_cache.get(current_depth)
        if cached is not None:
            (self.program, self.kernel_single, self.kernel_chain, self.kernel_bloom,
             self.kernel_verify, self.kernel_celf_score, self.kernel_celf_clear,
             self.kernel_celf_compact, self.kernel_celf_build_target_table,
             self.kernel_celf_build_occupied_bitmap, self.kernel_celf_gather_target_ids,
             self.kernel_celf_clear_target_ids) = cached
            self.kernel_chain_count = getattr(self.program, 'count_rule_chains_gpu', None)
            self.kernel_a_string = getattr(self.program, 'find_a_string_rules_gpu', None)
            self.kernel_a_string_generate = getattr(self.program, 'generate_a_string_rules_gpu', None)
            self.kernel_stage2_generate = getattr(self.program, 'generate_stage2_chains_gpu', None)
            self.kernel_stage2_compact = getattr(self.program, 'compact_stage2_positive_chains', None)
            self.kernel_stage_s_generate = getattr(self.program, 'generate_stage_s_seed_batch_gpu', None)
            self.kernel_stage_s_dates = getattr(self.program, 'generate_stage_s_date_batch_gpu', None)
            self._compiled_depth = current_depth
            log_info(f"[GPU]  Reusing cached kernel for depth {current_depth} (skipping rebuild)")
            return self.program
        if self.program:
            log_info(f"[GPU]  Recompiling kernel for depth {current_depth} (was {self._compiled_depth})")
        else:
            log_info("[GPU]  Compiling kernel ...")
        try:
            src = GPU_KERNEL_TEMPLATE.format(
                BLOOM_FILTER_SIZE=self.params['BLOOM_FILTER_SIZE'],
                BLOOM_NUM_SHARDS=self.params['BLOOM_NUM_SHARDS'],
                BLOOM_SHARD_BITS=self.params['BLOOM_SHARD_BITS'],
                BLOOM_SHARD_BYTES=self.params['BLOOM_SHARD_BYTES'],
                MAX_SAFE_RESULTS_PER_BATCH=self.params['MAX_SAFE_RESULTS_PER_BATCH'],
                MAX_CHAIN_DEPTH=current_depth,
                MAX_CHAIN_STRING_LEN=MAX_CHAIN_STRING_LEN,
                MAX_WORD_LEN=MAX_WORD_LEN,
                MAX_RULE_LEN=MAX_RULE_LEN,
                MAX_OUTPUT_LEN=MAX_OUTPUT_LEN,
                BLOOM_HASH_FUNCTIONS=BLOOM_HASH_FUNCTIONS,
            )
        except Exception as e:
            log_error(f"Kernel compile failed: {e}")
            return None

        dev_name = self.device.name.strip() if self.device else "device"
        prog = None
        try:
            prog = self._safe_build_program(src, timeout=180)
        except _KernelBuildTimeout:
            # Many Intel NEO / iGPU driver hangs are caused by the optimizer
            # choking on a particular kernel rather than the device being
            # truly broken. Give it one real second chance on a brand-new
            # context (the old one may still have a build stuck inside it)
            # with the optimizer disabled — this is a well-known practical
            # workaround for exactly this class of hang.
            log_warn(f"[GPU]  Build stalled on {dev_name} — retrying once on a fresh context "
                     f"with the optimizer disabled (-cl-opt-disable)")
            if self._recreate_context():
                try:
                    prog = self._safe_build_program(src, timeout=120, build_options=['-cl-opt-disable'])
                except _KernelBuildTimeout:
                    prog = None
                except Exception as e:
                    log_error(f"[GPU]  Retry build failed on {dev_name}: {e}")
                    prog = None
            else:
                prog = None
        except Exception as e:
            log_error(f"Kernel compile failed: {e}")
            return None

        if prog is None:
            log_error(f"[GPU]  Disabling {dev_name} after repeated build failure/hang")
            self.disabled = True
            self.context = None
            self.queue = None
            self.program = self.kernel_single = self.kernel_a_string = self.kernel_a_string_generate = self.kernel_stage2_generate = self.kernel_stage2_compact = self.kernel_stage_s_generate = self.kernel_stage_s_dates = self.kernel_chain = self.kernel_chain_count = self.kernel_bloom = self.kernel_verify = None
            self.kernel_celf_score = self.kernel_celf_clear = None
            self.kernel_celf_compact = None
            self.kernel_celf_build_target_table = None
            self.kernel_celf_build_occupied_bitmap = None
            self.kernel_celf_gather_target_ids = None
            self.kernel_celf_clear_target_ids = None
            return None

        self.program = prog
        self.kernel_single = prog.find_single_rules_gpu
        self.kernel_a_string = prog.find_a_string_rules_gpu
        self.kernel_a_string_generate = getattr(prog, 'generate_a_string_rules_gpu', None)
        self.kernel_stage2_generate = getattr(prog, 'generate_stage2_chains_gpu', None)
        self.kernel_stage2_compact = getattr(prog, 'compact_stage2_positive_chains', None)
        self.kernel_stage_s_generate = getattr(prog, 'generate_stage_s_seed_batch_gpu', None)
        self.kernel_stage_s_dates = getattr(prog, 'generate_stage_s_date_batch_gpu', None)
        self.kernel_chain = prog.find_rule_chains_gpu
        self.kernel_chain_count = prog.count_rule_chains_gpu
        self.kernel_bloom = prog.build_bloom_filter_gpu
        self.kernel_verify = prog.verify_pairs_gpu
        self.kernel_celf_score = prog.celf_score_chains_gpu
        self.kernel_celf_clear = prog.celf_clear_active_slots
        self.kernel_celf_compact = prog.celf_compact_seen_bitmap
        self.kernel_celf_build_target_table = prog.celf_build_target_hash_table
        self.kernel_celf_build_occupied_bitmap = prog.celf_build_occupied_bitmap
        self.kernel_celf_gather_target_ids = prog.celf_gather_target_ids
        self.kernel_celf_clear_target_ids = prog.celf_clear_active_target_ids
        self._compiled_depth = current_depth
        self._program_cache[current_depth] = (
            prog, self.kernel_single, self.kernel_chain, self.kernel_bloom,
            self.kernel_verify, self.kernel_celf_score, self.kernel_celf_clear,
            self.kernel_celf_compact, self.kernel_celf_build_target_table,
            self.kernel_celf_build_occupied_bitmap, self.kernel_celf_gather_target_ids,
            self.kernel_celf_clear_target_ids,
        )
        log_info("[GPU]  Kernel compiled successfully")
        return prog

    def _recreate_context(self):
        """Create a fresh OpenCL context/queue on the same device, abandoning
        a previous one that may still have a build stuck inside it. Clears
        buffer/kernel state tied to the old context since it's no longer
        valid to use."""
        try:
            self._release_base_word_device_buffers()
            self.context = cl.Context([self.device])
            self.queue = cl.CommandQueue(self.context, properties=(cl.command_queue_properties.PROFILING_ENABLE if os.environ.get("RULEST_CELF_PROFILE") == "1" else 0))
            for buf in [self.bloom_buf, self._rules_buf, self._rules_offsets_buf, self._rules_lengths_buf]:
                if buf is not None:
                    try: buf.release()
                    except Exception: pass
            self.bloom_buf = self._rules_buf = self._rules_offsets_buf = self._rules_lengths_buf = None
            self._rules_buf_key = None
            self.gpu_rules = []
            self.rule_index = {}
            self.program = self.kernel_single = self.kernel_a_string = self.kernel_a_string_generate = self.kernel_stage2_generate = self.kernel_stage2_compact = self.kernel_stage_s_generate = self.kernel_stage_s_dates = self.kernel_chain = self.kernel_chain_count = self.kernel_bloom = self.kernel_verify = None
            self.kernel_celf_score = self.kernel_celf_clear = None
            self.kernel_celf_compact = None
            self.kernel_celf_build_target_table = None
            self.kernel_celf_build_occupied_bitmap = None
            self.kernel_celf_gather_target_ids = None
            self.kernel_celf_clear_target_ids = None
            self._program_cache = {}  # programs from the old context are invalid
            return True
        except Exception as e:
            log_error(f"[GPU]  Failed to create fresh context for retry: {e}")
            return False

    def _reset_gpu(self, error):
        log_warn(f"[GPU] Fatal kernel error: {error} — resetting context")
        self._release_base_word_device_buffers()
        # Release all buffers
        for buf in [self.bloom_buf, self._rules_buf, self._rules_offsets_buf, self._rules_lengths_buf]:
            if buf is not None:
                try: buf.release()
                except Exception: pass
        if self.queue is not None:
            try: self.queue.finish()
            except Exception: pass
        # Clear state
        self.bloom_buf = self._rules_buf = self._rules_offsets_buf = self._rules_lengths_buf = None
        self._rules_buf_key = None  # force re-upload of rules after reset
        self.program = self.kernel_single = self.kernel_a_string = self.kernel_a_string_generate = self.kernel_stage2_generate = self.kernel_stage2_compact = self.kernel_stage_s_generate = self.kernel_stage_s_dates = self.kernel_chain = self.kernel_chain_count = self.kernel_bloom = self.kernel_verify = None
        self.kernel_celf_score = self.kernel_celf_clear = None
        self.kernel_celf_compact = None
        self.kernel_celf_build_target_table = None
        self.kernel_celf_build_occupied_bitmap = None
        self.kernel_celf_gather_target_ids = None
        self.kernel_celf_clear_target_ids = None
        self._program_cache = {}  # programs from the old context are invalid
        self.context = None
        self.queue = None
        self.gpu_rules = []
        self.rule_index = {}
        self._rules_buf_key = None
        # Recreate — NVIDIA OpenCL on Windows needs ~1-2 s to exit TDR/error state
        for attempt in range(3):
            try:
                time.sleep(1.5)
                self.context = cl.Context([self.device])
                self.queue = cl.CommandQueue(self.context, properties=(cl.command_queue_properties.PROFILING_ENABLE if os.environ.get("RULEST_CELF_PROFILE") == "1" else 0))
                if not self.compile_kernel(force=True):
                    return False
                if self._bloom_recovery_fn:
                    bf = self._bloom_recovery_fn()
                    self.upload_bloom_filter(bf)
                elif self.bloom_np is not None:
                    self.upload_bloom_filter(self.bloom_np)
                return True
            except Exception as exc:
                log_error(f"Reset failed (attempt {attempt+1}/3): {exc}")
                self.context = None
                self.queue = None
        return False

    def _safe_queue_finish(self):
        if self.queue is None: return False
        res = []
        def fin():
            try:
                self.queue.finish()
                res.append(True)
            except Exception:
                res.append(False)
        t = threading.Thread(target=fin, daemon=True); t.start()
        t.join(timeout=90)
        if t.is_alive(): return False
        return bool(res) and res[0]

    def _safe_build_program(self, src, timeout=180, build_options=None):
        """Build an OpenCL program on a watchdog thread so a driver-level
        compile hang (seen on some multi-GPU / laptop-hybrid setups) can't
        freeze the whole run forever. Mirrors _safe_queue_finish's pattern:
        if the build thread is still alive after `timeout` seconds, we give
        up on it (the thread is left as a daemon and abandoned — OpenCL
        offers no safe way to cancel an in-flight build) and return None so
        the caller can fail gracefully instead of hanging at "100%"."""
        prog = cl.Program(self.context, src)
        result = {}
        def do_build():
            try:
                # pyopencl.CompilerWarning fires whenever the driver's build
                # log is non-empty, even on a build that fully succeeded --
                # e.g. NVIDIA's compiler notes that it overrode `noinline`
                # on every `__kernel`-decorated function (expected: kernels
                # are host-callable entry points and can never be inlined
                # away, so the driver's own optimizer hint there is a no-op
                # notice, not a problem). That is benign/expected on every
                # build on this driver, so it is silenced here specifically
                # -- scoped to just this build() call, inside the watchdog
                # thread, so a real compiler ERROR still raises normally
                # (build() raises cl.RuntimeError on failure regardless of
                # this filter) and warnings from unrelated code elsewhere
                # are untouched.
                with warnings.catch_warnings():
                    # getattr fallback: pyopencl has defined CompilerWarning
                    # since well before any version Rulest supports, but
                    # fall back to the generic UserWarning base rather than
                    # raising AttributeError if a future/older pyopencl ever
                    # renames it.
                    warnings.simplefilter(
                        "ignore", category=getattr(cl, "CompilerWarning", UserWarning)
                    )
                    prog.build(options=build_options or [])
                result['ok'] = True
            except Exception as e:
                result['ok'] = False
                result['err'] = e
        t = threading.Thread(target=do_build, daemon=True)
        t.start()
        t.join(timeout=timeout)
        if t.is_alive():
            raise _KernelBuildTimeout(f"build did not return within {timeout}s")
        if not result.get('ok'):
            raise result.get('err', RuntimeError("kernel build failed"))
        return prog

    def generate_bloom_filter(self, target_words):
        total_bytes = self.params['BLOOM_NUM_SHARDS'] * self.params['BLOOM_SHARD_BYTES']
        bf = np.zeros(total_bytes, dtype=np.uint8)
        log_info(f"[BLOOM] CPU build: {total_bytes//1024//1024}MB, {len(target_words):,} words, {self.params['BLOOM_NUM_SHARDS']} shard(s)")
        shard_bits = self.params['BLOOM_SHARD_BITS']
        shard_bytes = self.params['BLOOM_SHARD_BYTES']
        ns = self.params['BLOOM_NUM_SHARDS']
        ncols = shutil.get_terminal_size((80,24)).columns
        for w in tqdm(target_words, desc=green("  Bloom filter"), unit="word", ncols=ncols, leave=False,
                      bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}]"):
            wb = w.encode('latin-1')
            for s in range(ns):
                seed1 = (FNV1A_SEED1 + s) & 0xFFFFFFFF
                seed2 = (FNV1A_SEED2 + s) & 0xFFFFFFFF
                h1 = fnv1a_32(wb, seed1); h2 = fnv1a_32(wb, seed2)
                for i in range(BLOOM_HASH_FUNCTIONS):
                    idx = (h1 + i*h2) % shard_bits
                    byte_off = s*shard_bytes + (idx//8)
                    bf[byte_off] |= 1 << (idx%8)
        return bf

    def generate_bloom_filter_gpu(self, target_words):
        ns = self.params['BLOOM_NUM_SHARDS']
        shard_bytes = self.params['BLOOM_SHARD_BYTES']
        total_bytes = ns * shard_bytes
        nw = len(target_words)
        if not self.context or not self.program or not self.kernel_bloom:
            reason = ("no GPU context" if not self.context else
                      "kernel not compiled" if not self.program else
                      "bloom kernel missing after compile")
            log_warn(f"[BLOOM] GPU not ready ({reason}) — falling back to CPU build")
            return self.generate_bloom_filter(target_words)
        log_info(f"[BLOOM] GPU build: {total_bytes//1024//1024}MB, {nw} words, {ns} shards")
        mf = cl.mem_flags
        bufs = []
        _profile = GpuPhaseProfile() if os.environ.get("RULEST_CELF_PROFILE") == "1" else None
        self._last_gpu_phase_profile = _profile
        _alloc_t0 = time.perf_counter() if _profile is not None else None
        try:
            wf, wo, wl = self._flatten(target_words)
            words_buf = cl.Buffer(self.context, mf.READ_ONLY|mf.COPY_HOST_PTR, hostbuf=wf)
            offsets_buf = cl.Buffer(self.context, mf.READ_ONLY|mf.COPY_HOST_PTR, hostbuf=wo)
            lengths_buf = cl.Buffer(self.context, mf.READ_ONLY|mf.COPY_HOST_PTR, hostbuf=wl)
            bufs.extend([words_buf, offsets_buf, lengths_buf])
            bf_int32_size = (total_bytes + 3)//4
            bf_init = np.zeros(bf_int32_size, dtype=np.int32)
            bf_buf = cl.Buffer(self.context, mf.READ_WRITE|mf.COPY_HOST_PTR, hostbuf=bf_init)
            bufs.append(bf_buf)  # register for cleanup on exception; removed below on success
            if _profile is not None:
                _host_alloc_s = time.perf_counter() - _alloc_t0
                _enqueue_t0 = time.perf_counter()
            gs = ((nw + self.local_work_size - 1) // self.local_work_size) * self.local_work_size
            self.kernel_bloom.set_args(words_buf, offsets_buf, lengths_buf, np.int32(nw), bf_buf)
            kev = cl.enqueue_nd_range_kernel(self.queue, self.kernel_bloom, (gs,), (self.local_work_size,))
            if _profile is not None:
                _host_enqueue_s = time.perf_counter() - _enqueue_t0
                _wait_t0 = time.perf_counter()
            if not self._safe_queue_finish(): raise RuntimeError("queue finish timeout")
            if _profile is not None: _wait_wall_s = time.perf_counter() - _wait_t0
            # Verify the GPU actually wrote something non-trivial before trusting
            # this buffer. A bloom filter can legitimately have a very low fill
            # ratio (e.g. fill=0.001% on a large --bloom-mb with a small
            # wordlist), in which case the set bits are sparse and can easily
            # fall entirely outside a small sampled region — sampling only the
            # first few KB of a 256MB+ buffer produced false "all-zero"
            # positives and silently discarded valid GPU results every time.
            # Downloading the full buffer is a one-off cost (once per bloom
            # build, not per batch) and gives an exact answer instead of a
            # statistical guess.
            verify = np.empty(bf_int32_size, dtype=np.int32)
            dev = cl.enqueue_copy(self.queue, verify, bf_buf)
            if _profile is not None:
                _profile.add_call(items=nw, host_alloc=_host_alloc_s, host_enqueue=_host_enqueue_s,
                                   wait=_wait_wall_s, kernel_events=[kev], d2h_events=[dev])
            all_zero = np.count_nonzero(verify) == 0
            del verify
            if all_zero and nw > 0:
                log_warn("[BLOOM] GPU build all-zero -> fallback to CPU")
                raise RuntimeError("all-zero")
            if self.bloom_buf: self.bloom_buf.release()
            bufs.remove(bf_buf)  # hand ownership to self.bloom_buf; don't release in finally
            self.bloom_buf = bf_buf
            self.bloom_np = None
            # The recovery callback closes over TARGET. Keep its SharedWordList
            # owner explicitly so worker teardown can close the attached handles
            # in a deterministic order (callback first, then owner.close()).
            target_owner = target_words
            while hasattr(target_owner, "_words"):
                target_owner = target_owner._words
            self._bloom_target_owner = (
                target_owner if callable(getattr(target_owner, "close", None)) else None
            )
            self._bloom_recovery_fn = lambda: self.generate_bloom_filter(target_words)
            return _BLOOM_ALREADY_ON_GPU
        except Exception as exc:
            log_warn(f"[BLOOM] GPU build failed ({exc}) -> CPU")
            return self.generate_bloom_filter(target_words)
        finally:
            for b in bufs: b.release()

    def upload_bloom_filter(self, bf):
        if bf is _BLOOM_ALREADY_ON_GPU: return
        if self.bloom_buf: self.bloom_buf.release()
        self.bloom_np = bf
        self.bloom_buf = cl.Buffer(self.context, cl.mem_flags.READ_ONLY|cl.mem_flags.COPY_HOST_PTR, hostbuf=bf)

    def _flatten(self, items):
        """Flatten words without a second list of per-word byte objects.

        SharedWordList/contiguous WordListView instances expose the packed RAM
        buffer directly.  Other iterables use one exact-sized bytearray and
        fill it in place, avoiding ``enc = [word.encode(...) ...]`` plus
        ``b''.join(enc)`` which temporarily held two full copies.
        """
        if not items:
            return (
                np.array([], dtype=np.uint8),
                np.array([], dtype=np.int32),
                np.array([], dtype=np.int32),
            )
        shared_flatten = getattr(items, "numpy_flatten", None)
        if shared_flatten is not None:
            return shared_flatten()

        n = len(items)
        offsets = np.empty(n, dtype=np.int32)
        lengths = np.empty(n, dtype=np.int32)
        total = 0
        for i, word in enumerate(items):
            size = len(word.encode("latin-1"))
            lengths[i] = size
            total += size
        if total > 0x7FFFFFFF:
            raise OverflowError(
                "GPU word offsets use int32; this wordlist exceeds the 2 GiB limit"
            )
        flat = bytearray(total)
        position = 0
        for i, word in enumerate(items):
            encoded = word.encode("latin-1")
            offsets[i] = position
            flat[position:position + len(encoded)] = encoded
            position += len(encoded)
        return np.frombuffer(flat, dtype=np.uint8), offsets, lengths

    def prepare_words_data(self, words):
        wf,wo,wl = self._flatten(words)
        return dict(words_flat=wf, word_offsets=wo, word_lengths=wl, num_words=len(words), num_rules=len(self.gpu_rules))

    @staticmethod
    def _flatten_rule_items(items):
        """Pack rule source as UTF-8 so literal non-ASCII A operands survive."""
        if not items:
            return (np.array([], dtype=np.uint8),
                    np.array([], dtype=np.int32),
                    np.array([], dtype=np.int32))
        encoded_items = [str(rule).encode("utf-8", errors="surrogateescape") for rule in items]
        total = sum(map(len, encoded_items))
        if total > 0x7FFFFFFF:
            raise OverflowError("GPU rule offsets use int32; the rule pool exceeds the 2 GiB limit")
        offsets = np.empty(len(encoded_items), dtype=np.int32)
        lengths = np.empty(len(encoded_items), dtype=np.int32)
        flat = bytearray(total)
        position = 0
        for index, encoded in enumerate(encoded_items):
            offsets[index] = position
            lengths[index] = len(encoded)
            flat[position:position + len(encoded)] = encoded
            position += len(encoded)
        return np.frombuffer(flat, dtype=np.uint8), offsets, lengths

    def _get_rules_buffers(self, mf):
        # Cheap version-counter key instead of tuple(self.gpu_rules) — avoids
        # rebuilding + hashing/comparing a ~thousands-of-rules tuple on every
        # kernel launch. Bumped automatically by the gpu_rules setter above
        # whenever the rule list is wholesale-replaced.
        key = (self._rules_version, len(self._gpu_rules))
        if self._rules_buf_key != key:
            for attr in ('_rules_buf','_rules_offsets_buf','_rules_lengths_buf'):
                if getattr(self, attr): getattr(self, attr).release()
            rf,ro,rl = self._flatten_rule_items(self.gpu_rules)
            self._rules_buf = cl.Buffer(self.context, mf.READ_ONLY|mf.COPY_HOST_PTR, hostbuf=rf)
            self._rules_offsets_buf = cl.Buffer(self.context, mf.READ_ONLY|mf.COPY_HOST_PTR, hostbuf=ro)
            self._rules_lengths_buf = cl.Buffer(self.context, mf.READ_ONLY|mf.COPY_HOST_PTR, hostbuf=rl)
            self._rules_buf_key = key
        return self._rules_buf, self._rules_offsets_buf, self._rules_lengths_buf

    def _release_base_word_device_buffers(self):
        buffers = getattr(self, "_base_word_device_buffers", None)
        self._base_word_device_buffers = None
        self._base_word_device_cache_key = None
        if buffers:
            for buf in buffers:
                try:
                    buf.release()
                except Exception:
                    pass

    def _ensure_base_word_device_buffers(self):
        """Keep flattened BASE resident on the GPU when the memory budget allows.

        The resident buffers are shared by count-only chain sweeps, Stage-S
        single-rule batches and later chain verification. Keeping BASE on-device
        avoids re-uploading identical word bytes/offsets/lengths for every
        bounded kernel launch. If the device cannot safely fit BASE, callers
        retain their existing bounded host-to-device upload path.
        """
        cache_key = id(self._base_words_precomputed)
        if self._base_word_device_buffers and self._base_word_device_cache_key == cache_key:
            return True
        self._release_base_word_device_buffers()
        if not self.context or self._base_words_precomputed is None:
            return False

        arrays = tuple(self._base_words_precomputed)
        if not all(isinstance(arr, np.ndarray) and arr.flags.c_contiguous for arr in arrays):
            return False
        sizes = [int(arr.nbytes) for arr in arrays]
        total_bytes = sum(sizes)
        try:
            free_vram = int(self.get_free_vram())
            max_alloc = int(self.get_max_allocation())
        except Exception:
            return False
        # Keep a substantial reserve for the Bloom filter, rules, driver
        # workspaces and other active stages; never request a single object
        # larger than the device's reported maximum allocation.
        safe_budget = max(0, int(free_vram * 0.40) - 256 * 1024 * 1024)
        if total_bytes <= 0 or total_bytes > safe_budget or any(sz <= 0 or sz > max_alloc for sz in sizes):
            log_info(
                f"[GPU] BASE residency skipped ({total_bytes / 1024**2:.1f} MiB; "
                f"safe budget {safe_budget / 1024**2:.1f} MiB) — using bounded uploads"
            )
            return False

        buffers = []
        try:
            for arr in arrays:
                buffers.append(cl.Buffer(
                    self.context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                    hostbuf=arr,
                ))
            self._base_word_device_buffers = tuple(buffers)
            self._base_word_device_cache_key = cache_key
            log_info(
                f"[GPU] BASE resident on device: {total_bytes / 1024**2:.1f} MiB "
                "(one upload reused across kernel batches)"
            )
            return True
        except Exception as exc:
            for buf in buffers:
                try:
                    buf.release()
                except Exception:
                    pass
            log_warn(f"[GPU] Could not keep BASE resident ({exc}); using bounded uploads")
            return False

    def set_base_words(self, words):
        self._release_base_word_device_buffers()
        # Resolve the root owner of a lazy WordListView before replacing a cache.
        new_owner = words
        while hasattr(new_owner, "_words"):
            new_owner = new_owner._words
        previous_owner = getattr(self, "_base_words_owner", None)

        # Drop exported NumPy arrays before closing an old worker-side attachment.
        self._base_words_precomputed = None
        self._base_words_owner = None
        if (previous_owner is not None and previous_owner is not new_owner
                and callable(getattr(previous_owner, "close", None))):
            try:
                previous_owner.close()
            except Exception as exc:
                log_warn(f"[RAM] Could not close replaced wordlist attachment: {exc}")

        # _flatten() may return a zero-copy ndarray view over SharedWordList's
        # mmap. Keep the owning sequence on the engine (not on the ndarray)
        # until the view is released. WordListView is lazy and refers to its
        # parent via _words, so retain the underlying closeable owner.
        owner = new_owner
        if callable(getattr(owner, "close", None)):
            self._base_words_owner = owner

        try:
            self._base_words_precomputed = self._flatten(words)
        except Exception:
            self._base_words_owner = None
            raise
        return True

    def release_word_cache(self):
        """Release cached base-word views before releasing their SharedMemory owner.

        These arrays can directly export a SharedWordList mmap. The order is
        important: first drop all cached NumPy arrays, then drop the strong
        reference to the SharedWordList. In a spawned GPU worker this also
        ensures the worker's attached SharedMemory handles close deterministically.
        GPU buffers are separate and remain valid until their normal engine shutdown.
        """
        self._release_base_word_device_buffers()
        self._base_words_precomputed = None
        self._base_words_owner = None

    def release_run_references(self):
        """Release run-scoped SharedMemory views and attached wordlist owners.

        Drop exported NumPy arrays first, then clear the target-recovery closure,
        and only then close the attached/owned SharedWordList handles. The parent
        CLI may call close() again; SharedWordList.close() is idempotent.
        """
        base_owner = self._base_words_owner
        target_owner = self._bloom_target_owner

        # Order matters: GPU copies and NumPy's frombuffer() array can both
        # outlive the caller. Drop resident GPU buffers before the mmap owner.
        self._release_base_word_device_buffers()
        self._base_words_precomputed = None
        self._base_words_owner = None

        # The callback retains TARGET even after the caller drops its reference.
        self._bloom_recovery_fn = None
        self._bloom_target_owner = None

        seen = set()
        for owner in (base_owner, target_owner):
            if owner is None or id(owner) in seen:
                continue
            seen.add(id(owner))
            close = getattr(owner, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:
                    log_warn(f"[RAM] Could not close attached wordlist owner: {exc}")

    def get_word_batch_data(self, start, end):
        if self._base_words_precomputed is None:
            raise RuntimeError("Base words not precomputed — call set_base_words() first")
        full_wf, full_wo, full_wl = self._base_words_precomputed
        if start >= end or start >= len(full_wo):
            return dict(words_flat=np.array([], dtype=np.uint8),
                        word_offsets=np.array([], dtype=np.int32),
                        word_lengths=np.array([], dtype=np.int32),
                        num_words=0, num_rules=len(self.gpu_rules))
        end = min(end, len(full_wo))
        base_off = int(full_wo[start])
        end_off = int(full_wo[end-1]) + int(full_wl[end-1])
        wf = full_wf[base_off:end_off]
        wo = full_wo[start:end] - base_off
        wl = full_wl[start:end]
        return dict(words_flat=wf, word_offsets=wo, word_lengths=wl,
                    num_words=end-start, num_rules=len(self.gpu_rules))

    def process_all_words_single_rule(self, base_words, rules, bloom_filter, _silent=False,
                                       _shared_combos=None, _shared_lock=None, _position=None,
                                       _label=None, _reuse_base_cache=False,
                                       _reuse_bloom_filter=False, _log_summary=True,
                                       _stage_label=None):
        """Evaluate atomic rules in bounded GPU batches.

        Rule pools can contain large Token-Strip candidate sets. A-String family
        candidates are evaluated separately in Stage S, never mixed into Stage 0.
        Uploading the whole pool at once can exceed a device's single-allocation
        limit, while the old per-hit output buffer silently truncated busy
        batches. This path chunks both dimensions and returns per-rule hit
        counters from the kernel, so VRAM use is independent of total hits.
        """
        if not _reuse_bloom_filter or self.bloom_buf is None:
            self.upload_bloom_filter(bloom_filter)
        if not self.program and not self.compile_kernel():
            return Counter()

        valid_rules = HashcatRuleValidator.validate_rules_for_gpu(rules)
        if not valid_rules:
            self.gpu_rules = []
            self.rule_index = {}
            return Counter()

        counter = Counter()
        base_batch_default = max(1, int(self.params.get('WORDS_PER_BATCH', 5000)))
        rule_batch_size = max(256, min(16_384, int(self.params.get('SINGLE_RULES_PER_BATCH', 8192))))
        max_work_items = max(262_144, int(self.params.get('SINGLE_MAX_WORK_ITEMS', 8_000_000)))
        total_rules = len(valid_rules)
        total_words = len(base_words)
        total_combos = total_rules * total_words
        ncols = shutil.get_terminal_size((80, 24)).columns
        t0 = time.time()
        hits_total = 0
        processed_combos = 0
        stage_title = _stage_label or "STAGE 1"
        desc = f"  {stage_title} [{_label}] " if _label else f"  {stage_title} "
        _profile = GpuPhaseProfile() if os.environ.get("RULEST_CELF_PROFILE") == "1" else None
        self._last_gpu_phase_profile = _profile

        # Flatten BASE once and reuse host-side views for every rule batch.
        if not _reuse_base_cache:
            try:
                self.set_base_words(base_words)
            except OverflowError as exc:
                log_warn(f"[{stage_title}] Full BASE flatten unavailable ({exc}); using bounded batches")
        preflattened = self._base_words_precomputed is not None
        resident_base_buffers = None
        ensure_base = getattr(self, "_ensure_base_word_device_buffers", None)
        if preflattened and callable(ensure_base) and ensure_base():
            resident_base_buffers = self._base_word_device_buffers

        with tqdm(total=total_combos, desc=green(desc), unit="combo", ncols=ncols,
                  bar_format=STANDARD_PROGRESS_BAR_FORMAT,
                  disable=_silent, position=_position, leave=True) as pbar:
            for rule_start in range(0, total_rules, rule_batch_size):
                if _kb.poll():
                    break
                rule_batch = valid_rules[rule_start:rule_start + rule_batch_size]
                nr = len(rule_batch)
                self.gpu_rules = rule_batch
                self.rule_index = {rule: index for index, rule in enumerate(rule_batch)}
                # Bound the NDRange as well as the rule buffers. On smaller GPUs
                # this automatically reduces the number of BASE words per launch.
                word_batch_size = max(1, min(base_batch_default, max_work_items // max(1, nr)))

                for word_start in range(0, total_words, word_batch_size):
                    if _kb.poll():
                        break
                    word_end = min(word_start + word_batch_size, total_words)
                    if resident_base_buffers is not None:
                        batch_len = word_end - word_start
                        batch = {"num_words": batch_len, "num_rules": nr}
                    else:
                        batch = (self.get_word_batch_data(word_start, word_end) if preflattened
                                 else self.prepare_words_data(base_words[word_start:word_end]))
                        batch_len = int(batch["num_words"])
                    if batch_len <= 0:
                        continue

                    found = self._run_single_kernel(
                        batch, _profile=_profile, _base_buffers=resident_base_buffers,
                        _word_start=word_start,
                    )
                    if found:
                        self._consecutive_errors = 0
                        counter.update(found)
                        if isinstance(found, Counter):
                            hits_total += sum(int(value) for value in found.values())
                        else:
                            hits_total += len(found)
                    elif self.queue is None:
                        self._consecutive_errors += 1
                        if self._consecutive_errors >= self._MAX_CONSECUTIVE_ERRORS:
                            break

                    delta = batch_len * nr
                    processed_combos += delta
                    if _shared_combos is not None and _shared_lock is not None:
                        with _shared_lock:
                            _shared_combos[0] += delta
                        combos_for_speed = _shared_combos[0]
                    else:
                        combos_for_speed = processed_combos
                    elapsed = time.time() - t0
                    speed = _fmt_speed(combos_for_speed / elapsed if elapsed > 0 else 0)
                    pbar.set_postfix({
                        "rules": cyan(f"{len(counter):,}"),
                        "hits": cyan(f"{hits_total:,}"),
                        "rule-batch": f"{rule_start + 1:,}-{rule_start + nr:,}",
                        "base": "VRAM" if resident_base_buffers is not None else "stream",
                        "spd": green(speed),
                    }, refresh=False)
                    pbar.update(delta)

                if _kb.poll() or (self.queue is None and self._consecutive_errors >= self._MAX_CONSECUTIVE_ERRORS):
                    break

        if _log_summary:
            log_info(
                f"[{stage_title}] {bold(green(str(len(counter))))} unique rules passed bloom filter "
                f"({total_rules:,} rules in batches of ≤{rule_batch_size:,}; "
                f"{processed_combos:,}/{total_combos:,} combinations scanned)"
            )
        return counter

    def _run_a_string_kernel(self, bd, rules, packed, *, _base_buffers=None,
                             _word_start=0, _profile=None):
        """Run the specialized A-string insertion kernel for one bounded tile.

        ``packed`` contains deduplicated raw payload bytes and small index
        arrays, so the GPU does not decode escaped Hashcat rule text for every
        BASE×rule combination. When BASE is resident, ``_word_start`` selects
        the corresponding word slice without another upload.
        """
        if not self.context or not self.queue or not self.kernel_a_string:
            return None
        nr = len(rules)
        n_words = int(bd.get("num_words", 0))
        if nr <= 0 or n_words <= 0:
            return Counter()

        payload_bytes, payload_offsets, payload_lengths, rule_payload_indices, rule_positions = packed
        payload_array = np.frombuffer(payload_bytes, dtype=np.uint8)
        offsets_array = np.asarray(payload_offsets, dtype=np.int32)
        lengths_array = np.asarray(payload_lengths, dtype=np.int32)
        payload_ids_array = np.asarray(rule_payload_indices, dtype=np.int32)
        positions_array = np.asarray(rule_positions, dtype=np.int32)

        mf = cl.mem_flags
        bufs = []
        alloc_t0 = time.perf_counter() if _profile is not None else None
        try:
            def B(arr, flags=mf.READ_ONLY):
                buf = cl.Buffer(self.context, flags | mf.COPY_HOST_PTR, hostbuf=arr)
                bufs.append(buf)
                return buf

            if _base_buffers is not None:
                bb, bbo, bbl = _base_buffers
            else:
                bb = B(bd["words_flat"])
                bbo = B(bd["word_offsets"])
                bbl = B(bd["word_lengths"])

            payload_buf = B(payload_array)
            payload_offsets_buf = B(offsets_array)
            payload_lengths_buf = B(lengths_array)
            payload_ids_buf = B(payload_ids_array)
            positions_buf = B(positions_array)
            zero_counts = np.zeros(nr, dtype=np.uint32)
            count_buf = B(zero_counts, mf.READ_WRITE)

            host_alloc_s = time.perf_counter() - alloc_t0 if _profile is not None else 0.0
            kernel_events = []
            h2d_events = []
            d2h_events = []
            enqueue_t0 = time.perf_counter() if _profile is not None else None
            global_x = ((n_words + self.local_work_size - 1) // self.local_work_size) * self.local_work_size
            global_y = nr
            self.kernel_a_string.set_args(
                bb, bbo, bbl,
                payload_buf, payload_offsets_buf, payload_lengths_buf,
                payload_ids_buf, positions_buf, self.bloom_buf,
                np.int32(_word_start if _base_buffers is not None else 0),
                np.int32(n_words), np.int32(nr), count_buf,
            )
            event = cl.enqueue_nd_range_kernel(
                self.queue, self.kernel_a_string,
                (global_x, global_y), (self.local_work_size, 1),
            )
            if _profile is not None:
                kernel_events.append(event)
                host_enqueue_s = time.perf_counter() - enqueue_t0
                wait_t0 = time.perf_counter()

            if not self._safe_queue_finish():
                self._reset_gpu(RuntimeError("queue.finish() timed out during specialized A-string sweep"))
                return None
            wait_wall_s = time.perf_counter() - wait_t0 if _profile is not None else 0.0
            counts = np.zeros(nr, dtype=np.uint32)
            copy_event = cl.enqueue_copy(self.queue, counts, count_buf)
            copy_event.wait()
            if _profile is not None:
                d2h_events.append(copy_event)
                _profile.add_call(
                    items=n_words * nr, host_alloc=host_alloc_s,
                    host_enqueue=host_enqueue_s, wait=wait_wall_s,
                    kernel_events=kernel_events, h2d_events=h2d_events,
                    d2h_events=d2h_events,
                )
            return Counter({
                rule: int(count)
                for rule, count in zip(rules, counts)
                if count
            })
        except Exception as exc:
            log_warn(f"Specialized A-string kernel error: {exc}")
            self._reset_gpu(exc)
            return None
        finally:
            for buf in bufs:
                try:
                    buf.release()
                except Exception:
                    pass

    def _run_a_string_generator_kernel(self, bd, payloads, *, _base_buffers=None,
                                       _word_start=0, _profile=None):
        """Expand payload positions and test them entirely on the GPU.

        Only payload bytes and one offset/length pair per payload cross the
        host/device boundary. The 36 positional insertions plus append are
        represented by a fixed device-side candidate grid; the host receives
        only per-candidate Bloom-positive counters and serializes those hits.
        """
        if not self.context or not self.queue or not self.kernel_a_string_generate:
            return None
        from utilities.hashcat_rule_ops import build_hashcat_string_insert_rule

        payloads = [bytes(value) for value in (payloads or ())]
        if not payloads:
            return Counter()
        payload_offsets = []
        payload_lengths = []
        payload_blob = bytearray()
        for payload in payloads:
            payload_offsets.append(len(payload_blob))
            payload_lengths.append(len(payload))
            payload_blob.extend(payload)

        payload_array = np.frombuffer(bytes(payload_blob), dtype=np.uint8)
        offsets_array = np.asarray(payload_offsets, dtype=np.int32)
        lengths_array = np.asarray(payload_lengths, dtype=np.int32)
        n_candidates = len(payloads) * 37
        n_words = int(bd.get("num_words", 0))
        if n_words <= 0 or n_candidates <= 0:
            return Counter()

        mf = cl.mem_flags
        bufs = []
        alloc_t0 = time.perf_counter() if _profile is not None else None
        try:
            def B(arr, flags=mf.READ_ONLY):
                buf = cl.Buffer(self.context, flags | mf.COPY_HOST_PTR, hostbuf=arr)
                bufs.append(buf)
                return buf

            if _base_buffers is not None:
                bb, bbo, bbl = _base_buffers
            else:
                bb = B(bd["words_flat"])
                bbo = B(bd["word_offsets"])
                bbl = B(bd["word_lengths"])

            payload_buf = B(payload_array)
            payload_offsets_buf = B(offsets_array)
            payload_lengths_buf = B(lengths_array)
            count_buf = B(np.zeros(n_candidates, dtype=np.uint32), mf.READ_WRITE)
            host_alloc_s = time.perf_counter() - alloc_t0 if _profile is not None else 0.0

            kernel_events = []
            h2d_events = []
            d2h_events = []
            enqueue_t0 = time.perf_counter() if _profile is not None else None
            global_x = ((n_words + self.local_work_size - 1) // self.local_work_size) * self.local_work_size
            self.kernel_a_string_generate.set_args(
                bb, bbo, bbl, payload_buf, payload_offsets_buf, payload_lengths_buf,
                self.bloom_buf,
                np.int32(_word_start if _base_buffers is not None else 0),
                np.int32(n_words), np.int32(len(payloads)), count_buf,
            )
            event = cl.enqueue_nd_range_kernel(
                self.queue, self.kernel_a_string_generate,
                (global_x, n_candidates), (self.local_work_size, 1),
            )
            if _profile is not None:
                kernel_events.append(event)
                host_enqueue_s = time.perf_counter() - enqueue_t0
                wait_t0 = time.perf_counter()
            if not self._safe_queue_finish():
                self._reset_gpu(RuntimeError("queue.finish() timed out during GPU-native A-string generation"))
                return None
            wait_wall_s = time.perf_counter() - wait_t0 if _profile is not None else 0.0
            counts = np.zeros(n_candidates, dtype=np.uint32)
            copy_event = cl.enqueue_copy(self.queue, counts, count_buf)
            copy_event.wait()
            if _profile is not None:
                d2h_events.append(copy_event)
                _profile.add_call(
                    items=n_words * n_candidates, host_alloc=host_alloc_s,
                    host_enqueue=host_enqueue_s, wait=wait_wall_s,
                    kernel_events=kernel_events, h2d_events=h2d_events,
                    d2h_events=d2h_events,
                )

            hits = Counter()
            for payload_index, payload in enumerate(payloads):
                valid_position_max = 36 - len(payload)
                base_index = payload_index * 37
                for position_code in range(37):
                    if position_code != 36 and position_code > valid_position_max:
                        continue
                    count = int(counts[base_index + position_code])
                    if count:
                        position = None if position_code == 36 else position_code
                        rule = build_hashcat_string_insert_rule(position, payload)
                        hits[rule] += count
            return hits
        except Exception as exc:
            log_warn(f"GPU-native A-string generator error: {exc}")
            self._reset_gpu(exc)
            return None
        finally:
            for buf in bufs:
                try:
                    buf.release()
                except Exception:
                    pass

    def process_a_string_family(self, base_words, payloads, bloom_filter, *,
                                max_rules=DEFAULT_STAGE_S_A_STRING_MAX_RULES, batch_size=8_192, _silent=False):
        """Evaluate curated A payloads through a specialized, streamed kernel.

        Each distinct payload is uploaded once per rule batch in raw UTF-8
        form. The OpenCL kernel inserts those bytes directly at the selected
        position, avoiding generic rule parsing and its per-work-item payload
        scratch buffer. BASE and Bloom are reused across all batches.
        """
        from .a_string_family import (
            iter_a_string_rule_batches, count_a_string_rules,
            limit_a_string_payloads, A_STRING_MAX_RULES_PER_PAYLOAD,
        )

        payloads = limit_a_string_payloads(payloads or (), max_rules)
        total_rules = count_a_string_rules(payloads)
        if total_rules <= 0 or not base_words:
            return Counter()
        if self.bloom_buf is None:
            self.upload_bloom_filter(bloom_filter)
        if not self.program and not self.compile_kernel():
            return Counter()

        # Older/cached external kernel builds can fall back to the generic
        # interpreter. Normal project builds always expose the specialized one.
        if self.kernel_a_string is None:
            log_warn("[STAGE S A-STRING] Specialized kernel unavailable; using generic single-rule path")
            return self.process_all_words_single_rule(
                base_words,
                [rule for batch in iter_a_string_rule_batches(
                    payloads, max_rules=total_rules, batch_size=batch_size,
                ) for rule in batch],
                bloom_filter, _silent=_silent, _reuse_base_cache=False,
                _reuse_bloom_filter=True, _stage_label="STAGE S A-STRING",
            )

        try:
            self.set_base_words(base_words)
        except OverflowError as exc:
            log_warn(f"[STAGE S A-STRING] Full BASE flatten unavailable ({exc}); using bounded word uploads")

        preflattened = self._base_words_precomputed is not None
        resident_base_buffers = (
            self._base_word_device_buffers
            if preflattened and self._ensure_base_word_device_buffers()
            else None
        )
        base_batch_default = max(1, int(self.params.get("WORDS_PER_BATCH", 5_000)))
        max_work_items = max(262_144, int(self.params.get("SINGLE_MAX_WORK_ITEMS", 8_000_000)))
        batch_size = max(A_STRING_MAX_RULES_PER_PAYLOAD, int(batch_size))

        if getattr(self, "kernel_a_string_generate", None) is not None:
            from .a_string_family import a_string_rule_count

            payloads_per_batch = max(1, batch_size // A_STRING_MAX_RULES_PER_PAYLOAD)
            result = Counter()
            total_combos = total_rules * len(base_words)
            processed_combos = 0
            progress_started = time.perf_counter()
            profile = GpuPhaseProfile() if os.environ.get("RULEST_CELF_PROFILE") == "1" else None
            self._last_gpu_phase_profile = profile
            pbar = tqdm(
                total=total_combos, desc=green("  STAGE S [A-STRING GPU GEN] "), unit="combo",
                ncols=shutil.get_terminal_size((80, 24)).columns,
                bar_format=STANDARD_PROGRESS_BAR_FORMAT, disable=_silent, leave=True,
            )
            try:
                for payload_start in range(0, len(payloads), payloads_per_batch):
                    if _kb.poll():
                        break
                    payload_batch = payloads[payload_start:payload_start + payloads_per_batch]
                    batch_rule_count = sum(a_string_rule_count(payload) for payload in payload_batch)
                    candidate_work_items = max(1, len(payload_batch) * A_STRING_MAX_RULES_PER_PAYLOAD)
                    word_batch_size = max(
                        1, min(base_batch_default, max_work_items // candidate_work_items),
                    )
                    batch_hits = Counter()
                    batch_failed = False
                    for word_start in range(0, len(base_words), word_batch_size):
                        if _kb.poll():
                            break
                        word_end = min(word_start + word_batch_size, len(base_words))
                        if resident_base_buffers is not None:
                            bd = {"num_words": word_end - word_start}
                        elif preflattened:
                            bd = self.get_word_batch_data(word_start, word_end)
                        else:
                            bd = self.prepare_words_data(base_words[word_start:word_end])
                        hits = self._run_a_string_generator_kernel(
                            bd, payload_batch, _base_buffers=resident_base_buffers,
                            _word_start=word_start, _profile=profile,
                        )
                        if hits is None:
                            batch_failed = True
                            break
                        batch_hits.update(hits)

                    if batch_failed:
                        # Restart the not-yet-committed payload suffix through
                        # the compatibility interpreter if the driver rejects
                        # the new generator. Previous payload batches remain valid.
                        remaining_payloads = payloads[payload_start:]
                        fallback_hits = Counter()
                        for rule_batch in iter_a_string_rule_batches(
                            remaining_payloads,
                            max_rules=count_a_string_rules(remaining_payloads),
                            batch_size=batch_size,
                        ):
                            fallback_hits.update(self.process_all_words_single_rule(
                                base_words, rule_batch, bloom_filter, _silent=True,
                                _reuse_base_cache=False, _reuse_bloom_filter=True,
                                _log_summary=False, _stage_label="STAGE S A-STRING fallback",
                            ))
                        result.update(fallback_hits)
                        processed_combos += count_a_string_rules(remaining_payloads) * len(base_words)
                        pbar.update(total_combos - pbar.n)
                        elapsed = max(1e-9, time.perf_counter() - progress_started)
                        pbar.set_postfix({
                            "payloads": cyan(f"{len(payloads):,}"),
                            "rules": cyan(f"{total_rules:,}"),
                            "hits": cyan(f"{sum(result.values()):,}"),
                            "spd": green(_fmt_speed(processed_combos / elapsed)),
                        }, refresh=False)
                        break

                    result.update(batch_hits)
                    delta = batch_rule_count * len(base_words)
                    processed_combos += delta
                    pbar.update(delta)
                    elapsed = max(1e-9, time.perf_counter() - progress_started)
                    pbar.set_postfix({
                        "payloads": cyan(f"{min(payload_start + len(payload_batch), len(payloads)):,}"),
                        "rules": cyan(f"{min(total_rules, total_rules - count_a_string_rules(payloads[payload_start + len(payload_batch):])):,}"),
                        "hits": cyan(f"{sum(result.values()):,}"),
                        "spd": green(_fmt_speed(processed_combos / elapsed)),
                    }, refresh=False)
            finally:
                pbar.close()
            log_info(
                f"[SEED-A]  {bold(green(str(len(result))))} unique A-string rules passed bloom filter "
                f"({total_rules:,} candidates expanded on GPU; "
                f"{min(processed_combos, total_combos):,}/{total_combos:,} combinations scanned)"
            )
            return result

        result = Counter()
        total_combos = total_rules * len(base_words)
        processed_combos = 0
        progress_started = time.perf_counter()
        profile = GpuPhaseProfile() if os.environ.get("RULEST_CELF_PROFILE") == "1" else None
        self._last_gpu_phase_profile = profile
        pbar = tqdm(
            total=total_combos, desc=green("  STAGE S [A-STRING] "), unit="combo",
            ncols=shutil.get_terminal_size((80, 24)).columns,
            bar_format=STANDARD_PROGRESS_BAR_FORMAT, disable=_silent, leave=True,
        )
        try:
            for batch_index, rule_batch in enumerate(iter_a_string_rule_batches(
                payloads, max_rules=total_rules, batch_size=batch_size,
            )):
                if _kb.poll():
                    break
                packed = pack_a_string_rule_batch(rule_batch)
                nr = len(rule_batch)
                word_batch_size = max(1, min(base_batch_default, max_work_items // max(1, nr)))
                batch_hits = Counter()
                for word_start in range(0, len(base_words), word_batch_size):
                    if _kb.poll():
                        break
                    word_end = min(word_start + word_batch_size, len(base_words))
                    if resident_base_buffers is not None:
                        bd = {"num_words": word_end - word_start}
                    elif preflattened:
                        bd = self.get_word_batch_data(word_start, word_end)
                    else:
                        bd = self.prepare_words_data(base_words[word_start:word_end])
                    hits = self._run_a_string_kernel(
                        bd, rule_batch, packed, _base_buffers=resident_base_buffers,
                        _word_start=word_start, _profile=profile,
                    )
                    if hits is None:
                        # Preserve the generic interpreter as a recovery path
                        # if a driver rejects the specialized dispatch.
                        log_warn("[STAGE S A-STRING] Restarting this rule batch through generic evaluation")
                        remaining_words = base_words[word_start:]
                        hits = self.process_all_words_single_rule(
                            remaining_words, rule_batch, bloom_filter, _silent=True,
                            _reuse_base_cache=False, _reuse_bloom_filter=True,
                            _log_summary=False, _stage_label="STAGE S A-STRING",
                        )
                        batch_hits.update(hits)
                        remaining_combos = nr * len(remaining_words)
                        processed_combos += remaining_combos
                        pbar.update(remaining_combos)
                        elapsed = max(1e-9, time.perf_counter() - progress_started)
                        pbar.set_postfix({
                            "rules": cyan(f"{min(total_rules, processed_combos // max(1, len(base_words))):,}"),
                            "hits": cyan(f"{sum(result.values()):,}"),
                            "spd": green(_fmt_speed(processed_combos / elapsed)),
                        }, refresh=False)
                        break
                    if hits:
                        batch_hits.update(hits)
                    delta = nr * (word_end - word_start)
                    processed_combos += delta
                    pbar.update(delta)
                result.update(batch_hits)
                elapsed = max(1e-9, time.perf_counter() - progress_started)
                pbar.set_postfix({
                    "rules": cyan(f"{min((batch_index + 1) * batch_size, total_rules):,}"),
                    "hits": cyan(f"{sum(result.values()):,}"),
                    "spd": green(_fmt_speed(processed_combos / elapsed)),
                }, refresh=False)
        finally:
            pbar.close()
        log_info(
            f"[SEED-A]  {bold(green(str(len(result))))} unique A-string rules passed bloom filter "
            f"({total_rules:,} candidate rules; {processed_combos:,}/{total_combos:,} combinations scanned)"
        )
        return result

    def _run_single_kernel(self, bd, _profile=None, _base_buffers=None, _word_start=0):
        """Run one bounded BASE × rule batch and return per-rule hit counts.

        When ``_base_buffers`` is supplied, the three BASE arrays are already
        resident on the device and ``_word_start`` selects the word slice. This
        keeps large Stage-1/Stage-S sweeps from retransferring BASE for every
        rule/word tile.
        """
        if not self.context or not self.queue or not self.kernel_single:
            return Counter()
        mf = cl.mem_flags
        bufs = []
        nr = int(bd["num_rules"])
        if nr <= 0 or int(bd["num_words"]) <= 0:
            return Counter()
        _alloc_t0 = time.perf_counter() if _profile is not None else None
        try:
            def B(arr, flags=mf.READ_ONLY):
                buffer = cl.Buffer(self.context, flags | mf.COPY_HOST_PTR, hostbuf=arr)
                bufs.append(buffer)
                return buffer

            if _base_buffers is not None:
                bb, bbo, bbl = _base_buffers
            else:
                bb = B(bd["words_flat"])
                bbo = B(bd["word_offsets"])
                bbl = B(bd["word_lengths"])
            rb, rbo, rbl = self._get_rules_buffers(mf)
            hit_counts_buf = cl.Buffer(self.context, mf.READ_WRITE, max(4, nr * 4))
            bufs.append(hit_counts_buf)

            if _profile is not None:
                _host_alloc_s = time.perf_counter() - _alloc_t0
                _enqueue_t0 = time.perf_counter()
                _h2d_events = []
                _kernel_events = []
                _d2h_events = []

            zero_counts = np.zeros(nr, dtype=np.uint32)
            init_event = cl.enqueue_copy(self.queue, hit_counts_buf, zero_counts)
            if _profile is not None:
                _h2d_events.append(init_event)

            global_x = ((int(bd["num_words"]) + self.local_work_size - 1) // self.local_work_size) * self.local_work_size
            global_y = nr
            self.kernel_single.set_args(
                bb, bbo, bbl, rb, rbo, rbl, self.bloom_buf,
                np.int32(_word_start if _base_buffers is not None else 0),
                np.int32(bd["num_words"]), np.int32(nr), hit_counts_buf,
            )
            kernel_event = cl.enqueue_nd_range_kernel(
                self.queue, self.kernel_single, (global_x, global_y), (self.local_work_size, 1)
            )
            if _profile is not None:
                _kernel_events.append(kernel_event)
                _host_enqueue_s = time.perf_counter() - _enqueue_t0
                _wait_t0 = time.perf_counter()

            if not self._safe_queue_finish():
                self._reset_gpu(RuntimeError("queue.finish() timed out or failed"))
                return Counter()
            if _profile is not None:
                _wait_wall_s = time.perf_counter() - _wait_t0

            counts = np.zeros(nr, dtype=np.uint32)
            copy_event = cl.enqueue_copy(self.queue, counts, hit_counts_buf)
            if _profile is not None:
                _d2h_events.append(copy_event)
            # PyOpenCL host copies are blocking by default; explicitly wait to
            # make the lifetime of the array and profiling event unambiguous.
            copy_event.wait()

            if _profile is not None:
                # Profile the exact BASE × rule tile launched above.  Do not
                # refer to a generic ``total`` here: this method has no such
                # local, and the resulting NameError used to be caught as a
                # kernel failure *after* successful GPU work, discarding the
                # batch and resetting the OpenCL context whenever --profile
                # (RULEST_CELF_PROFILE=1) was enabled.
                _profile.add_call(
                    items=int(bd["num_words"]) * nr,
                    host_alloc=_host_alloc_s, host_enqueue=_host_enqueue_s,
                    wait=_wait_wall_s, kernel_events=_kernel_events,
                    h2d_events=_h2d_events, d2h_events=_d2h_events,
                )

            rules = self.gpu_rules
            return Counter({
                rules[index]: int(value)
                for index, value in enumerate(counts)
                if value and index < len(rules)
            })
        except Exception as exc:
            log_warn(f"Single kernel error: {exc}")
            if not self._reset_gpu(exc):
                log_error("GPU reset failed - aborting batch")
            return Counter()
        finally:
            for buffer in bufs:
                try:
                    buffer.release()
                except Exception:
                    pass

    @staticmethod
    def _select_stage2_a_chain_atoms(valid, single_found, seed_chains, max_atoms=8192,
                                     valid_membership=None, *, a_string_flags=None,
                                     seeded_a_atoms=None):
        """Select A atoms from prevalidated metadata when available.

        The primary Stage-2 path supplies the A flags collected by the one-pass
        source validator and the A atoms already found while importing seed
        chains. The compatibility path remains for direct callers/tests.
        """
        if valid is None:
            valid = ()
        if valid_membership is None:
            # Compatibility for direct callers; the main Stage-2 path supplies
            # its already-built compact membership index.
            valid_membership = _OffsetRuleBuffer.for_expected_count(len(valid))
            for _rule in valid:
                valid_membership.add(_rule)
            owns_membership = True
        else:
            owns_membership = False

        if a_string_flags is None:
            a_atoms = [rule for rule in valid if contains_a_string_operator(rule)]
        else:
            a_atoms = [rule for rule, is_a in zip(valid, a_string_flags) if is_a]
        if seeded_a_atoms is None:
            seeded_a_atoms = set()
            for chain in seed_chains or ():
                try:
                    parts = split_rule_chain(chain)
                except Exception:
                    continue
                for part in parts:
                    if part in valid_membership and contains_a_string_operator(part):
                        seeded_a_atoms.add(part)
        else:
            seeded_a_atoms = set(seeded_a_atoms)

        # Remove seeded members in-place; the final selection is disjoint and
        # can therefore be assembled as one list without set unions/copies.
        write_position = 0
        for rule in a_atoms:
            if rule not in seeded_a_atoms:
                a_atoms[write_position] = rule
                write_position += 1
        del a_atoms[write_position:]

        if int(max_atoms) <= 0:
            selected = list(seeded_a_atoms)
            selected.extend(a_atoms)
            selected.sort()
            if owns_membership:
                valid_membership.clear()
            return selected

        remaining_budget = max(0, int(max_atoms) - len(seeded_a_atoms))
        if len(a_atoms) <= remaining_budget:
            selected = list(seeded_a_atoms)
            selected.extend(a_atoms)
            selected.sort()
            if owns_membership:
                valid_membership.clear()
            return selected
        if remaining_budget <= 0:
            selected = sorted(seeded_a_atoms)
            if owns_membership:
                valid_membership.clear()
            return selected

        a_atoms.sort(key=lambda rule: (-int((single_found or {}).get(rule, 0)), rule))
        quality_budget = min(remaining_budget, max(1, (remaining_budget * 3) // 4))
        explore_budget = min(remaining_budget - quality_budget, len(a_atoms) - quality_budget)
        selected = list(seeded_a_atoms)
        selected.extend(a_atoms[:quality_budget])
        if explore_budget:
            selected.extend(random.sample(a_atoms[quality_budget:], explore_budget))
        selected.sort()
        if owns_membership:
            valid_membership.clear()
        return selected

    @staticmethod
    def _build_chain_generation_data(valid, hot, activity=None, a_chain_atoms=None,
                                     atom_costs=None, a_string_flags=None):
        """Precompute cost buckets without a per-atom Python cost dictionary.

        Cost is already encoded by the bucket a rule is sampled from, so a
        ``dict[str, int]`` mapping every atom to its cost is redundant. A
        compact membership index marks hot atoms while the main pass fills
        the required ordinary/A/all sampling buckets.
        """
        hot_membership = _OffsetRuleBuffer.for_expected_count(len(hot or ()))
        for _rule in hot or ():
            hot_membership.add(_rule)

        valid_buckets = defaultdict(list)
        a_string_buckets = defaultdict(list)
        a_chain_atom_set = None
        if a_chain_atoms is not None:
            a_chain_atom_set = _OffsetRuleBuffer.for_expected_count(len(a_chain_atoms))
            for _atom in a_chain_atoms:
                a_chain_atom_set.add(_atom)

        all_atom_buckets = defaultdict(list)
        hot_buckets = defaultdict(list)
        hot_a_string_buckets = defaultdict(list)
        hot_all_atom_buckets = defaultdict(list)
        valid_count = 0
        for position, rule in enumerate(valid):
            if position % 4096 == 0:
                if _kb.poll():
                    hot_membership.clear()
                    if a_chain_atom_set is not None:
                        a_chain_atom_set.clear()
                    return None
                if activity is not None:
                    activity.set_desc(
                        f"[S2] Preparing atom-cost buckets | scanned={position:,}/{len(valid):,}"
                    )
            if atom_costs is None:
                parsed = parse_hashcat_rule(rule)
                if not parsed.valid or parsed.cli_only:
                    continue
                cost = int(parsed.operation_count)
                is_a_string = any(operator == "A" for operator, _args in parsed.signatures)
            else:
                cost = int(atom_costs[position])
                is_a_string = bool(a_string_flags[position])
            if cost < 1 or cost > 31:
                continue
            valid_count += 1
            is_hot = rule in hot_membership

            if is_a_string:
                if a_chain_atom_set is None or rule in a_chain_atom_set:
                    a_string_buckets[cost].append(rule)
                    if is_hot:
                        hot_a_string_buckets[cost].append(rule)
            else:
                valid_buckets[cost].append(rule)
                if is_hot:
                    hot_buckets[cost].append(rule)

            all_atom_buckets[cost].append(rule)
            if is_hot:
                hot_all_atom_buckets[cost].append(rule)

        hot_membership.clear()
        if a_chain_atom_set is not None:
            a_chain_atom_set.clear()

        def _weighted_picker(buckets):
            costs = sorted(buckets)
            ordered_buckets = [buckets[cost] for cost in costs]
            prefix_totals = []
            running = 0
            for bucket in ordered_buckets:
                running += len(bucket)
                prefix_totals.append(running)
            return costs, ordered_buckets, prefix_totals

        valid_costs, valid_ordered, valid_prefix = _weighted_picker(valid_buckets)
        hot_costs, hot_ordered, hot_prefix = _weighted_picker(hot_buckets)
        a_costs, a_ordered, a_prefix = _weighted_picker(a_string_buckets)
        hot_a_costs, hot_a_ordered, hot_a_prefix = _weighted_picker(hot_a_string_buckets)
        all_costs, all_ordered, all_prefix = _weighted_picker(all_atom_buckets)
        hot_all_costs, hot_all_ordered, hot_all_prefix = _weighted_picker(hot_all_atom_buckets)
        ordinary_count = sum(len(bucket) for bucket in valid_buckets.values())
        a_string_count = sum(len(bucket) for bucket in a_string_buckets.values())
        return {
            "valid_count": valid_count,
            "valid_costs": valid_costs,
            "valid_buckets": valid_ordered,
            "valid_prefix": valid_prefix,
            "hot_costs": hot_costs,
            "hot_buckets": hot_ordered,
            "hot_prefix": hot_prefix,
            "a_string_costs": a_costs,
            "a_string_buckets": a_ordered,
            "a_string_prefix": a_prefix,
            "hot_a_string_costs": hot_a_costs,
            "hot_a_string_buckets": hot_a_ordered,
            "hot_a_string_prefix": hot_a_prefix,
            "all_costs": all_costs,
            "all_buckets": all_ordered,
            "all_prefix": all_prefix,
            "hot_all_costs": hot_all_costs,
            "hot_all_buckets": hot_all_ordered,
            "hot_all_prefix": hot_all_prefix,
            "ordinary_count": ordinary_count,
            "a_string_count": a_string_count,
            "min_cost": valid_costs[0] if valid_costs else 32,
            "min_a_string_cost": a_costs[0] if a_costs else 32,
        }

    def _stage2_bucket_arrays(self, costs, buckets):
        """Map prepared cost buckets to compact GPU atom-index arrays."""
        by_cost = {int(cost): bucket for cost, bucket in zip(costs, buckets)}
        flat = []
        prefix = np.zeros(32, dtype=np.int32)
        for cost in range(1, 32):
            for rule in by_cost.get(cost, ()):
                index = self.rule_index.get(rule)
                if index is not None:
                    flat.append(int(index))
            prefix[cost] = len(flat)
        atom_array = np.asarray(flat if flat else [0], dtype=np.int32)
        return atom_array, prefix, len(flat)

    def _generate_and_count_stage2_batch(self, base_words, depth, count, bucket_data, *,
                                         seed, hot_attempts, max_a_atoms, a_fraction,
                                         dedup_buf, dedup_size, unique_count_buf,
                                         persistent_sequences_buf, persistent_depths_buf):
        """Generate, deduplicate, Bloom-check and compact Stage-2 chains on-device.

        Only positive, unique chains are transferred back to the host. Candidate
        sequences remain in VRAM between the generator and count kernels.
        """
        if count <= 0 or not self.context or not self.queue:
            return None
        max_depth = max(1, int(self.params.get('MAX_CHAIN_DEPTH', depth)))
        mf = cl.mem_flags
        bufs = []
        try:
            def B(arr, flags=mf.READ_ONLY):
                value = np.asarray(arr, dtype=np.int32)
                if value.size == 0:
                    value = np.zeros(1, dtype=np.int32)
                buf = cl.Buffer(self.context, flags | mf.COPY_HOST_PTR, hostbuf=value)
                bufs.append(buf)
                return buf

            ordinary_buf = B(bucket_data['ordinary_atoms'])
            ordinary_prefix_buf = B(bucket_data['ordinary_prefix'])
            a_buf = B(bucket_data['a_atoms'])
            a_prefix_buf = B(bucket_data['a_prefix'])
            hot_buf = B(bucket_data['hot_atoms'])
            hot_prefix_buf = B(bucket_data['hot_prefix'])
            hot_a_buf = B(bucket_data['hot_a_atoms'])
            hot_a_prefix_buf = B(bucket_data['hot_a_prefix'])
            all_buf = B(bucket_data['all_atoms'])
            all_prefix_buf = B(bucket_data['all_prefix'])
            rb, rbo, rbl = self._get_rules_buffers(mf)
            sequences_buf = cl.Buffer(self.context, mf.READ_WRITE, max(4, count * max_depth * 4))
            depths_buf = cl.Buffer(self.context, mf.READ_WRITE, max(4, count * 4))
            hit_counts_buf = cl.Buffer(
                self.context, mf.READ_WRITE | mf.COPY_HOST_PTR,
                hostbuf=np.zeros(count, dtype=np.int32),
            )
            compact_sequences_buf = cl.Buffer(
                self.context, mf.WRITE_ONLY, max(4, count * max_depth * 4),
            )
            compact_depths_buf = cl.Buffer(self.context, mf.WRITE_ONLY, max(4, count * 4))
            compact_counts_buf = cl.Buffer(self.context, mf.WRITE_ONLY, max(4, count * 4))
            compact_count_buf = cl.Buffer(
                self.context, mf.READ_WRITE | mf.COPY_HOST_PTR,
                hostbuf=np.zeros(1, dtype=np.uint32),
            )
            bufs.extend((sequences_buf, depths_buf, hit_counts_buf,
                         compact_sequences_buf, compact_depths_buf,
                         compact_counts_buf, compact_count_buf))

            self.kernel_stage2_generate.set_args(
                ordinary_buf, ordinary_prefix_buf,
                a_buf, a_prefix_buf,
                hot_buf, hot_prefix_buf,
                hot_a_buf, hot_a_prefix_buf,
                all_buf, all_prefix_buf,
                rbl,
                np.int32(depth), np.int32(max_depth), np.int32(count),
                np.int32(max_a_atoms), np.float32(a_fraction), np.int32(hot_attempts),
                np.uint32(int(seed) & 0xFFFFFFFF),
                np.int32(bucket_data['ordinary_count']), np.int32(bucket_data['a_count']),
                np.int32(bucket_data['all_count']), np.int32(bucket_data['hot_count']),
                np.int32(bucket_data['hot_a_count']),
                np.int32(bucket_data['min_ordinary_cost']), np.int32(bucket_data['min_a_cost']),
                dedup_buf, np.int32(dedup_size), unique_count_buf, np.int32(count),
                persistent_sequences_buf, persistent_depths_buf,
                sequences_buf, depths_buf,
            )
            global_size = ((count + self.local_work_size - 1) // self.local_work_size) * self.local_work_size
            cl.enqueue_nd_range_kernel(
                self.queue, self.kernel_stage2_generate,
                (global_size,), (self.local_work_size,),
            )

            # Make sure BASE is packed once, then either use resident device
            # buffers or upload bounded BASE slices without moving candidates.
            n_words_total = (len(self._base_words_precomputed[1])
                             if self._base_words_precomputed is not None else len(base_words))
            if n_words_total <= 0:
                return Counter()
            resident_base = self._ensure_base_word_device_buffers()
            word_batch_size = max(1, int(self.params.get('WORD_SUB_BATCH', 20_000)))
            if resident_base:
                word_bufs = self._base_word_device_buffers
                for word_start in range(0, n_words_total, word_batch_size):
                    if _kb.poll():
                        break
                    n_words = min(word_batch_size, n_words_total - word_start)
                    global_x = ((n_words + self.local_work_size - 1) // self.local_work_size) * self.local_work_size
                    self.kernel_chain_count.set_args(
                        word_bufs[0], word_bufs[1], word_bufs[2], rb, rbo, rbl,
                        sequences_buf, depths_buf, self.bloom_buf,
                        np.int32(word_start), np.int32(n_words), np.int32(count),
                        np.int32(max_depth), hit_counts_buf,
                    )
                    cl.enqueue_nd_range_kernel(
                        self.queue, self.kernel_chain_count,
                        (global_x, count), (self.local_work_size, 1),
                    )
            else:
                for word_start in range(0, n_words_total, word_batch_size):
                    if _kb.poll():
                        break
                    word_end = min(word_start + word_batch_size, n_words_total)
                    bd = (self.get_word_batch_data(word_start, word_end)
                          if self._base_words_precomputed is not None
                          else self.prepare_words_data(base_words[word_start:word_end]))
                    word_bufs = (B(bd['words_flat'], mf.READ_ONLY),
                                 B(bd['word_offsets'], mf.READ_ONLY),
                                 B(bd['word_lengths'], mf.READ_ONLY))
                    n_words = word_end - word_start
                    global_x = ((n_words + self.local_work_size - 1) // self.local_work_size) * self.local_work_size
                    self.kernel_chain_count.set_args(
                        word_bufs[0], word_bufs[1], word_bufs[2], rb, rbo, rbl,
                        sequences_buf, depths_buf, self.bloom_buf,
                        np.int32(0), np.int32(n_words), np.int32(count),
                        np.int32(max_depth), hit_counts_buf,
                    )
                    cl.enqueue_nd_range_kernel(
                        self.queue, self.kernel_chain_count,
                        (global_x, count), (self.local_work_size, 1),
                    )
                    for buf in word_bufs:
                        try:
                            buf.release()
                        except Exception:
                            pass
                    for buf in word_bufs:
                        if buf in bufs:
                            bufs.remove(buf)

            self.kernel_stage2_compact.set_args(
                sequences_buf, depths_buf, hit_counts_buf,
                np.int32(count), np.int32(max_depth),
                compact_sequences_buf, compact_depths_buf, compact_counts_buf,
                compact_count_buf,
            )
            cl.enqueue_nd_range_kernel(
                self.queue, self.kernel_stage2_compact,
                (global_size,), (self.local_work_size,),
            )
            if not self._safe_queue_finish():
                self._reset_gpu(RuntimeError('queue.finish() timed out during GPU-native Stage-2 pipeline'))
                return None

            compact_count_host = np.zeros(1, dtype=np.uint32)
            cl.enqueue_copy(self.queue, compact_count_host, compact_count_buf).wait()
            n_positive = min(int(compact_count_host[0]), count)
            if n_positive <= 0:
                return Counter()
            compact_rows = np.empty((n_positive, max_depth), dtype=np.int32)
            compact_depths = np.empty(n_positive, dtype=np.int32)
            compact_hits = np.empty(n_positive, dtype=np.int32)
            _read_opencl_buffer(self.queue, compact_sequences_buf, compact_rows)
            _read_opencl_buffer(self.queue, compact_depths_buf, compact_depths)
            _read_opencl_buffer(self.queue, compact_counts_buf, compact_hits)

            result = Counter()
            for row, row_depth, hit_count in zip(compact_rows, compact_depths, compact_hits):
                row_depth = int(row_depth)
                chain = ' '.join(self.gpu_rules[int(index)] for index in row[:row_depth])
                if chain and int(hit_count) > 0:
                    result[chain] += int(hit_count)
            return result
        except Exception as exc:
            log_warn(f"[S2] GPU-native generation/count/compact failed: {exc}")
            self._reset_gpu(exc)
            return None
        finally:
            for buf in bufs:
                try:
                    buf.release()
                except Exception:
                    pass

    def _stage2_gpu_candidate_capacity(self, requested, max_depth):
        """Bound persistent Stage-2 GPU workspaces before allocating them.

        OpenCL does not expose portable live-free-VRAM telemetry, so this is a
        conservative planning guard over RULEST's configured device budget,
        plus the driver's maximum single-allocation limit. It reserves most of
        the device budget for BASE, Bloom, CELF and other persistent buffers.
        """
        requested = max(1, int(requested))
        max_depth = max(1, int(max_depth))
        free_budget = int(getattr(self, "_cached_free_vram", 0) or 0)
        max_alloc = int(getattr(self, "_cached_max_alloc", 0) or 0)
        if free_budget <= 0 and callable(getattr(self, "get_free_vram", None)):
            try:
                free_budget = int(self.get_free_vram() or 0)
            except Exception:
                free_budget = 0
        if max_alloc <= 0 and callable(getattr(self, "get_max_allocation", None)):
            try:
                max_alloc = int(self.get_max_allocation() or 0)
            except Exception:
                max_alloc = 0

        try:
            budget_fraction = float(os.environ.get("RULEST_STAGE2_GPU_VRAM_FRACTION", "0.20"))
        except (TypeError, ValueError):
            budget_fraction = 0.20
        budget_fraction = min(0.40, max(0.05, budget_fraction))
        workspace_budget = int(free_budget * budget_fraction) if free_budget > 0 else 0
        def allocation_sizes(candidate_count):
            batch_count = min(65_536, candidate_count)
            target_table = max(1024, int(candidate_count * 1.5))
            dedup_size = 1 << (target_table - 1).bit_length()
            persistent_bytes = candidate_count * (max_depth * 4 + 4) + dedup_size * 4
            batch_bytes = batch_count * (max_depth * 8 + 16)
            largest = max(
                candidate_count * max_depth * 4,
                candidate_count * 4,
                dedup_size * 4,
                batch_count * max_depth * 4,
                batch_count * 4,
            )
            return persistent_bytes + batch_bytes, largest, dedup_size

        capacity = requested
        while capacity > 1:
            total_bytes, largest_bytes, dedup_size = allocation_sizes(capacity)
            if ((workspace_budget <= 0 or total_bytes <= workspace_budget)
                    and (max_alloc <= 0 or largest_bytes <= max_alloc)):
                break
            capacity = max(1, capacity // 2)
        total_bytes, largest_bytes, dedup_size = allocation_sizes(capacity)
        if workspace_budget > 0 and total_bytes > workspace_budget:
            return 0
        if max_alloc > 0 and largest_bytes > max_alloc:
            return 0
        if capacity < requested:
            log_warn(
                f"[S2] GPU-native candidate budget reduced from {requested:,} to {capacity:,} "
                f"for depth {max_depth} by the Stage-2 workspace estimate "
                f"({total_bytes / (1024 ** 2):.0f} MiB; {budget_fraction:.0%} of configured VRAM budget). "
                "OpenCL does not report portable live-free VRAM."
            )
        return capacity

    def _generate_stage2_gpu_chains(self, base_words, depth, count, prepared, *,
                                    exclude_chains=None, stream_id=0, _silent=False):
        """Generate, deduplicate and Bloom-check Stage-2 chains entirely on GPU."""
        if count <= 0:
            return Counter()
        if not self.kernel_stage2_generate or not self.kernel_stage2_compact:
            return None

        requested_count = int(count)
        count = self._stage2_gpu_candidate_capacity(
            requested_count, int(self.params.get('MAX_CHAIN_DEPTH', depth)),
        )
        if count <= 0:
            log_warn(f"[S2] GPU-native depth {depth} skipped: Stage-2 workspace exceeds the configured VRAM budget")
            return Counter()

        ordinary_atoms, ordinary_prefix, ordinary_count = self._stage2_bucket_arrays(
            prepared['valid_costs'], prepared['valid_buckets'],
        )
        a_atoms, a_prefix, a_count = self._stage2_bucket_arrays(
            prepared['a_string_costs'], prepared['a_string_buckets'],
        )
        all_atoms, all_prefix, all_count = self._stage2_bucket_arrays(
            prepared['all_costs'], prepared['all_buckets'],
        )
        if ordinary_count:
            hot_costs, hot_buckets = prepared['hot_costs'], prepared['hot_buckets']
            hot_a_costs, hot_a_buckets = prepared['hot_a_string_costs'], prepared['hot_a_string_buckets']
            min_ordinary_cost = int(prepared['min_cost'])
        else:
            hot_costs, hot_buckets = prepared['hot_all_costs'], prepared['hot_all_buckets']
            hot_a_costs, hot_a_buckets = [], []
            min_ordinary_cost = int(prepared['all_costs'][0]) if prepared['all_costs'] else 32
        hot_atoms, hot_prefix, hot_count = self._stage2_bucket_arrays(hot_costs, hot_buckets)
        hot_a_atoms, hot_a_prefix, hot_a_count = self._stage2_bucket_arrays(hot_a_costs, hot_a_buckets)
        if not all_count:
            return Counter()

        try:
            a_fraction = float(os.environ.get('RULEST_STAGE2_A_CHAIN_FRACTION', '0.15'))
        except (TypeError, ValueError):
            a_fraction = 0.15
        if not 0.0 <= a_fraction <= 1.0:
            a_fraction = 0.15
        try:
            max_a_atoms = int(os.environ.get('RULEST_STAGE2_A_CHAIN_MAX_A_STRINGS', '1'))
        except (TypeError, ValueError):
            max_a_atoms = 1
        if max_a_atoms not in (1, 2):
            max_a_atoms = 1

        min_a_cost = int(prepared['min_a_string_cost'])
        min_all_cost = int(prepared['all_costs'][0]) if prepared['all_costs'] else 32
        bucket_data = {
            'ordinary_atoms': ordinary_atoms, 'ordinary_prefix': ordinary_prefix,
            'a_atoms': a_atoms, 'a_prefix': a_prefix,
            'hot_atoms': hot_atoms, 'hot_prefix': hot_prefix,
            'hot_a_atoms': hot_a_atoms, 'hot_a_prefix': hot_a_prefix,
            'all_atoms': all_atoms, 'all_prefix': all_prefix,
            'ordinary_count': ordinary_count, 'a_count': a_count,
            'all_count': all_count, 'hot_count': hot_count, 'hot_a_count': hot_a_count,
            'min_ordinary_cost': min_ordinary_cost,
            'min_a_cost': min_a_cost if a_count else min_all_cost,
        }

        # Open-addressing table persists across generator launches, so duplicate
        # sequences are filtered on-device across the complete depth budget.
        target_table = max(1024, int(count * 1.5))
        dedup_size = 1 << (target_table - 1).bit_length()
        mf = cl.mem_flags
        dedup_buf = cl.Buffer(
            self.context, mf.READ_WRITE | mf.COPY_HOST_PTR,
            hostbuf=np.zeros(dedup_size, dtype=np.uint32),
        )
        unique_count_buf = cl.Buffer(
            self.context, mf.READ_WRITE | mf.COPY_HOST_PTR,
            hostbuf=np.zeros(1, dtype=np.uint32),
        )
        persistent_sequences_buf = cl.Buffer(
            self.context, mf.READ_WRITE, max(4, count * max(1, int(self.params.get('MAX_CHAIN_DEPTH', depth))) * 4),
        )
        persistent_depths_buf = cl.Buffer(
            self.context, mf.READ_WRITE, max(4, count * 4),
        )
        # exclude_chains is already an exact membership index from the caller.
        # Do not expand it into another Python set for every chain depth.
        seen_positive = exclude_chains if exclude_chains is not None else ()
        result = Counter()
        attempts_total = 0
        max_attempts = max(count, count * MAX_ATTEMPTS_MULTIPLIER)
        hot_target = int(count * HOT_RULE_RATIO) if (hot_count or hot_a_count) else 0
        seed_base = self.params.get('RNG_SEED')
        if seed_base is None:
            seed_base = random.getrandbits(32)
        seed_base = (int(seed_base) + int(stream_id) * 0x9E3779B1 + int(depth) * 0x85EBCA6B) & 0xFFFFFFFF
        if seed_base == 0:
            seed_base = 0xA341316C

        generated_unique = 0
        try:
            for phase_target, use_hot in ((hot_target, True), (count, False)):
                phase_attempts = 0
                while generated_unique < phase_target and phase_attempts < max_attempts:
                    if _kb.poll():
                        break
                    remaining = count - generated_unique
                    request = min(65_536, max(1, remaining))
                    request = min(request, max_attempts - attempts_total)
                    if request <= 0:
                        break
                    seed = (seed_base + attempts_total * 0x9E3779B9) & 0xFFFFFFFF
                    batch_hits = self._generate_and_count_stage2_batch(
                        base_words, depth, request, bucket_data,
                        seed=seed, hot_attempts=request if use_hot else 0,
                        max_a_atoms=max_a_atoms, a_fraction=a_fraction,
                        dedup_buf=dedup_buf, dedup_size=dedup_size,
                        unique_count_buf=unique_count_buf,
                        persistent_sequences_buf=persistent_sequences_buf,
                        persistent_depths_buf=persistent_depths_buf,
                    )
                    if batch_hits is None:
                        return None
                    for chain, hits in batch_hits.items():
                        if chain not in seen_positive:
                            result[chain] += int(hits)
                    attempts_total += request
                    phase_attempts += request
                    generated_host = np.zeros(1, dtype=np.uint32)
                    cl.enqueue_copy(self.queue, generated_host, unique_count_buf).wait()
                    generated_unique = min(int(generated_host[0]), count)
                    if generated_unique >= count or _kb.poll():
                        break
                if generated_unique >= count or _kb.poll():
                    break
        finally:
            try:
                dedup_buf.release()
            except Exception:
                pass
            try:
                unique_count_buf.release()
            except Exception:
                pass
            try:
                persistent_sequences_buf.release()
            except Exception:
                pass
            try:
                persistent_depths_buf.release()
            except Exception:
                pass

        log_info(
            f"[S2]    GPU chain generation d{depth}: {generated_unique:,}/{count:,} unique sequences "
            f"from {attempts_total:,} attempts; Bloom-positive={len(result):,}"
        )
        return result

    def _gen_random_chains(self, depth, count, valid, hot, existing, new_set,
                           *, prepared=None, activity=None, stats=None):
        """Generate bounded chains with A-string atoms in any sampled position."""
        started = time.perf_counter()
        if count <= 0 or depth <= 0 or not valid:
            if stats is not None:
                stats.append({"depth": depth, "target": count, "generated": 0,
                              "attempts": 0, "seconds": time.perf_counter() - started})
            return set()

        if prepared is None:
            prepared = self._build_chain_generation_data(valid, hot, activity=activity)
        if not prepared:
            return set()

        valid_costs = prepared["valid_costs"]
        valid_buckets = prepared["valid_buckets"]
        valid_prefix = prepared["valid_prefix"]
        hot_costs = prepared["hot_costs"]
        hot_buckets = prepared["hot_buckets"]
        hot_prefix = prepared["hot_prefix"]
        a_costs = prepared["a_string_costs"]
        a_buckets = prepared["a_string_buckets"]
        a_prefix = prepared["a_string_prefix"]
        hot_a_costs = prepared["hot_a_string_costs"]
        hot_a_buckets = prepared["hot_a_string_buckets"]
        hot_a_prefix = prepared["hot_a_string_prefix"]
        all_costs = prepared["all_costs"]
        all_buckets = prepared["all_buckets"]
        all_prefix = prepared["all_prefix"]
        hot_all_costs = prepared["hot_all_costs"]
        hot_all_buckets = prepared["hot_all_buckets"]
        hot_all_prefix = prepared["hot_all_prefix"]
        ordinary_count = prepared["ordinary_count"]
        a_string_count = prepared["a_string_count"]
        min_cost = prepared["min_cost"]
        min_a_string_cost = prepared["min_a_string_cost"]

        def _pick(costs, buckets, prefix_totals, max_cost):
            """Uniformly pick one eligible atom using precomputed prefix counts."""
            if not costs:
                return None
            bucket_limit = bisect.bisect_right(costs, max_cost) - 1
            if bucket_limit < 0:
                return None
            eligible_total = prefix_totals[bucket_limit]
            if eligible_total <= 0:
                return None
            draw = random.randrange(eligible_total)
            bucket_index = bisect.bisect_right(prefix_totals, draw, 0, bucket_limit + 1)
            previous_total = prefix_totals[bucket_index - 1] if bucket_index else 0
            bucket = buckets[bucket_index]
            return bucket[draw - previous_total], costs[bucket_index]

        # RULEOPS_STAGE2_A_CHAIN_BALANCE_V2: a fixed, tunable share prevents A-heavy pools
        # from turning most random Stage-2 chains into A-containing chains.
        try:
            a_chain_probability = float(os.environ.get('RULEST_STAGE2_A_CHAIN_FRACTION', '0.15'))
        except (TypeError, ValueError):
            a_chain_probability = 0.15
        if not 0.0 <= a_chain_probability <= 1.0:
            a_chain_probability = 0.15
        try:
            max_a_strings_per_chain = int(
                os.environ.get('RULEST_STAGE2_A_CHAIN_MAX_A_STRINGS', '1')
            )
        except (TypeError, ValueError):
            max_a_strings_per_chain = 1
        if max_a_strings_per_chain not in (1, 2):
            max_a_strings_per_chain = 1

        # Use as many distinct A-string atoms as the configured maximum, chain
        # depth and sampled pool allow. Explicit seed chains are not rewritten.
        a_strings_per_chain = min(
            max_a_strings_per_chain, int(depth), int(a_string_count)
        )
        if not a_strings_per_chain or (
            a_strings_per_chain < int(depth) and not ordinary_count
        ):
            a_chain_probability = 0.0

        # Rotate through all position combinations so one- and two-A-string
        # chains are not biased toward the first slots. Advance on attempts,
        # including rejected/duplicate candidates, as in the original sampler.
        a_position_combinations = (
            list(itertools.combinations(range(int(depth)), a_strings_per_chain))
            if a_strings_per_chain else []
        )
        a_position_cursor = 0

        def _pick_a_string(max_cost, excluded):
            """Pick an eligible A-string atom, preferring a distinct atom."""
            for _ in range(16):
                picked = _pick(a_costs, a_buckets, a_prefix, max_cost)
                if picked is None or picked[0] not in excluded:
                    return picked
            # Rare tiny-pool fallback: reservoir-sample an eligible token
            # without constructing a duplicate list of candidate atoms.
            bucket_limit = bisect.bisect_right(a_costs, max_cost) - 1
            eligible_count = 0
            chosen = None
            if bucket_limit >= 0:
                for bucket_index, bucket in enumerate(a_buckets[:bucket_limit + 1]):
                    for token in bucket:
                        if token in excluded:
                            continue
                        eligible_count += 1
                        if random.randrange(eligible_count) == 0:
                            chosen = (token, a_costs[bucket_index])
            if chosen is not None:
                return chosen
            return _pick(a_costs, a_buckets, a_prefix, max_cost)

        def _draw_chain(use_hot):
            nonlocal a_position_cursor
            if not all_costs:
                return None

            # Reserve a bounded share of Stage-2 attempts for a chain with the
            # selected number (one or two) of A-string atoms. Remaining slots
            # use ordinary atoms; the A positions rotate across all combinations.
            force_a_string = (
                int(depth) >= 2
                and bool(a_position_combinations)
                and bool(a_costs)
                and (bool(valid_costs) or a_strings_per_chain == int(depth))
                and random.random() < min(0.5, a_chain_probability)
            )
            if force_a_string:
                a_positions = a_position_combinations[
                    a_position_cursor % len(a_position_combinations)
                ]
                a_position_cursor += 1
                a_position_set = set(a_positions)
                ordinary_positions = [
                    index for index in range(int(depth)) if index not in a_position_set
                ]
                hot_position = (
                    random.choice(ordinary_positions)
                    if use_hot and hot_buckets and ordinary_positions else -1
                )
                parts = []
                selected_a_atoms = set()
                remaining = 31
                for index in range(int(depth)):
                    slots_after = int(depth) - index - 1
                    future_a_slots = sum(position > index for position in a_positions)
                    future_ordinary_slots = slots_after - future_a_slots
                    reserve = (
                        future_a_slots * min_a_string_cost
                        + future_ordinary_slots * min_cost
                    )
                    max_cost = remaining - reserve
                    if index in a_position_set:
                        picked = _pick_a_string(max_cost, selected_a_atoms)
                        if picked is not None:
                            selected_a_atoms.add(picked[0])
                    elif index == hot_position:
                        picked = _pick(hot_costs, hot_buckets, hot_prefix, max_cost)
                        if picked is None:
                            picked = _pick(valid_costs, valid_buckets, valid_prefix, max_cost)
                    else:
                        picked = _pick(valid_costs, valid_buckets, valid_prefix, max_cost)
                    if picked is None:
                        return None
                    token, token_cost = picked
                    parts.append(token)
                    remaining -= token_cost
                candidate = ' '.join(parts)
                if len(candidate.encode('utf-8', errors='surrogateescape')) > MAX_CHAIN_STRING_LEN - 1:
                    return None
                return candidate

            # Ordinary-only candidates use ordinary atoms. A-only pools
            # retain the legacy all-atom fallback so they remain generatable.
            sampler_costs = valid_costs if valid_costs else all_costs
            sampler_buckets = valid_buckets if valid_costs else all_buckets
            sampler_prefix = valid_prefix if valid_costs else all_prefix
            sampler_hot_costs = hot_costs if valid_costs else hot_all_costs
            sampler_hot_buckets = hot_buckets if valid_costs else hot_all_buckets
            sampler_hot_prefix = hot_prefix if valid_costs else hot_all_prefix
            min_sampler_cost = sampler_costs[0] if sampler_costs else 32
            if int(depth) * min_sampler_cost > 31:
                return None
            hot_position = random.randrange(int(depth)) if use_hot and sampler_hot_costs else -1
            parts = []
            remaining = 31
            for index in range(int(depth)):
                reserve = (int(depth) - index - 1) * min_sampler_cost
                max_cost = remaining - reserve
                if index == hot_position:
                    picked = _pick(sampler_hot_costs, sampler_hot_buckets, sampler_hot_prefix, max_cost)
                    if picked is None:
                        picked = _pick(sampler_costs, sampler_buckets, sampler_prefix, max_cost)
                else:
                    picked = _pick(sampler_costs, sampler_buckets, sampler_prefix, max_cost)
                if picked is None:
                    return None
                token, token_cost = picked
                parts.append(token)
                remaining -= token_cost
            candidate = ' '.join(parts)
            if len(candidate.encode('utf-8', errors='surrogateescape')) > MAX_CHAIN_STRING_LEN - 1:
                return None
            return candidate

        generated = set()
        max_attempts = max(count, count * MAX_ATTEMPTS_MULTIPLIER)
        hot_budget = int(count * HOT_RULE_RATIO) if hot_buckets else 0
        attempts_total = 0
        # First fill the hot quota, then top up using the complete pool.
        for target, use_hot in ((hot_budget, True), (count, False)):
            attempts = 0
            while len(generated) < target and attempts < max_attempts:
                if _kb.poll():
                    break
                attempts += 1
                attempts_total += 1
                candidate = _draw_chain(use_hot)
                if candidate is not None and candidate not in existing and candidate not in generated and candidate not in new_set:
                    generated.add(candidate)
                if activity is not None and attempts_total % 8192 == 0:
                    activity.set_desc(
                        f"[S2] Generating depth-{depth} | accepted={len(generated):,}/{count:,} "
                        f"attempts={attempts_total:,}"
                    )
            if _kb.poll():
                break

        elapsed = time.perf_counter() - started
        if stats is not None:
            stats.append({"depth": depth, "target": count, "generated": len(generated),
                          "attempts": attempts_total, "seconds": elapsed})
        return generated

    def build_numeric_seed_families(self, max_depth):
        digits = '0123456789'
        sbd = defaultdict(set)
        # A
        for depth in range(1, min(4, max_depth)+1):
            if _kb.poll(): return dict(sbd)
            for combo in itertools.product(digits, repeat=depth):
                if _kb.poll(): return dict(sbd)
                sbd[depth].add(' '.join(f'^{ch}' for ch in reversed(combo)))
        # B
        for depth in range(1, min(4, max_depth)+1):
            if _kb.poll(): return dict(sbd)
            for combo in itertools.product(digits, repeat=depth):
                if _kb.poll(): return dict(sbd)
                sbd[depth].add(' '.join(f'${ch}' for ch in combo))
        # C
        for depth in range(1, min(4, max_depth)+1):
            for ops in itertools.product(['^','$'], repeat=depth):
                for position, digs in enumerate(itertools.product(digits, repeat=depth)):
                    if position % 512 == 0 and _kb.poll(): return dict(sbd)
                    sbd[depth].add(' '.join(f'{o}{d}' for o,d in zip(ops,digs)))
        # D
        transform_ops = ['l','u','c','C','t','r','d','f','E','k','K','{','}','[',']']
        t_digit_ops = [f'^{d}' for d in digits] + [f'${d}' for d in digits] + ['[',']']
        for depth in range(2, min(4, max_depth)+1):
            if _kb.poll(): return dict(sbd)
            for t_op in transform_ops:
                if _kb.poll(): return dict(sbd)
                for position, ops in enumerate(itertools.product(t_digit_ops, repeat=depth-1)):
                    if position % 512 == 0 and _kb.poll(): return dict(sbd)
                    seed = f"{t_op} {' '.join(ops)}"
                    if HashcatRuleValidator.validate_rule_for_gpu(seed):
                        sbd[depth].add(seed)
        # E (dates)
        days = [f"{d:02d}" for d in range(1,32)]
        months = [f"{m:02d}" for m in range(1,13)]
        years2 = [f"{y:02d}" for y in range(60,100)] + [f"{y:02d}" for y in range(0,31)]
        years4 = [str(y) for y in range(1960,2031)]
        date4 = set(); date6 = set(); date8 = set()
        for d in days:
            if _kb.poll(): return dict(sbd)
            for m in months:
                date4.add(d+m); date4.add(m+d)
        for y in years4: date4.add(y)
        for d in days:
            if _kb.poll(): return dict(sbd)
            for m in months:
                for position, y in enumerate(years2):
                    if position % 32 == 0 and _kb.poll(): return dict(sbd)
                    date6.add(d+m+y); date6.add(m+d+y)
        for d in days:
            if _kb.poll(): return dict(sbd)
            for m in months:
                for position, y in enumerate(years4):
                    if position % 32 == 0 and _kb.poll(): return dict(sbd)
                    date8.add(d+m+y); date8.add(m+d+y)
        for dset,bd in ((date4,4),(date6,6),(date8,8)):
            if _kb.poll(): return dict(sbd)
            if bd>max_depth: continue
            for ds in dset:
                if _kb.poll(): return dict(sbd)
                sbd[bd].add(' '.join(f'${c}' for c in ds))
                sbd[bd].add(' '.join(f'^{c}' for c in reversed(ds)))
        if max_depth>=5:
            for position, ds in enumerate(date4):
                if position % 128 == 0 and _kb.poll(): return dict(sbd)
                app = ' '.join(f'${c}' for c in ds)
                pre = ' '.join(f'^{c}' for c in reversed(ds))
                for t_op in transform_ops:
                    for chain in (f"{t_op} {app}", f"{t_op} {pre}"):
                        if HashcatRuleValidator.validate_rule_for_gpu(chain):
                            sbd[5].add(chain)
        bracket_ops = ['[',']']
        for dset,bd,br in ((date4,4,range(2,5)),(date6,6,range(1,3)),(date8,8,range(1,2))):
            if _kb.poll(): return dict(sbd)
            for num_b in br:
                if _kb.poll(): return dict(sbd)
                nd = bd+num_b
                if nd>max_depth: continue
                for brackets in itertools.product(bracket_ops, repeat=num_b):
                    bpfx = ' '.join(brackets)
                    for position, ds in enumerate(dset):
                        if position % 256 == 0 and _kb.poll(): return dict(sbd)
                        app = ' '.join(f'${c}' for c in ds)
                        pre = ' '.join(f'^{c}' for c in reversed(ds))
                        for chain in (f"{bpfx} {app}", f"{bpfx} {pre}"):
                            if HashcatRuleValidator.validate_rule_for_gpu(chain):
                                sbd[nd].add(chain)
        # F
        for depth in range(1, min(3,max_depth)+1):
            if _kb.poll(): return dict(sbd)
            for combo in itertools.product(SPECIAL_CHARS_TOP, repeat=depth):
                if _kb.poll(): return dict(sbd)
                chain = ' '.join(f'${ch}' for ch in combo)
                if HashcatRuleValidator.validate_rule_for_gpu(chain): sbd[depth].add(chain)
        # G
        for depth in range(1, min(3,max_depth)+1):
            if _kb.poll(): return dict(sbd)
            for combo in itertools.product(SPECIAL_CHARS_TOP, repeat=depth):
                if _kb.poll(): return dict(sbd)
                chain = ' '.join(f'^{ch}' for ch in reversed(combo))
                if HashcatRuleValidator.validate_rule_for_gpu(chain): sbd[depth].add(chain)
        # H
        sp_ops_top = [f'${ch}' for ch in SPECIAL_CHARS_TOP] + [f'^{ch}' for ch in SPECIAL_CHARS_TOP]
        for depth in range(2, min(3,max_depth)+1):
            if _kb.poll(): return dict(sbd)
            for t_op in transform_ops:
                if _kb.poll(): return dict(sbd)
                for ops in itertools.product(sp_ops_top, repeat=depth-1):
                    seed = f"{t_op} {' '.join(ops)}"
                    if HashcatRuleValidator.validate_rule_for_gpu(seed): sbd[depth].add(seed)
        # I
        for depth in range(2, min(4,max_depth)+1):
            if _kb.poll(): return dict(sbd)
            n_digits = depth-1
            for position, digit_combo in enumerate(itertools.product(digits, repeat=n_digits)):
                if position % 128 == 0 and _kb.poll(): return dict(sbd)
                for sp in SPECIAL_CHARS_CORE:
                    app = ' '.join(f'${d}' for d in digit_combo) + f' ${sp}'
                    if HashcatRuleValidator.validate_rule_for_gpu(app): sbd[depth].add(app)
                    pre = f'^{sp} ' + ' '.join(f'^{d}' for d in reversed(digit_combo))
                    if HashcatRuleValidator.validate_rule_for_gpu(pre): sbd[depth].add(pre)
        # J
        for op in LEET_OPS:
            if _kb.poll(): return dict(sbd)
            if HashcatRuleValidator.validate_rule_for_gpu(op): sbd[1].add(op)
        if max_depth>=2:
            leet_followup = [f'${d}' for d in digits] + [f'^{d}' for d in digits] + \
                            [f'${ch}' for ch in SPECIAL_CHARS_CORE] + [f'^{ch}' for ch in SPECIAL_CHARS_CORE]
            for leet_op in LEET_OPS:
                if _kb.poll(): return dict(sbd)
                for position, follow in enumerate(leet_followup):
                    if position % 16 == 0 and _kb.poll(): return dict(sbd)
                    chain = f"{leet_op} {follow}"
                    if HashcatRuleValidator.validate_rule_for_gpu(chain): sbd[2].add(chain)
            for l1 in LEET_OPS:
                for l2 in LEET_OPS:
                    if _kb.poll(): return dict(sbd)
                    if l1!=l2 and HashcatRuleValidator.validate_rule_for_gpu(f"{l1} {l2}"):
                        sbd[2].add(f"{l1} {l2}")
        # K
        if max_depth>=2:
            for t1 in transform_ops:
                for t2 in transform_ops:
                    if _kb.poll(): return dict(sbd)
                    chain = f"{t1} {t2}"
                    if HashcatRuleValidator.validate_rule_for_gpu(chain): sbd[2].add(chain)
        # L
        for depth in range(2, min(3,max_depth)+1):
            n_digits = depth-1
            for sp in SPECIAL_CHARS_CORE:
                for position, digit_combo in enumerate(itertools.product(digits, repeat=n_digits)):
                    if position % 128 == 0 and _kb.poll(): return dict(sbd)
                    app = f'${sp} ' + ' '.join(f'${d}' for d in digit_combo)
                    if HashcatRuleValidator.validate_rule_for_gpu(app): sbd[depth].add(app)
                    pre = ' '.join(f'^{d}' for d in digit_combo) + f' ^{sp}'
                    if HashcatRuleValidator.validate_rule_for_gpu(pre): sbd[depth].add(pre)
        # M
        if max_depth>=2:
            for leet_op in LEET_OPS:
                for t_op in transform_ops:
                    if _kb.poll(): return dict(sbd)
                    if HashcatRuleValidator.validate_rule_for_gpu(f"{leet_op} {t_op}"):
                        sbd[2].add(f"{leet_op} {t_op}")
                    if HashcatRuleValidator.validate_rule_for_gpu(f"{t_op} {leet_op}"):
                        sbd[2].add(f"{t_op} {leet_op}")
        # N – Combined Prefix + Suffix: combinations of characters and digits on both ends
        chars_n = list(digits) + list(SPECIAL_CHARS_CORE)
        if max_depth >= 2:
            for px in chars_n:
                if _kb.poll(): return dict(sbd)
                for sx in chars_n:
                    chain = f'^{px} ${sx}'
                    if HashcatRuleValidator.validate_rule_for_gpu(chain):
                        sbd[2].add(chain)
        if max_depth >= 3:
            for a, b, c in itertools.product(chars_n, repeat=3):
                if _kb.poll(): return dict(sbd)
                for chain in (f'^{a} ^{b} ${c}', f'^{a} ${b} ${c}'):
                    if HashcatRuleValidator.validate_rule_for_gpu(chain):
                        sbd[3].add(chain)
        if max_depth >= 4:
            for a, b in itertools.product(digits, repeat=2):
                if _kb.poll(): return dict(sbd)
                for c, d in itertools.product(chars_n, repeat=2):
                    for chain in (f'^{a} ^{b} ${c} ${d}', f'^{c} ^{d} ${a} ${b}'):
                        if HashcatRuleValidator.validate_rule_for_gpu(chain):
                            sbd[4].add(chain)
            for a, b, c in itertools.product(digits, repeat=3):
                if _kb.poll(): return dict(sbd)
                for d in chars_n:
                    for chain in (f'^{a} ^{b} ^{c} ${d}', f'^{d} ${a} ${b} ${c}'):
                        if HashcatRuleValidator.validate_rule_for_gpu(chain):
                            sbd[4].add(chain)
        # O – Internal Insertions: inserting digits and characters inside words
        insert_pos = list(range(0, 6))  # i0 .. i5
        insert_chars = list(digits) + list(SPECIAL_CHARS_CORE)
        for pos in insert_pos:
            if _kb.poll(): return dict(sbd)
            for ch in insert_chars:
                seed = f'i{pos}{ch}'
                if HashcatRuleValidator.validate_rule_for_gpu(seed):
                    sbd[1].add(seed)
        if max_depth >= 2:
            for pos in insert_pos:
                if _kb.poll(): return dict(sbd)
                for ch in insert_chars:
                    for t in ('l', 'u', 'c', 'C', 't', 'r'):
                        for chain in (f'{t} i{pos}{ch}', f'i{pos}{ch} {t}'):
                            if HashcatRuleValidator.validate_rule_for_gpu(chain):
                                sbd[2].add(chain)
                    for d in digits:
                        for chain in (f'i{pos}{ch} ${d}', f'^{d} i{pos}{ch}'):
                            if HashcatRuleValidator.validate_rule_for_gpu(chain):
                                sbd[2].add(chain)
        if max_depth >= 3:
            for p1 in range(0, 4):
                for p2 in range(p1 + 1, 5):
                    if _kb.poll(): return dict(sbd)
                    for c1 in digits:
                        for c2 in digits:
                            chain = f'i{p1}{c1} i{p2}{c2}'
                            if HashcatRuleValidator.validate_rule_for_gpu(chain):
                                sbd[3].add(chain)
        # P – Extended Numeric Patterns: additional numeric patterns
        # repeated digits and short popular sequences
        popular_pats = [
            '00', '11', '22', '33', '44', '55', '66', '77', '88', '99',
            '000', '111', '222', '333', '444', '555', '666', '777', '888', '999',
            '0000', '1111', '2222', '3333', '4444', '5555', '6666', '7777', '8888', '9999',
            '123', '321', '0123', '1234', '4321', '2345', '5432', '6789', '9876',
            '1357', '2468', '1122', '2211', '1212', '2121', '1221', '2112',
            '1337', '7331', '420', '007', '69', '666', '777', '999',
            '2020', '2021', '2022', '2023', '2024', '2025', '2026',
            '2010', '2015', '2019', '2000', '1990', '1999', '1980', '1970', '1960',
        ]
        for pat in popular_pats:
            L = len(pat)
            if L > max_depth or L < 1:
                continue
            if _kb.poll(): return dict(sbd)
            app = ' '.join(f'${c}' for c in pat)
            pre = ' '.join(f'^{c}' for c in reversed(pat))
            if HashcatRuleValidator.validate_rule_for_gpu(app):
                sbd[L].add(app)
            if HashcatRuleValidator.validate_rule_for_gpu(pre):
                sbd[L].add(pre)
        # additional pure digit products limited for length 3-4 (low diversity)
        for length in (3, 4):
            if length > max_depth:
                continue
            for combo in itertools.product(digits, repeat=length):
                if length >= 3 and len(set(combo)) > 2:
                    continue
                if _kb.poll(): return dict(sbd)
                pat = ''.join(combo)
                app = ' '.join(f'${c}' for c in pat)
                pre = ' '.join(f'^{c}' for c in reversed(pat))
                if HashcatRuleValidator.validate_rule_for_gpu(app):
                    sbd[length].add(app)
                if HashcatRuleValidator.validate_rule_for_gpu(pre):
                    sbd[length].add(pre)
        # Q – Extended Date + Special: combinations of dates and special characters
        if max_depth >= 5:
            for position, ds in enumerate(date4):
                if position % 64 == 0 and _kb.poll(): return dict(sbd)
                app = ' '.join(f'${c}' for c in ds)
                pre = ' '.join(f'^{c}' for c in reversed(ds))
                for sp in SPECIAL_CHARS_CORE:
                    for chain in (
                        f'{app} ${sp}',
                        f'^{sp} {pre}',
                        f'{app} ^{sp}',
                        f'${sp} {pre}',
                    ):
                        if HashcatRuleValidator.validate_rule_for_gpu(chain):
                            sbd[5].add(chain)
        if max_depth >= 6:
            # special + date + special (sampled to control size)
            for position, ds in enumerate(date4):
                if position % 2 != 0:
                    continue
                if position % 128 == 0 and _kb.poll(): return dict(sbd)
                app = ' '.join(f'${c}' for c in ds)
                for sp1 in SPECIAL_CHARS_CORE[:5]:
                    for sp2 in SPECIAL_CHARS_CORE[:5]:
                        chain = f'^{sp1} {app} ${sp2}'
                        if HashcatRuleValidator.validate_rule_for_gpu(chain):
                            sbd[6].add(chain)
        if max_depth >= 7:
            # transform + date + special
            for position, ds in enumerate(date4):
                if position % 3 != 0:
                    continue
                if position % 128 == 0 and _kb.poll(): return dict(sbd)
                app = ' '.join(f'${c}' for c in ds)
                pre = ' '.join(f'^{c}' for c in reversed(ds))
                for t_op in ('l', 'u', 'c', 't'):
                    for sp in SPECIAL_CHARS_CORE:
                        for chain in (f'{t_op} {app} ${sp}', f'{t_op} ^{sp} {pre}'):
                            if HashcatRuleValidator.validate_rule_for_gpu(chain):
                                sbd[7].add(chain)
        return dict(sbd)


    def _run_stage_s_gpu_native(self, base_words, bloom_filter, *, max_depth=None,
                                extra_seed_chains=None, _silent=False,
                                _position=None, _label=None, _stage_s_shard=(0, 1),
                                _progress_callback=None):
        """Generate deterministic Stage-S Cartesian families on-device.

        Compact Cartesian and date manifests cross the host/device boundary.
        OpenCL expands all deterministic built-in A-Q families into atom
        indices; only externally supplied seed chains are streamed as bounded
        index batches. The full SBD string sets are never materialized in RAM.
        """
        max_depth = max(1, int(max_depth or self.params.get('MAX_CHAIN_DEPTH', 2)))
        shard_index, shard_count = _stage_s_shard or (0, 1)
        shard_count = max(1, int(shard_count))
        shard_index = int(shard_index) % shard_count
        if self.bloom_buf is None:
            self.upload_bloom_filter(bloom_filter)
        if not self.program and not self.compile_kernel():
            log_warn("[SEED] GPU Stage-S kernel compilation failed; requesting compatibility fallback")
            return None
        if not self.kernel_stage_s_generate or not self.kernel_stage2_compact or not self.kernel_chain_count:
            log_warn("[SEED] GPU Stage-S generator unavailable; retaining legacy seed-family path")
            return None

        # A generator can only be traversed once. Keep iterable inputs replayable
        # because manifest construction, exact progress counting and bounded
        # fixed-seed streaming each inspect the same source rows. Normal callers
        # pass a list/tuple, so this does not duplicate their underlying strings.
        if extra_seed_chains is None:
            extra_seed_chains = ()
        elif iter(extra_seed_chains) is extra_seed_chains:
            extra_seed_chains = tuple(extra_seed_chains)

        line_mode = not getattr(sys.stdout, "isatty", lambda: False)()
        with ActivityHeartbeat(
            "[STAGE S] Building compact GPU-native family manifest",
            interval=1.0, line_mode=line_mode,
        ) as activity:
            activity.set_desc("[STAGE S] Enumerating Cartesian family descriptors")
            manifest = build_stage_s_gpu_manifest(max_depth, extra_seed_chains)
            fixed_plan = manifest["fixed_sequence_plan"]
            activity.set_desc("[STAGE S] Preparing compact date-family descriptors", force=True)
            date_manifest = build_stage_s_date_manifest(max_depth, manifest['atom_index'])
            atoms = manifest['atoms']
            activity.set_desc(
                f"[STAGE S] Manifest ready | atoms={len(atoms):,}, "
                f"Cartesian={manifest['cartesian_count']:,}, dates={date_manifest['candidate_count']:,}",
                force=True,
            )
            fixed_total = count_stage_s_fixed_sequences(
                max_depth, manifest['atom_index'], fixed_plan
            )
            activity.set_desc(
                f"[STAGE S] Workload counted | external={fixed_total:,} chains",
                force=True,
            )
        if date_manifest['descriptor_count'] and not self.kernel_stage_s_dates:
            log_warn("[SEED] GPU Stage-S date kernel unavailable; requesting compatibility fallback")
            return None
        if not atoms:
            log_info("[SEED] No valid Stage-S atom choices")
            return Counter()
        log_info(
            f"[SEED] GPU-native manifest ready: atoms={len(atoms):,}, "
            f"Cartesian={manifest['cartesian_count']:,}, dates={date_manifest['candidate_count']:,}, "
            f"external={fixed_total:,}"
        )
        with ActivityHeartbeat(
            f"[STAGE S] Preparing GPU atom and BASE buffers | atoms={len(atoms):,}",
            interval=1.0, line_mode=line_mode,
        ) as activity:
            self.prepare_atomic_rule_pool(atoms)
            activity.set_desc("[STAGE S] Uploading compact atom/date descriptors")
            rb, rbo, rbl = self._get_rules_buffers(cl.mem_flags)
            activity.set_desc("[STAGE S] Making BASE words resident on GPU")
            try:
                self.set_base_words(base_words)
            except OverflowError as exc:
                self._base_words_precomputed = None
                self._base_words_owner = None
                log_warn(f"[SEED] Full BASE flatten unavailable ({exc}); using bounded word uploads")

        n_words_total = (len(self._base_words_precomputed[1])
                         if self._base_words_precomputed is not None else len(base_words))
        if n_words_total <= 0:
            return Counter()
        resident_base = self._ensure_base_word_device_buffers()
        word_batch_size = max(1, int(self.params.get('WORD_SUB_BATCH', 20_000)))
        chain_batch_size = max(256, min(8_192, int(self.params.get('CHAINS_PER_BATCH', 2_000))))
        max_depth = int(self.params.get('MAX_CHAIN_DEPTH', max_depth))
        max_depth = max(1, max_depth)

        mf = cl.mem_flags
        device_buffers = []

        def host_buffer(array, flags=mf.READ_ONLY):
            arr = np.ascontiguousarray(array)
            if arr.nbytes == 0:
                arr = np.zeros(1, dtype=arr.dtype if arr.dtype != np.dtype('O') else np.int32)
            buf = cl.Buffer(self.context, flags | mf.COPY_HOST_PTR, hostbuf=arr)
            device_buffers.append(buf)
            return buf

        try:
            choice_values_buf = host_buffer(manifest['choice_values'])
            slot_offsets_buf = host_buffer(manifest['slot_offsets'])
            slot_counts_buf = host_buffer(manifest['slot_counts'])
            descriptor_slot_offsets_buf = host_buffer(manifest['descriptor_slot_offsets'])
            descriptor_depths_buf = host_buffer(manifest['descriptor_depths'])
            descriptor_prefix_buf = host_buffer(manifest['descriptor_prefix'])

            # Date family E/Q is also expanded on-device. The host transfers
            # only a compact unique-date table and 20-30 family descriptors.
            date_buffer_names = (
                'date_chars', 'descriptor_starts', 'descriptor_counts',
                'descriptor_lengths', 'descriptor_modes', 'descriptor_prefix_counts',
                'descriptor_auxa_offsets', 'descriptor_auxa_counts',
                'descriptor_auxb_offsets', 'descriptor_auxb_counts',
                'descriptor_prefix', 'auxa_values', 'auxb_values',
                'digit_prefix_ids', 'digit_suffix_ids', 'bracket_ids',
            )
            date_buffers = {name: host_buffer(date_manifest[name]) for name in date_buffer_names}

            seq_buf = cl.Buffer(self.context, mf.READ_WRITE, max(4, chain_batch_size * max_depth * 4))
            depth_buf = cl.Buffer(self.context, mf.READ_WRITE, max(4, chain_batch_size * 4))
            counts_buf = cl.Buffer(self.context, mf.READ_WRITE, max(4, chain_batch_size * 4))
            compact_seq_buf = cl.Buffer(self.context, mf.WRITE_ONLY, max(4, chain_batch_size * max_depth * 4))
            compact_depth_buf = cl.Buffer(self.context, mf.WRITE_ONLY, max(4, chain_batch_size * 4))
            compact_counts_buf = cl.Buffer(self.context, mf.WRITE_ONLY, max(4, chain_batch_size * 4))
            compact_count_buf = cl.Buffer(self.context, mf.READ_WRITE, 4)
            device_buffers.extend((seq_buf, depth_buf, counts_buf, compact_seq_buf,
                                   compact_depth_buf, compact_counts_buf, compact_count_buf))

            result = Counter()
            positive_seen = set()
            processed = 0
            total_hits = 0
            descriptor_total = int(manifest['cartesian_count'])
            date_total = int(date_manifest['candidate_count'])
            # Candidate ordinals are striped over shards. Compute each shard's
            # exact workload up front so progress has a denominator and ETA.
            shard_descriptor_count = max(
                0, (descriptor_total - shard_index + shard_count - 1) // shard_count
            ) if shard_index < descriptor_total else 0
            shard_date_count = max(
                0, (date_total - shard_index + shard_count - 1) // shard_count
            ) if shard_index < date_total else 0
            shard_fixed_count = max(
                0, (fixed_total - shard_index + shard_count - 1) // shard_count
            ) if shard_index < fixed_total else 0
            progress_total = shard_descriptor_count + shard_date_count + shard_fixed_count
            progress_started = time.perf_counter()
            desc = f"  STAGE S [{_label}] " if _label else "  STAGE S "
            with tqdm(total=progress_total, desc=green(desc), unit="chain",
                      ncols=shutil.get_terminal_size((80, 24)).columns,
                      bar_format=STANDARD_PROGRESS_BAR_FORMAT, disable=_silent,
                      position=_position, leave=True) as pbar:

                def report_progress(batch_count, phase):
                    if batch_count <= 0:
                        return
                    if not _silent:
                        pbar.update(batch_count)
                        elapsed = time.perf_counter() - progress_started
                        speed_fields = _stage_s_speed_postfix(processed, n_words_total, elapsed)
                        pbar.set_postfix(
                            phase=phase, rules=f"{len(result):,}",
                            hits=f"{total_hits:,}", **speed_fields, refresh=False,
                        )
                    if _progress_callback is not None:
                        _progress_callback(batch_count, phase)

                def count_and_collect(batch_count):
                    nonlocal total_hits
                    if batch_count <= 0:
                        return
                    # Clear counters and compact count while preserving the
                    # generated sequence buffers on the device.
                    zero = np.zeros(batch_count, dtype=np.int32)
                    cl.enqueue_copy(self.queue, counts_buf, zero, is_blocking=False)
                    cl.enqueue_copy(self.queue, compact_count_buf, np.zeros(1, dtype=np.uint32), is_blocking=False)

                    for word_start in range(0, n_words_total, word_batch_size):
                        if _kb.poll():
                            break
                        n_words = min(word_batch_size, n_words_total - word_start)
                        if resident_base:
                            word_bufs = self._base_word_device_buffers
                            local_word_start = word_start
                            temp_words = None
                        else:
                            word_end = word_start + n_words
                            bd = (self.get_word_batch_data(word_start, word_end)
                                  if self._base_words_precomputed is not None
                                  else self.prepare_words_data(base_words[word_start:word_end]))
                            temp_words = (
                                host_buffer(bd['words_flat']),
                                host_buffer(bd['word_offsets']),
                                host_buffer(bd['word_lengths']),
                            )
                            word_bufs = temp_words
                            local_word_start = 0
                        global_x = ((n_words + self.local_work_size - 1) // self.local_work_size) * self.local_work_size
                        self.kernel_chain_count.set_args(
                            word_bufs[0], word_bufs[1], word_bufs[2], rb, rbo, rbl,
                            seq_buf, depth_buf, self.bloom_buf,
                            np.int32(local_word_start), np.int32(n_words), np.int32(batch_count),
                            np.int32(max_depth), counts_buf,
                        )
                        word_event = cl.enqueue_nd_range_kernel(
                            self.queue, self.kernel_chain_count,
                            (global_x, batch_count), (self.local_work_size, 1),
                        )
                        if temp_words:
                            word_event.wait()
                            for buf in temp_words:
                                try:
                                    buf.release()
                                except Exception:
                                    pass
                                if buf in device_buffers:
                                    device_buffers.remove(buf)

                    self.kernel_stage2_compact.set_args(
                        seq_buf, depth_buf, counts_buf, np.int32(batch_count), np.int32(max_depth),
                        compact_seq_buf, compact_depth_buf, compact_counts_buf, compact_count_buf,
                    )
                    global_size = ((batch_count + self.local_work_size - 1) // self.local_work_size) * self.local_work_size
                    cl.enqueue_nd_range_kernel(self.queue, self.kernel_stage2_compact,
                                               (global_size,), (self.local_work_size,))
                    if not self._safe_queue_finish():
                        raise RuntimeError("OpenCL queue failed during Stage-S batch")
                    positive_count = np.zeros(1, dtype=np.uint32)
                    cl.enqueue_copy(self.queue, positive_count, compact_count_buf).wait()
                    n_positive = min(int(positive_count[0]), batch_count)
                    if n_positive <= 0:
                        return
                    compact_sequences = np.empty(n_positive * max_depth, dtype=np.int32)
                    compact_depths = np.empty(n_positive, dtype=np.int32)
                    compact_counts = np.empty(n_positive, dtype=np.int32)
                    _read_opencl_buffer(self.queue, compact_seq_buf, compact_sequences)
                    _read_opencl_buffer(self.queue, compact_depth_buf, compact_depths)
                    _read_opencl_buffer(self.queue, compact_counts_buf, compact_counts)
                    rows = compact_sequences.reshape(n_positive, max_depth)
                    for row, depth, hits in zip(rows, compact_depths, compact_counts):
                        depth = int(depth)
                        if depth <= 0 or int(hits) <= 0:
                            continue
                        chain = " ".join(self.gpu_rules[int(idx)] for idx in row[:depth])
                        if chain not in positive_seen:
                            positive_seen.add(chain)
                            result[chain] = int(hits)
                    total_hits += int(np.sum(compact_counts, dtype=np.int64))

                # The Cartesian products are enumerated by OpenCL. Candidate
                # batches are deliberately modest so the BASE x chain grid
                # remains bounded on smaller devices.
                pbar.set_description(green(f"  STAGE S [CARTESIAN] [{_label}] " if _label else "  STAGE S [CARTESIAN] "))
                for local_start in range(0, shard_descriptor_count, chain_batch_size):
                    if _kb.poll():
                        break
                    batch_count = min(chain_batch_size, shard_descriptor_count - local_start)
                    candidate_start = shard_index + local_start * shard_count
                    self.kernel_stage_s_generate.set_args(
                        choice_values_buf, slot_offsets_buf, slot_counts_buf,
                        descriptor_slot_offsets_buf, descriptor_depths_buf,
                        descriptor_prefix_buf, np.int32(manifest['descriptor_count']),
                        np.uint64(candidate_start), np.uint64(shard_count),
                        np.int32(batch_count), np.int32(max_depth), rbl,
                        seq_buf, depth_buf,
                    )
                    global_size = ((batch_count + self.local_work_size - 1) // self.local_work_size) * self.local_work_size
                    cl.enqueue_nd_range_kernel(self.queue, self.kernel_stage_s_generate,
                                               (global_size,), (self.local_work_size,))
                    count_and_collect(batch_count)
                    processed += batch_count
                    report_progress(batch_count, "cartesian")

                # E/Q date and date+special families are generated directly
                # by OpenCL from the uploaded compact date table.
                if date_total and not _kb.poll():
                    pbar.set_description(green(f"  STAGE S [DATES] [{_label}] " if _label else "  STAGE S [DATES] "))
                    for local_start in range(0, shard_date_count, chain_batch_size):
                        if _kb.poll():
                            break
                        batch_count = min(chain_batch_size, shard_date_count - local_start)
                        candidate_start = shard_index + local_start * shard_count
                        self.kernel_stage_s_dates.set_args(
                            date_buffers['date_chars'],
                            date_buffers['descriptor_starts'],
                            date_buffers['descriptor_counts'],
                            date_buffers['descriptor_lengths'],
                            date_buffers['descriptor_modes'],
                            date_buffers['descriptor_prefix_counts'],
                            date_buffers['descriptor_auxa_offsets'],
                            date_buffers['descriptor_auxa_counts'],
                            date_buffers['descriptor_auxb_offsets'],
                            date_buffers['descriptor_auxb_counts'],
                            date_buffers['descriptor_prefix'],
                            date_buffers['auxa_values'], date_buffers['auxb_values'],
                            date_buffers['digit_prefix_ids'], date_buffers['digit_suffix_ids'],
                            date_buffers['bracket_ids'],
                            np.int32(date_manifest['descriptor_count']),
                            np.uint64(candidate_start), np.uint64(shard_count),
                            np.int32(batch_count), np.int32(max_depth), rbl, seq_buf, depth_buf,
                        )
                        global_size = ((batch_count + self.local_work_size - 1) // self.local_work_size) * self.local_work_size
                        cl.enqueue_nd_range_kernel(self.queue, self.kernel_stage_s_dates,
                                                   (global_size,), (self.local_work_size,))
                        count_and_collect(batch_count)
                        processed += batch_count
                        report_progress(batch_count, "dates")

                # User/Stage-0/Top-N seed chains are the only Stage-S rows
                # prepared on the host. Convert bounded batches to atom indices;
                # all deterministic A-Q generation and BASE/Bloom evaluation
                # stays on the GPU.
                if not _kb.poll():
                    pbar.set_description(green(f"  STAGE S [EXTERNAL] [{_label}] " if _label else "  STAGE S [EXTERNAL] "))
                    for fixed_batch in iter_stage_s_fixed_sequences(
                        max_depth, manifest['atom_index'], fixed_plan,
                        batch_size=chain_batch_size,
                        shard_index=shard_index, shard_count=shard_count,
                    ):
                        if _kb.poll():
                            break
                        batch_count = int(fixed_batch.shape[0])
                        if not batch_count:
                            continue
                        cl.enqueue_copy(self.queue, seq_buf, np.ascontiguousarray(fixed_batch), is_blocking=False)
                        fixed_depths = np.count_nonzero(fixed_batch >= 0, axis=1).astype(np.int32)
                        cl.enqueue_copy(self.queue, depth_buf, fixed_depths, is_blocking=False)
                        count_and_collect(batch_count)
                        processed += batch_count
                        report_progress(batch_count, "external")

            if processed != progress_total and not _kb.poll():
                log_warn(
                    f"[SEED] Stage-S progress total mismatch: processed {processed:,}/"
                    f"{progress_total:,} candidates; check family manifest accounting"
                )

            log_info(
                f"[SEED] GPU-native Stage S complete: {processed:,} compact candidates, "
                f"{len(result):,} unique Bloom-positive chains, "
                f"{total_hits:,} batch-positive counts "
                f"(Cartesian={descriptor_total:,}, date={date_total:,})"
            )
            return result
        except Exception as exc:
            log_warn(f"[SEED] GPU-native Stage-S path failed: {exc}")
            self._reset_gpu(exc)
            return None
        finally:
            for buf in device_buffers:
                try:
                    buf.release()
                except Exception:
                    pass

    def run_seed_extraction_pass(self, base_words, sbd, bloom_filter, phase1_rules, _silent=False,
                                  _position=None, _label=None, extra_seed_chains=None,
                                  max_depth=None, _stage_s_shard=(0, 1),
                                  _progress_callback=None):
        if sbd is None:
            return self._run_stage_s_gpu_native(
                base_words, bloom_filter, max_depth=max_depth,
                extra_seed_chains=extra_seed_chains, _silent=_silent,
                _position=_position, _label=_label, _stage_s_shard=_stage_s_shard,
                _progress_callback=_progress_callback,
            )
        if self.bloom_buf is None: self.upload_bloom_filter(bloom_filter)
        if not self.program:
            if not self.compile_kernel(): return Counter()
        d_levels = sorted(depth for depth in sbd if depth >= 2 and sbd[depth])
        total = sum(len(sbd[depth]) for depth in d_levels)
        if not total:
            log_info("[SEED]    No multi-depth seeds")
            return Counter()
        # Stage-S A-string candidates are evaluated by their own bounded family
        # pass and promoted later only when Bloom-positive. Numeric multi-depth
        # chains primarily use Stage-1 atoms, but user seed-file chains can add
        # valid operators that do not exist in phase1_rules. Include those
        # source chains now, once, so the compact pool is complete before GPU
        # dispatch and the expensive full-chain fallback is not triggered.
        extra_seed_chains = tuple(extra_seed_chains or ())
        phase1_atomic_pool = collect_atomic_rule_tokens(
            itertools.chain(phase1_rules or (), extra_seed_chains)
        )
        self.prepare_atomic_rule_pool(phase1_atomic_pool)
        custom_note = (
            f" (including {len(extra_seed_chains):,} custom seed-file chain(s))"
            if extra_seed_chains else ""
        )
        log_info(
            f"[SEED]    Prepared {len(self.gpu_rules):,} source atom(s) "
            f"for {total:,} seed chains{custom_note}"
        )
        depth_range_str = (f"d{d_levels[0]}–d{d_levels[-1]}" if len(d_levels) > 1
                           else (f"d{d_levels[0]}" if d_levels else "none"))
        log_info(f"[SEED]    Numeric seed pass: {total:,} chains across {len(d_levels)} depth level(s) ({depth_range_str})")
        _profile = GpuPhaseProfile() if os.environ.get("RULEST_CELF_PROFILE") == "1" else None
        self._last_gpu_phase_profile = _profile
        counter = Counter()
        base_cache_ready = False
        set_base_words = getattr(self, "set_base_words", None)
        if callable(set_base_words):
            try:
                set_base_words(base_words)
                base_cache_ready = True
            except OverflowError as exc:
                log_warn(f"[SEED] Full BASE flatten unavailable ({exc}); using bounded word uploads")
        params = getattr(self, "params", {})
        chain_batch_size = max(256, int(params.get("CHAINS_PER_BATCH", 2_000)))
        processed = 0
        ncols = shutil.get_terminal_size((80, 24)).columns
        # Keep Stage-S family sets intact for exact de-duplication, but never
        # flatten all depths into a second million-entry Python list. A single
        # aggregate bar replaces the old one-bar-per-one-batch output.
        with tqdm(total=total, desc=green("  SEED PASS "), unit="chain", ncols=ncols,
                  bar_format=STANDARD_PROGRESS_BAR_FORMAT, disable=_silent,
                  position=_position, leave=True) as pbar:
            for depth in d_levels:
                iterator = iter(sbd[depth])
                while True:
                    batch = list(itertools.islice(iterator, chain_batch_size))
                    if not batch:
                        break
                    part = self._run_chains_count_only(
                        base_words, batch, "  SEED PASS ", True,
                        _position=_position, _label=_label, _profile=_profile,
                        _reuse_base_cache=base_cache_ready,
                    )
                    counter.update(part)
                    processed += len(batch)
                    pbar.update(len(batch))
                    pbar.set_postfix(rules=len(counter), hits=sum(counter.values()), refresh=False)
                    if processed % (chain_batch_size * 10) == 0:
                        log_info(f"[SEED]    GPU seed batches: {processed:,}/{total:,} chains dispatched")
                    if _kb.poll():
                        break
                if _kb.poll():
                    break
        log_info(f"[SEED]    {bold(green(str(len(counter))))} unique seed chains passed bloom filter")
        return counter

    def generate_informed_chains(self, rules, single_found, max_depth, seed_chains=None, prebuilt_sbd=None):
        max_depth = min(max_depth, MAX_HASHCAT_CHAIN)
        # Cached atom universe is derived from the validated source rules below.
        # It is reused by Stage 2 and every GPU worker, avoiding a second scan
        # over the much larger generated chain pool.
        self._last_generated_atomic_rules = None
        valid = []
        seed_chains = seed_chains or ()
        line_mode = not getattr(sys.stdout, "isatty", lambda: False)()
        generation_stats = []
        phase_started = time.perf_counter()

        with ActivityHeartbeat("[STAGE 2] Validating atomic rule pool", interval=1.0, line_mode=line_mode) as activity:
            for position, rule in enumerate(rules):
                if position % 4096 == 0:
                    if _kb.poll():
                        return []
                    activity.set_desc(
                        f"[STAGE 2] Validating atomic rule pool | checked={position:,}/{len(rules):,}"
                    )
                # Preserve A-string atoms in their original serialized order.
                if HashcatRuleValidator.validate_rule_for_gpu(rule):
                    valid.append(rule)

            if not valid or _kb.poll():
                return []
            # Every generated chain is composed exclusively from entries in
            # `valid`; seed-chain imports are also checked against valid_set.
            # Flatten only this source pool (hundreds of thousands at most),
            # not the 1M+ generated candidate chains.
            self._last_generated_atomic_rules = collect_atomic_rule_tokens(valid)
            found_s = single_found if single_found is not None else {}
            hot = []
            for position, rule in enumerate(valid):
                if position % 4096 == 0 and _kb.poll():
                    return []
                if rule in found_s:
                    hot.append(rule)

            a_atoms = sum(1 for rule in valid if contains_a_string_operator(rule))
            a_seed_chains = sum(1 for chain in seed_chains if contains_a_string_operator(chain))
            log_info(
                f"[S2]    Atomic pool: {len(valid):,} valid atoms "
                f"({len(valid) - a_atoms:,} ordinary, {a_atoms:,} Bloom-positive A-string); "
                f"explicit chain seeds={len(seed_chains):,} (A-containing={a_seed_chains:,})"
            )

            chains = set(valid)
            # `chains` already contains every valid atom; a second valid_set
            # would duplicate the complete atomic pool in Python memory.
            valid_set = chains
            seed_started = time.perf_counter()
            seed_added = 0
            seed_atoms_added = 0
            for position, sc in enumerate(seed_chains):
                if position % 4096 == 0:
                    if _kb.poll():
                        return list(chains)
                    activity.set_desc(
                        f"[STAGE 2] Importing seed chains | checked={position:,}/{len(seed_chains):,} "
                        f"accepted={seed_added:,}"
                    )
                parts = split_rule_chain(sc)
                if (len(parts) >= 2
                        and all(part in valid_set for part in parts)
                        and HashcatRuleValidator.validate_rule_for_gpu(sc)):
                    before = len(chains)
                    chains.add(sc)
                    if len(chains) != before:
                        seed_added += 1
                    for part in parts:
                        if part in valid_set and part not in found_s:
                            # Keep hot compact; A-string atoms supplied in a
                            # seed chain remain eligible as building blocks.
                            if part not in hot and seed_atoms_added < 4096:
                                hot.append(part)
                                seed_atoms_added += 1

            log_info(
                f"[S2]    Seed-chain import: added={seed_added:,}, "
                f"hot atoms added={seed_atoms_added:,}, "
                f"elapsed={time.perf_counter() - seed_started:.2f}s"
            )

            bucket_started = time.perf_counter()
            try:
                a_chain_limit = int(os.environ.get('RULEST_STAGE2_A_CHAIN_ATOM_LIMIT', '8192'))
            except (TypeError, ValueError):
                a_chain_limit = 8192
            if a_chain_limit < 0:
                a_chain_limit = 0
            a_chain_atoms = self._select_stage2_a_chain_atoms(
                valid, single_found, seed_chains, max_atoms=a_chain_limit,
            )
            log_info(
                f"[S2]    A-string chain sampler: {len(a_chain_atoms):,} atom(s) "
                f"(limit={a_chain_limit:,}); "
                f"fraction={os.environ.get('RULEST_STAGE2_A_CHAIN_FRACTION', '0.15')}; "
                f"A-strings/chain={os.environ.get('RULEST_STAGE2_A_CHAIN_MAX_A_STRINGS', '1')}"
            )
            prepared = self._build_chain_generation_data(
                valid, hot, activity=activity, a_chain_atoms=a_chain_atoms,
            )
            if prepared is None or _kb.poll():
                return list(chains)
            log_info(
                f"[S2]    Atom-cost buckets prepared once: {prepared['valid_count']:,} atoms, "
                f"{len(prepared['valid_costs']):,} cost classes, "
                f"elapsed={time.perf_counter() - bucket_started:.2f}s"
            )

            for depth in range(2, max_depth + 1):
                if _kb.poll():
                    break
                budget = self.params.get(f'CHAIN_GEN_LIMIT_{depth}', 0)
                if budget <= 0:
                    continue
                budget = min(budget, len(valid) ** depth)
                generation_started = time.perf_counter()
                activity.set_desc(
                    f"[STAGE 2] Generating depth-{depth} candidates | target={budget:,} "
                    f"current_pool={len(chains):,}"
                )
                new = self._gen_random_chains(
                    depth, budget, valid, hot, chains, set(),
                    prepared=prepared, activity=activity, stats=generation_stats,
                )
                chains.update(new)
                elapsed = time.perf_counter() - generation_started
                stat = generation_stats[-1] if generation_stats else {}
                log_info(
                    f"[S2]    d{depth} generation: {len(new):,}/{budget:,} unique chains, "
                    f"attempts={stat.get('attempts', 0):,}, elapsed={elapsed:.2f}s"
                )

        self._last_chain_generation_stats = generation_stats
        log_info(
            f"[S2]    Candidate preparation complete: {len(chains):,} unique chains "
            f"from {len(valid):,} atomic rules in {time.perf_counter() - phase_started:.2f}s"
        )
        return list(chains)

    def _process_stage2_gpu_native(self, base_words, rules, max_depth, single_counter,
                                   seed_chains=None, *, chain_gen_limits=None,
                                   stream_id=0, include_explicit=True, _silent=False,
                                   _position=None, _label=None):
        """Prepare Stage 2 on CPU, then generate/deduplicate/check candidates on GPU.

        Host-side work is restricted to validating the atomic source pool,
        preparing cost-index tables and serializing Bloom-positive output chains.
        Candidate generation, chain deduplication and BASE Bloom counting remain
        in the GPU pipeline.
        """
        if not (getattr(self, "context", None) and getattr(self, "queue", None)
                and getattr(self, "kernel_chain_count", None)
                and getattr(self, "kernel_stage2_generate", None)
                and getattr(self, "kernel_stage2_compact", None)):
            return None
        max_depth = min(int(max_depth), MAX_HASHCAT_CHAIN)
        if max_depth < 2:
            return Counter()
        if self.bloom_buf is None:
            return None

        phase_started = time.perf_counter()
        # The caller supplies replayable source sequences. Validate atomic
        # rules and imported chains in one bounded pass; workers receive only
        # source-index ranges and return compact indices/cost/A metadata.
        seed_chains = seed_chains if seed_chains is not None else ()
        single_counter = single_counter if single_counter is not None else Counter()
        line_mode = not getattr(sys.stdout, "isatty", lambda: False)()
        exclude_truncation = bool(state.EXCLUDE_AGGRESSIVE_TRUNCATION)
        with ActivityHeartbeat("[STAGE 2] Preparing GPU-native chain pipeline", interval=1.0,
                               line_mode=line_mode) as activity:
            validation_started = time.perf_counter()
            accepted_indices, accepted_costs, accepted_a_flags = validate_stage2_candidates(
                rules or (), seed_chains,
                exclude_aggressive_truncation=exclude_truncation,
            )
            atom_source_count = len(rules or ())
            valid = []
            valid_costs = bytearray()
            valid_a_flags = bytearray()
            explicit_index = _OffsetRuleBuffer.for_expected_count(
                atom_source_count + len(seed_chains)
            )
            # The worker result is ordered by source index. Compact duplicate
            # atom rules here, retaining their precomputed metadata alongside
            # the first source occurrence.
            seed_valid = bytearray(len(seed_chains))
            seed_a_flags = bytearray(len(seed_chains))
            for accepted_pos, source_index in enumerate(accepted_indices):
                source_index = int(source_index)
                if source_index < atom_source_count:
                    rule = rules[source_index]
                    if explicit_index.add(rule):
                        valid.append(rule)
                        valid_costs.append(accepted_costs[accepted_pos])
                        valid_a_flags.append(accepted_a_flags[accepted_pos])
                else:
                    seed_pos = source_index - atom_source_count
                    if 0 <= seed_pos < len(seed_chains):
                        seed_valid[seed_pos] = 1
                        seed_a_flags[seed_pos] = accepted_a_flags[accepted_pos]
            log_info(
                f"[STAGE 2] Source validation: {atom_source_count + len(seed_chains):,} entries, "
                f"{len(valid):,} unique atoms, "
                f"{sum(seed_valid):,} syntactically valid seed chains, "
                f"workers={'parallel' if atom_source_count + len(seed_chains) >= 24000 else 'serial'}, "
                f"elapsed={time.perf_counter() - validation_started:.2f}s"
            )
            if not valid:
                explicit_index.clear()
                return Counter()

            valid_atom_count = len(valid)
            # A compact membership index identifies which validated atoms are
            # A-string operations without reparsing the source strings.
            a_atom_membership = _OffsetRuleBuffer.for_expected_count(sum(valid_a_flags))
            for rule, is_a in zip(valid, valid_a_flags):
                if is_a:
                    a_atom_membership.add(rule)

            hot = [rule for rule in valid if rule in single_counter]
            self._last_generated_atomic_rules = collect_atomic_rule_tokens(valid)

            # Import only candidates already accepted by the parallel syntax
            # validator. Chain atoms are tokenized once for membership, hot
            # atom extraction and seeded-A discovery.
            seed_atoms_added = 0
            seed_added = 0
            a_seed_count = 0
            explicit_seed_chains = []
            seeded_a_atoms = set()
            for position, chain in enumerate(seed_chains):
                if not seed_valid[position]:
                    continue
                parts = split_rule_chain(chain)
                if len(parts) < 2 or not all(part in explicit_index for part in parts):
                    continue
                if not explicit_index.add(chain):
                    continue
                seed_added += 1
                if seed_a_flags[position]:
                    a_seed_count += 1
                    for part in parts:
                        if part in a_atom_membership:
                            seeded_a_atoms.add(part)
                if include_explicit:
                    explicit_seed_chains.append(chain)
                for part in parts:
                    if part not in single_counter and part not in hot and seed_atoms_added < 4096:
                        hot.append(part)
                        seed_atoms_added += 1
            a_atom_membership.clear()

            a_atoms_count = sum(valid_a_flags)
            log_info(
                f"[S2]    Atomic pool: {len(valid):,} valid atoms "
                f"({len(valid) - a_atoms_count:,} ordinary, {a_atoms_count:,} A-string); "
                f"explicit chain seeds={seed_added:,} (A-containing={a_seed_count:,})"
            )
            log_info(
                f"[S2]    GPU-native pipeline: hot atoms={len(hot):,}, "
                f"seed atoms added={seed_atoms_added:,}"
            )

            try:
                a_chain_limit = max(0, int(os.environ.get('RULEST_STAGE2_A_CHAIN_ATOM_LIMIT', '8192')))
            except (TypeError, ValueError):
                a_chain_limit = 8192
            a_chain_atoms = self._select_stage2_a_chain_atoms(
                valid, single_counter, (), max_atoms=a_chain_limit,
                valid_membership=explicit_index,
                a_string_flags=valid_a_flags,
                seeded_a_atoms=seeded_a_atoms,
            )
            prepared = self._build_chain_generation_data(
                valid, hot, activity=activity, a_chain_atoms=a_chain_atoms,
                atom_costs=valid_costs, a_string_flags=valid_a_flags,
            )
            if not prepared or _kb.poll():
                explicit_index.clear()
                return Counter()
            explicit_seed_count = len(explicit_seed_chains)
            if explicit_seed_chains:
                valid.extend(explicit_seed_chains)
                explicit_seed_chains.clear()

        # All GPU indices refer to exactly this validated, compact atom pool.
        self.prepare_atomic_rule_pool(self._last_generated_atomic_rules)
        result = Counter()
        if include_explicit and valid:
            # `valid` already contains every unique atomic rule and each accepted
            # explicit seed chain. Sorting it in place avoids set -> decoded str
            # list duplication; retain the atom count separately for budgets.
            valid.sort()
            log_info(
                f"[S2]    GPU evaluation of {len(valid):,} explicit/atomic chains "
                f"({explicit_seed_count:,} imported seed chains)"
            )
            result.update(self._run_chains_count_only(
                base_words, valid, "  STAGE 2 EXPLICIT ", _silent,
                _position=_position, _label=_label,
            ))
        else:
            try:
                self.set_base_words(base_words)
            except OverflowError as exc:
                log_warn(f"[S2] Full BASE flatten unavailable ({exc}); using bounded GPU uploads")

        for depth in range(2, max_depth + 1):
            if _kb.poll():
                break
            if chain_gen_limits is not None:
                budget = int(chain_gen_limits.get(depth, 0))
            else:
                budget = int(self.params.get(f'CHAIN_GEN_LIMIT_{depth}', 0))
            if budget <= 0:
                continue
            budget = min(budget, valid_atom_count ** depth)
            generation_started = time.perf_counter()
            generated = self._generate_stage2_gpu_chains(
                base_words, depth, budget, prepared,
                exclude_chains=explicit_index, stream_id=stream_id, _silent=_silent,
            )
            if generated is None:
                log_warn(
                    f"[S2] GPU-native generator failed at depth {depth}; "
                    "falling back to the compatibility chain-generation path"
                )
                return None
            result.update(generated)
            log_info(
                f"[S2]    d{depth} GPU generation/count: {len(generated):,} Bloom-positive "
                f"chains in {time.perf_counter() - generation_started:.2f}s"
            )

        explicit_index.clear()
        a_chain_hits = sum(1 for rule in result if contains_a_string_operator(rule))
        log_info(
            f"[S2]    GPU-native Stage 2 complete: {len(result):,} unique Bloom-positive chains; "
            f"{a_chain_hits:,} contain A-string operations; "
            f"elapsed={time.perf_counter() - phase_started:.2f}s"
        )
        return result

    def process_all_words_chain_rules(self, base_words, rules, max_depth, bloom_filter,
                                      single_counter, seed_chains=None, prebuilt_sbd=None, _silent=False,
                                      _position=None, _label=None, _chain_gen_limits=None,
                                      _generation_stream_id=0, _include_explicit=True):
        if self.bloom_buf is None:
            self.upload_bloom_filter(bloom_filter)
        if not self.program:
            if not self.compile_kernel():
                return Counter()
        if not self.rule_index:
            self.rule_index = {r: i for i, r in enumerate(self.gpu_rules)}

        # Newer OpenCL programs use GPU-native generation + dedup + count. The
        # legacy CPU generator remains a compatibility fallback for old/cached
        # program variants and devices without the extra kernels.
        native = self._process_stage2_gpu_native(
            base_words, rules, max_depth, single_counter, seed_chains,
            chain_gen_limits=_chain_gen_limits,
            stream_id=_generation_stream_id,
            include_explicit=_include_explicit,
            _silent=_silent, _position=_position, _label=_label,
        )
        if native is not None:
            return native

        chains = self.generate_informed_chains(rules, single_counter, max_depth, seed_chains, None)
        if not chains:
            return Counter()
        line_mode = not getattr(sys.stdout, "isatty", lambda: False)()
        atomic_pool = getattr(self, "_last_generated_atomic_rules", None)
        with ActivityHeartbeat(
            f"[STAGE 2] Preparing GPU rule/index buffers | atoms={len(atomic_pool or []):,}",
            interval=1.0, line_mode=line_mode,
        ):
            if atomic_pool is None:
                self.prepare_rule_pool(chains)
            else:
                self.prepare_atomic_rule_pool(atomic_pool)
        log_warn("[S2] GPU-native generator unavailable; using legacy CPU chain-generation fallback")
        return self._run_chains_count_only(
            base_words, chains, "  STAGE 2 ", _silent,
            _position=_position, _label=_label,
        )

    def _run_chains_count_only(self, base_words, chains, desc="  CHAINS  ", _silent=False,
                               _position=None, _label=None, _profile=None,
                               _pool_fallback_attempted=False, _reuse_base_cache=False):
        """Evaluate chains using per-chain GPU counters instead of hit records.

        The legacy chain kernel emits one text record plus a word index for
        every BASE×chain hit. This path uses ``count_rule_chains_gpu`` to keep
        only one integer per candidate chain on the device. BASE is uploaded
        once and reused when it fits the conservative resident-memory budget;
        otherwise bounded word slices are uploaded and their counts summed.
        The returned Counter retains the existing canonical chain keys.
        """
        if not chains:
            return Counter()
        if not self.context or not self.queue or not self.kernel_chain_count:
            # Keep compatibility with engines built against a kernel variant
            # without the count-only entry point.
            return self._run_chains_against_words(
                base_words, chains, desc, _silent,
                _position=_position, _label=_label, _profile=_profile,
            )

        if not _reuse_base_cache or self._base_words_precomputed is None:
            try:
                self.set_base_words(base_words)
            except OverflowError as exc:
                self._base_words_precomputed = None
                self._base_words_owner = None
                log_warn(f"[GPU] Full BASE flatten unavailable ({exc}); using bounded word uploads")
        n_words_total = (len(self._base_words_precomputed[1])
                         if self._base_words_precomputed is not None else len(base_words))
        if n_words_total <= 0:
            return Counter()

        # Kernel output is keyed by the original chain string, while the
        # record-emitting path returns canonical single-space-separated atoms.
        # Deduplicate canonical equivalents before dispatch and preserve the
        # old Counter semantics by multiplying their counts by multiplicity.
        canonical_to_chain = {}
        multiplicity = Counter()
        for chain in chains:
            canonical = " ".join(split_rule_chain(chain))
            if not canonical:
                continue
            multiplicity[canonical] += 1
            canonical_to_chain.setdefault(canonical, chain)
        if not canonical_to_chain:
            return Counter()
        unique_chains = list(canonical_to_chain.values())

        cbs = max(1, int(self.params.get("CHAINS_PER_BATCH", 2000)))
        wsb = max(1, int(self.params.get("WORD_SUB_BATCH", 20000)))
        n_batches = (len(unique_chains) + cbs - 1) // cbs
        ncols = shutil.get_terminal_size((80, 24)).columns
        t0 = time.perf_counter()
        counter = Counter()
        hits_total = 0
        resident_base = self._ensure_base_word_device_buffers()
        bar_desc = f"{desc}[{_label}] " if _label else desc
        with tqdm(total=n_batches, desc=green(bar_desc), unit="batch", ncols=ncols,
                  bar_format=STANDARD_PROGRESS_BAR_FORMAT,
                  disable=_silent, position=_position, leave=True) as pbar:
            for ci in range(0, len(unique_chains), cbs):
                if _kb.poll():
                    break
                cb = unique_chains[ci:ci + cbs]
                try:
                    seqs, depths = self._compute_chain_seqs(cb)
                except ValueError as exc:
                    if ("missing from the atomic rule pool" not in str(exc)
                            or _pool_fallback_attempted):
                        raise
                    log_warn(
                        "[GPU] Compact atom pool missed a custom seed token; "
                        "rebuilding the exact pool from the complete chain set and retrying"
                    )
                    self.prepare_rule_pool(chains)
                    return self._run_chains_count_only(
                        base_words, chains, desc, _silent,
                        _position=_position, _label=_label, _profile=_profile,
                        _pool_fallback_attempted=True, _reuse_base_cache=True,
                    )
                precomputed = (seqs, depths)
                if resident_base:
                    batch_counts = self._run_chain_count_sweep(
                        cb, precomputed, _profile=_profile,
                    )
                else:
                    batch_counts = Counter()
                    interrupted = False
                    for wi in range(0, n_words_total, wsb):
                        if _kb.poll():
                            interrupted = True
                            break
                        end = min(wi + wsb, n_words_total)
                        bd = (self.get_word_batch_data(wi, end)
                              if self._base_words_precomputed is not None
                              else self.prepare_words_data(base_words[wi:end]))
                        part = self._run_chain_count_kernel(
                            bd, cb, precomputed, _profile=_profile,
                        )
                        if part is None:
                            # A recoverable driver reset can invalidate rule
                            # buffers. Restart through the conservative path
                            # only after rebuilding the atom pool.
                            if self.context and self.queue and self.compile_kernel():
                                self.prepare_rule_pool(chains)
                                return self._run_chains_against_words(
                                    base_words, chains, desc, _silent,
                                    _position=_position, _label=_label, _profile=_profile,
                                )
                            return counter
                        batch_counts.update(part)
                    if interrupted:
                        break
                if batch_counts is None:
                    if self.context and self.queue and self.compile_kernel():
                        self.prepare_rule_pool(chains)
                        return self._run_chains_against_words(
                            base_words, chains, desc, _silent,
                            _position=_position, _label=_label, _profile=_profile,
                        )
                    return counter
                for chain, count in batch_counts.items():
                    canonical = " ".join(split_rule_chain(chain))
                    value = int(count) * int(multiplicity.get(canonical, 1))
                    if value:
                        counter[canonical] += value
                        hits_total += value
                elapsed = max(1e-9, time.perf_counter() - t0)
                combos_done = min((ci + len(cb)) * n_words_total,
                                  len(unique_chains) * n_words_total)
                pbar.set_postfix({
                    "rules": cyan(f"{len(counter):,}"),
                    "hits": cyan(f"{hits_total:,}"),
                    "spd": green(_fmt_speed(combos_done / elapsed)),
                    "base": "VRAM" if resident_base else "stream",
                }, refresh=False)
                pbar.update(1)
        return counter

    def _run_chains_against_words(self, base_words, chains, desc="  CHAINS  ", _silent=False,
                                   _shared_combos=None, _shared_lock=None, _position=None,
                                   _label=None, _profile=None):
        """Shared inner loop: iterate chain batches x word sub-batches, collect matches.
        Uses the same pre-flattened word-batch fast path the original seed-extraction
        pass used (set_base_words/get_word_batch_data), avoiding repeated
        latin-1 re-encoding of base_words on every chain batch."""
        counter = Counter()
        cbs = self.params['CHAINS_PER_BATCH']
        wsb = self.params['WORD_SUB_BATCH']
        n_batches = (len(chains) + cbs - 1) // cbs
        ncols = shutil.get_terminal_size((80, 24)).columns
        t0 = time.time()
        total_combos = 0
        hits_total = 0
        self.set_base_words(base_words)
        bar_desc = f"{desc}[{_label}] " if _label else desc
        with tqdm(total=n_batches, desc=green(bar_desc), unit="batch", ncols=ncols,
                  bar_format=STANDARD_PROGRESS_BAR_FORMAT,
                  disable=_silent, position=_position, leave=True) as pbar:
            for ci in range(0, len(chains), cbs):
                if _kb.poll(): break
                cb = chains[ci:ci + cbs]
                seqs, depths = self._compute_chain_seqs(cb)
                interrupted = False
                for wi in range(0, len(base_words), wsb):
                    if _kb.poll():
                        interrupted = True
                        break
                    end = min(wi + wsb, len(base_words))
                    bd = self.get_word_batch_data(wi, end)
                    if bd['num_words'] == 0: continue
                    found = self._run_chain_kernel(bd, cb, (seqs, depths), _profile=_profile)
                    if found is None:
                        self._consecutive_errors += 1
                        if self._consecutive_errors >= self._MAX_CONSECUTIVE_ERRORS:
                            log_error(f"Too many consecutive GPU errors, aborting {desc.strip()}")
                            break
                    elif found:
                        self._consecutive_errors = 0
                        counter.update(found)
                        hits_total += len(found)
                if interrupted or self._consecutive_errors >= self._MAX_CONSECUTIVE_ERRORS:
                    break
                delta = len(cb) * len(base_words)
                total_combos += delta
                if _shared_combos is not None and _shared_lock is not None:
                    with _shared_lock:
                        _shared_combos[0] += delta
                    combos_for_speed = _shared_combos[0]
                else:
                    combos_for_speed = total_combos
                elapsed = time.time() - t0
                spd = _fmt_speed(combos_for_speed / elapsed if elapsed > 0 else 0)
                pbar.set_postfix({
                    "rules": cyan(f"{len(counter):,}"),
                    "hits": cyan(f"{hits_total:,}"),
                    "spd": green(spd),
                }, refresh=False)
                pbar.update(1)
        return counter

    def _run_chain_count_sweep(self, chains, _precomputed=None, _profile=None):
        """Count a chain batch across full BASE using one resident upload.

        One counter buffer is shared by all word slices. Kernels are enqueued
        on the in-order queue and synchronized once at the end, avoiding
        repeated BASE transfers, queue.finish calls and per-slice count reads.
        This is shared by Stage S, Stage 2 and later chain verification.
        """
        if not chains or not self._ensure_base_word_device_buffers():
            return None
        if not self.context or not self.queue or not self.kernel_chain_count:
            return None
        if _precomputed is not None:
            seqs_np = np.asarray(_precomputed[0], dtype=np.int32)
            depths_np = np.asarray(_precomputed[1], dtype=np.int32)
        else:
            seqs, depths = self._compute_chain_seqs(chains)
            seqs_np = np.asarray(seqs, dtype=np.int32)
            depths_np = np.asarray(depths, dtype=np.int32)
        wf_buf, wo_buf, wl_buf = self._base_word_device_buffers
        n_words_total = len(self._base_words_precomputed[1])
        if n_words_total <= 0:
            return {chain: 0 for chain in chains}

        mf = cl.mem_flags
        bufs = []
        alloc_t0 = time.perf_counter() if _profile is not None else None
        try:
            def B(arr, flags=mf.READ_ONLY):
                buf = cl.Buffer(self.context, flags | mf.COPY_HOST_PTR, hostbuf=arr)
                bufs.append(buf)
                return buf

            rb, rbo, rbl = self._get_rules_buffers(mf)
            csb = B(seqs_np)
            cdb = B(depths_np)
            count_buf = B(np.zeros(len(chains), dtype=np.int32), mf.READ_WRITE)
            host_alloc_s = time.perf_counter() - alloc_t0 if _profile is not None else 0.0
            kernel_events = []
            h2d_events = []
            d2h_events = []
            enqueue_t0 = time.perf_counter() if _profile is not None else None
            word_batch = max(1, int(self.params.get('WORD_SUB_BATCH', 20000)))
            for word_start in range(0, n_words_total, word_batch):
                _kb.check_pause()
                n_words = min(word_batch, n_words_total - word_start)
                chain_count = len(chains)
                global_x = ((n_words + self.local_work_size - 1) // self.local_work_size) * self.local_work_size
                global_y = chain_count
                self.kernel_chain_count.set_args(
                    wf_buf, wo_buf, wl_buf, rb, rbo, rbl, csb, cdb, self.bloom_buf,
                    np.int32(word_start), np.int32(n_words), np.int32(len(chains)),
                    np.int32(self.params['MAX_CHAIN_DEPTH']), count_buf,
                )
                event = cl.enqueue_nd_range_kernel(
                    self.queue, self.kernel_chain_count,
                    (global_x, global_y), (self.local_work_size, 1),
                )
                if _profile is not None:
                    kernel_events.append(event)
            if _profile is not None:
                host_enqueue_s = time.perf_counter() - enqueue_t0
                wait_t0 = time.perf_counter()
            if not self._safe_queue_finish():
                self._reset_gpu(RuntimeError("queue.finish() timed out or failed during count-only chain sweep"))
                return None
            if _profile is not None:
                wait_wall_s = time.perf_counter() - wait_t0
            counts = np.zeros(len(chains), dtype=np.int32)
            copy_event = cl.enqueue_copy(self.queue, counts, count_buf)
            copy_event.wait()
            if _profile is not None:
                d2h_events.append(copy_event)
                _profile.add_call(
                    items=n_words_total * len(chains), host_alloc=host_alloc_s,
                    host_enqueue=host_enqueue_s, wait=wait_wall_s,
                    kernel_events=kernel_events, h2d_events=h2d_events,
                    d2h_events=d2h_events,
                )
            return {chain: int(counts[i]) for i, chain in enumerate(chains)}
        except Exception as exc:
            log_warn(f"Count-only chain sweep error: {exc}")
            self._reset_gpu(exc)
            return None
        finally:
            for buf in bufs:
                try:
                    buf.release()
                except Exception:
                    pass

    def _run_chain_count_kernel(self, words, chains, _precomputed=None, _profile=None):
        """Return exact Bloom-gated hit counts per chain without emitting hits.

        Unlike _run_chain_kernel(return_word_idx=True), this path writes one
        integer per chain on the GPU. It is used by Stage S / Stage 2 when only
        aggregate hit totals are needed, and by later chain verification when hit
        identities are not required.
        """
        if not self.context or not self.queue or not self.kernel_chain_count:
            return None
        if _precomputed is not None:
            seqs_np = np.asarray(_precomputed[0], dtype=np.int32)
            depths_np = np.asarray(_precomputed[1], dtype=np.int32)
        else:
            seqs, depths = self._compute_chain_seqs(chains)
            seqs_np = np.asarray(seqs, dtype=np.int32)
            depths_np = np.asarray(depths, dtype=np.int32)
        bd = words if isinstance(words, dict) else self.prepare_words_data(words)
        n_words = int(bd['num_words'])
        if n_words <= 0 or not chains:
            return {chain: 0 for chain in chains}

        mf = cl.mem_flags
        bufs = []
        alloc_t0 = time.perf_counter() if _profile is not None else None
        try:
            def B(arr, flags=mf.READ_ONLY):
                buf = cl.Buffer(self.context, flags | mf.COPY_HOST_PTR, hostbuf=arr)
                bufs.append(buf)
                return buf

            bb = B(bd['words_flat'])
            bbo = B(bd['word_offsets'])
            bbl = B(bd['word_lengths'])
            rb, rbo, rbl = self._get_rules_buffers(mf)
            csb = B(seqs_np)
            cdb = B(depths_np)
            zero_counts = np.zeros(len(chains), dtype=np.int32)
            count_buf = B(zero_counts, mf.READ_WRITE)

            host_alloc_s = time.perf_counter() - alloc_t0 if _profile is not None else 0.0
            h2d_events = []
            kernel_events = []
            d2h_events = []
            enqueue_t0 = time.perf_counter() if _profile is not None else None
            chain_count = len(chains)
            global_x = ((n_words + self.local_work_size - 1) // self.local_work_size) * self.local_work_size
            global_y = chain_count
            self.kernel_chain_count.set_args(
                bb, bbo, bbl, rb, rbo, rbl, csb, cdb, self.bloom_buf,
                np.int32(0), np.int32(n_words), np.int32(len(chains)),
                np.int32(self.params['MAX_CHAIN_DEPTH']), count_buf,
            )
            kernel_event = cl.enqueue_nd_range_kernel(
                self.queue, self.kernel_chain_count,
                (global_x, global_y), (self.local_work_size, 1),
            )
            if _profile is not None:
                kernel_events.append(kernel_event)
                host_enqueue_s = time.perf_counter() - enqueue_t0
                wait_t0 = time.perf_counter()
            if not self._safe_queue_finish():
                self._reset_gpu(RuntimeError("queue.finish() timed out or failed during count-only chain verification"))
                return None
            if _profile is not None:
                wait_wall_s = time.perf_counter() - wait_t0
            counts = np.zeros(len(chains), dtype=np.int32)
            copy_event = cl.enqueue_copy(self.queue, counts, count_buf)
            copy_event.wait()
            if _profile is not None:
                d2h_events.append(copy_event)
                _profile.add_call(
                    items=n_words * len(chains), host_alloc=host_alloc_s, host_enqueue=host_enqueue_s,
                    wait=wait_wall_s, kernel_events=kernel_events,
                    h2d_events=h2d_events, d2h_events=d2h_events,
                )
            return {chain: int(counts[i]) for i, chain in enumerate(chains)}
        except Exception as exc:
            log_warn(f"Count-only chain verification error: {exc}")
            self._reset_gpu(exc)
            return None
        finally:
            for buf in bufs:
                try:
                    buf.release()
                except Exception:
                    pass


    def _compute_chain_seqs(self, chains, *, strict=True):
        """Build GPU chain indices and reject missing atomic tokens by default.

        A missing index used to become ``-1`` and silently stopped the GPU
        interpreter before later chain operations. That could turn a valid
        A-string chain into a truncated result while Bloom had already counted
        its real transformation. Every execution path must prepare its exact
        atom pool before encoding the chain.
        """
        maxd = self.params['MAX_CHAIN_DEPTH']
        seqs, depths, truncated = build_chain_sequence_indices(
            chains, self.rule_index, maxd, strict=strict,
        )
        if truncated:
            log_warn(f"[GPU] {truncated} chain(s) truncated to max depth {maxd}")
        return seqs, depths

    def _run_chain_kernel(self, words, chains, _precomputed=None, return_word_idx=False, _profile=None):
        # `words` may be either a raw list of word strings, or an already-flattened
        # batch dict as returned by get_word_batch_data()/prepare_words_data() —
        # accept both so callers can pre-flatten once (SEED PASS) and avoid re-flattening
        # every sub-batch, without silently corrupting the word count (that was the bug:
        # passing a dict straight to prepare_words_data() iterated over its *keys* as
        # if they were words, and len(dict) was used as the word count).
        if not self.context or not self.queue or not self.kernel_chain:
            return []
        if _precomputed is not None:
            seqs_np = np.array(_precomputed[0], dtype=np.int32)
            depths_np = np.array(_precomputed[1], dtype=np.int32)
        else:
            seqs, depths = self._compute_chain_seqs(chains)
            seqs_np = np.array(seqs, dtype=np.int32)
            depths_np = np.array(depths, dtype=np.int32)
        if isinstance(words, dict):
            bd = words
        else:
            bd = self.prepare_words_data(words)
        n_words = bd['num_words']
        if n_words == 0 or not chains:
            return []
        mf = cl.mem_flags; bufs = []
        _alloc_t0 = time.perf_counter() if _profile is not None else None
        try:
            def B(arr, f=mf.READ_ONLY):
                b = cl.Buffer(self.context, f|mf.COPY_HOST_PTR, hostbuf=arr); bufs.append(b); return b
            bb = B(bd['words_flat']); bbo = B(bd['word_offsets']); bbl = B(bd['word_lengths'])
            rb, rbo, rbl = self._get_rules_buffers(mf)
            csb = B(seqs_np); cdb = B(depths_np)
            outs = self.safe_output_buffer_size(n_words, len(chains))
            fo = cl.Buffer(self.context, mf.WRITE_ONLY, outs*MAX_CHAIN_STRING_LEN); bufs.append(fo)
            fc = cl.Buffer(self.context, mf.READ_WRITE, 4); bufs.append(fc)
            # foundw: parallel per-hit word-index buffer. Always allocated/passed since it is
            # part of the compiled kernel's fixed signature; CELF exact coverage uses the
            # word identity when aggregating candidate hits.
            fw = cl.Buffer(self.context, mf.WRITE_ONLY, outs*4); bufs.append(fw)
            if _profile is not None:
                _host_alloc_s = time.perf_counter() - _alloc_t0
                _enqueue_t0 = time.perf_counter()
                _h2d_events = []; _kernel_events = []; _d2h_events = []
            ev = cl.enqueue_copy(self.queue, fc, np.array([0], dtype=np.int32))
            if _profile is not None: _h2d_events.append(ev)
            global_x = ((n_words + self.local_work_size - 1)//self.local_work_size)*self.local_work_size
            global_y = len(chains)
            self.kernel_chain.set_args(bb, bbo, bbl, rb, rbo, rbl, csb, cdb, self.bloom_buf,
                                       np.int32(n_words), np.int32(len(chains)),
                                       np.int32(self.params['MAX_CHAIN_DEPTH']), fo, fc, fw)
            kev = cl.enqueue_nd_range_kernel(
                self.queue, self.kernel_chain, (global_x, global_y), (self.local_work_size, 1)
            )
            if _profile is not None:
                _kernel_events.append(kev)
                _host_enqueue_s = time.perf_counter() - _enqueue_t0
                _wait_t0 = time.perf_counter()
            if not self._safe_queue_finish():
                self._reset_gpu(RuntimeError("queue.finish() timed out or failed"))
                return None
            if _profile is not None: _wait_wall_s = time.perf_counter() - _wait_t0
            cnt = np.zeros(1, dtype=np.int32); cev = cl.enqueue_copy(self.queue, cnt, fc)
            if _profile is not None: _d2h_events.append(cev)
            n = min(cnt[0], outs)

            def _finish_profile(extra_events=()):
                if _profile is not None:
                    _profile.add_call(items=n_words * len(chains), host_alloc=_host_alloc_s,
                                       host_enqueue=_host_enqueue_s, wait=_wait_wall_s,
                                       kernel_events=_kernel_events, h2d_events=_h2d_events,
                                       d2h_events=list(_d2h_events) + list(extra_events))

            if n<=0:
                _finish_profile()
                return []
            data = np.zeros(n*MAX_CHAIN_STRING_LEN, dtype=np.uint8)
            dev = cl.enqueue_copy(self.queue, data, fo)
            if return_word_idx:
                widx = np.zeros(n, dtype=np.int32)
                wev = cl.enqueue_copy(self.queue, widx, fw)
                _finish_profile((dev, wev))
                out = []
                for i in range(n):
                    r = bytes(data[i*MAX_CHAIN_STRING_LEN:(i+1)*MAX_CHAIN_STRING_LEN]).split(b'\0')[0].decode('utf-8', errors='surrogateescape')
                    if r: out.append((int(widx[i]), r))
                return out
            _finish_profile((dev,))
            out = []
            for i in range(n):
                r = bytes(data[i*MAX_CHAIN_STRING_LEN:(i+1)*MAX_CHAIN_STRING_LEN]).split(b'\0')[0].decode('utf-8', errors='surrogateescape')
                if r: out.append(r)
            return out
        except Exception as e:
            log_warn(f"Chain kernel error: {e}"); self._reset_gpu(e); return None
        finally:
            for b in bufs:
                try: b.release()
                except Exception: pass

    def celf_initialize_target_table(self, target_words):
        """Build CELF's TARGET index in VRAM, always closing its progress heartbeat."""
        with ActivityHeartbeat(green("[CELF GPU] Building target hash map in VRAM"), interval=0.5):
            self._celf_initialize_target_table_in_vram(target_words)

    def _celf_initialize_target_table_in_vram(self, target_words):
        """Upload packed TARGET source bytes and build all derived tables on GPU.

        Only the original packed TARGET payload plus compact offsets/lengths are
        uploaded from host memory. FNV-1a fingerprints, the open-addressing
        table, slot->target IDs, target->slot IDs and occupied/active bitmaps
        are created and retained in VRAM. No table-sized NumPy arrays or host
        copies of either mapping are materialized.
        """
        if not self.context or not self.compile_kernel():
            raise RuntimeError("CELF GPU kernels are unavailable")
        if (self.kernel_celf_build_target_table is None
                or self.kernel_celf_build_occupied_bitmap is None):
            raise RuntimeError("CELF GPU target-table build kernels are unavailable")

        # Keep the original sequence alive. SharedWordList exposes its packed
        # SharedMemory representation; do not decode it to list[str].
        targets = target_words
        if not hasattr(targets, "__len__") or not hasattr(targets, "__getitem__"):
            targets = list(targets)
        target_count = len(targets)
        if target_count == 0:
            raise ValueError("CELF target table needs at least one target")
        if target_count > int(np.iinfo(np.int32).max):
            raise ValueError("CELF target count exceeds the int32 target-ID capacity")

        table_size = table_size_for_count(target_count, load_factor=0.50)
        if table_size > int(np.iinfo(np.int32).max):
            raise ValueError("CELF table size exceeds the int32 slot-ID capacity")
        bitmap_words = (table_size + 31) // 32
        table_mask = table_size - 1

        _celf_pack_t0 = time.perf_counter()
        packed_view = getattr(targets, "numpy_flatten_celf", None)
        if callable(packed_view):
            # Zero-copy NumPy views over the original SharedMemory TARGET.
            target_bytes, target_offsets, target_lengths = packed_view()
            packed_source = "shared-memory offsets (zero-copy host view)"
        else:
            # Compatibility path for list/tuple inputs and external callers.
            payload = bytearray()
            target_lengths = np.zeros(target_count, dtype=np.int32)
            target_offsets = np.zeros(target_count, dtype=np.uint64)
            for target_id, target in enumerate(targets):
                raw = target.encode("latin-1", errors="strict")
                length = len(raw)
                target_lengths[target_id] = length
                if 0 < length <= MAX_OUTPUT_LEN:
                    target_offsets[target_id] = len(payload)
                    payload.extend(raw)
            target_bytes = np.frombuffer(payload, dtype=np.uint8) if payload else np.zeros(1, dtype=np.uint8)
            packed_source = "compatibility packed-list fallback"

        target_bytes = np.asarray(target_bytes, dtype=np.uint8)
        target_offsets = np.asarray(target_offsets)
        target_lengths = np.asarray(target_lengths, dtype=np.int32)
        if target_bytes.ndim != 1 or target_offsets.ndim != 1 or target_lengths.ndim != 1:
            raise ValueError("Packed CELF TARGET inputs must be one-dimensional")
        if target_offsets.dtype != np.dtype(np.uint64):
            raise TypeError("CELF target offsets must be uint64")
        if target_offsets.size != target_count or target_lengths.size != target_count:
            raise ValueError("CELF TARGET offsets/lengths must match target count")
        # OpenCL buffers cannot have zero bytes. For an all-empty payload the
        # lengths kernel filters every row, while this sentinel remains unread.
        if target_bytes.size == 0:
            target_bytes = np.zeros(1, dtype=np.uint8)

        _celf_pack_seconds = time.perf_counter() - _celf_pack_t0
        if os.environ.get("RULEST_CELF_PROFILE") == "1":
            log_info(
                f"[CELF] target bytes: {target_bytes.nbytes:,} bytes; source={packed_source}; "
                f"offsets={target_offsets.nbytes / (1024 * 1024):.1f} MiB; "
                f"lengths={target_lengths.nbytes / (1024 * 1024):.1f} MiB; "
                f"GPU-side table build; prepare={_celf_pack_seconds:.2f}s"
            )

        # Release an earlier CELF table before allocating the new device-side
        # structures. The packed TARGET owner above remains alive throughout.
        self.celf_release_target_table()
        mf = cl.mem_flags
        _table_gpu_build_t0 = time.perf_counter()

        build_stats_buf = None
        try:
            # Upload only source records/descriptors. Everything derived from them
            # is allocated uninitialized in VRAM and initialized by device kernels.
            self._celf_target_bytes_buf = cl.Buffer(
                self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=target_bytes
            )
            self._celf_target_offsets_buf = cl.Buffer(
                self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=target_offsets
            )
            self._celf_target_lengths_buf = cl.Buffer(
                self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=target_lengths
            )
            self._celf_target_hashes_buf = cl.Buffer(
                self.context, mf.READ_WRITE, table_size * np.dtype(np.uint64).itemsize
            )
            self._celf_slot_target_ids_buf = cl.Buffer(
                self.context, mf.READ_WRITE, table_size * np.dtype(np.int32).itemsize
            )
            self._celf_target_slots_buf = cl.Buffer(
                self.context, mf.READ_WRITE, target_count * np.dtype(np.int32).itemsize
            )
            bitmap_bytes = bitmap_words * np.dtype(np.uint32).itemsize
            self._celf_occupied_buf = cl.Buffer(self.context, mf.READ_WRITE, bitmap_bytes)
            self._celf_active_buf = cl.Buffer(self.context, mf.READ_WRITE, bitmap_bytes)
            self._celf_clear_slots_buf = cl.Buffer(
                self.context, mf.READ_ONLY, max(4, target_count * np.dtype(np.int32).itemsize)
            )
            build_stats_buf = cl.Buffer(self.context, mf.READ_WRITE, 3 * np.dtype(np.int32).itemsize)

            # -1 is the empty-slot/empty-target marker. CAS on slot_target_ids
            # assigns each occupied slot to exactly one target work-item.
            cl.enqueue_fill_buffer(
                self.queue, self._celf_slot_target_ids_buf, np.int32(-1),
                0, table_size * np.dtype(np.int32).itemsize,
            )
            cl.enqueue_fill_buffer(
                self.queue, self._celf_target_slots_buf, np.int32(-1),
                0, target_count * np.dtype(np.int32).itemsize,
            )
            cl.enqueue_fill_buffer(
                self.queue, build_stats_buf, np.int32(0),
                0, 3 * np.dtype(np.int32).itemsize,
            )

            build_lws = max(1, min(int(self.local_work_size), int(self.max_work_group_size)))
            build_global = ((target_count + build_lws - 1) // build_lws) * build_lws
            self.kernel_celf_build_target_table.set_args(
                self._celf_target_bytes_buf,
                self._celf_target_offsets_buf,
                self._celf_target_lengths_buf,
                self._celf_target_hashes_buf,
                self._celf_slot_target_ids_buf,
                self._celf_target_slots_buf,
                build_stats_buf,
                np.int32(target_count),
                np.uint32(table_mask),
                np.int32(MAX_OUTPUT_LEN),
            )
            cl.enqueue_nd_range_kernel(
                self.queue, self.kernel_celf_build_target_table,
                (build_global,), (build_lws,),
            )

            # The table build completes before occupancy is derived. One work-item
            # writes one bitmap word, so the bitmap pass requires no atomics.
            bitmap_lws = max(1, min(int(self.local_work_size), int(self.max_work_group_size)))
            bitmap_global = ((bitmap_words + bitmap_lws - 1) // bitmap_lws) * bitmap_lws
            self.kernel_celf_build_occupied_bitmap.set_args(
                self._celf_slot_target_ids_buf,
                self._celf_occupied_buf,
                np.int32(table_size),
                np.int32(bitmap_words),
            )
            cl.enqueue_nd_range_kernel(
                self.queue, self.kernel_celf_build_occupied_bitmap,
                (bitmap_global,), (bitmap_lws,),
            )
            # Immutable occupied bitmap seeds the mutable CELF active bitmap via
            # a device-to-device copy; no host bitmap or host reverse maps exist.
            cl.enqueue_copy(self.queue, self._celf_active_buf, self._celf_occupied_buf)

            build_stats = np.zeros(3, dtype=np.int32)
            cl.enqueue_copy(self.queue, build_stats, build_stats_buf).wait()
            eligible, inserted, failures = int(build_stats[2]), int(build_stats[0]), int(build_stats[1])
            if failures or inserted != eligible:
                raise RuntimeError(
                    f"GPU TARGET hash-table build incomplete: inserted={inserted:,}, "
                    f"eligible={eligible:,}, probe failures={failures:,}"
                )
            if inserted == 0:
                raise ValueError("No non-empty targets fit MAX_OUTPUT_LEN")
        except Exception:
            if build_stats_buf is not None:
                try:
                    build_stats_buf.release()
                except Exception:
                    pass
            self.celf_release_target_table()
            raise
        if build_stats_buf is not None:
            try:
                build_stats_buf.release()
            except Exception:
                pass

        self._celf_target_count = target_count
        self._celf_table_size = table_size
        self._celf_table_mask = table_mask
        self._celf_bitmap_words = bitmap_words
        self._celf_seen_words = (target_count + 31) // 32
        self._celf_pending_clear_buffers = []
        self._celf_pending_clear_host_arrays = []
        self._celf_targets = targets  # pins SharedWordList/SharedMemory lifetime
        self._celf_active_version = getattr(self, "_celf_active_version", 0) + 1

        # The device buffers own their copies now. Drop local views and any
        # compatibility payload before entering the long CELF scoring loop.
        del target_bytes, target_offsets, target_lengths
        if "payload" in locals():
            del payload
        try:
            _deferred_word_buffer_logs = self._celf_initialize_word_buffers()
        except Exception:
            self.celf_release_target_table()
            raise
        load = inserted / table_size
        _table_gpu_build_s = time.perf_counter() - _table_gpu_build_t0
        for log_fn, message in _deferred_word_buffer_logs:
            log_fn(message)
        log_info(
            f"[CELF GPU] Target hash table built directly in VRAM: {inserted:,} entries, "
            f"{table_size:,} slots, load={load:.1%}; FNV-1a 64 + SplitMix64; "
            "GPU-resident slot/target maps and occupied/active bitmaps"
        )
        if os.environ.get("RULEST_CELF_PROFILE") == "1":
            log_info(
                f"[CELF PROFILE] target-table host pack={_celf_pack_seconds:.3f}s; "
                f"GPU allocation/upload/build/bitmap={_table_gpu_build_s:.3f}s"
            )

    def _celf_initialize_word_buffers(self):
        """Keep base words on the GPU where possible; otherwise reuse upload buffers.

        Returns (log_fn, message) instead of printing directly: this runs
        from inside celf_initialize_target_table while the
        "[CELF GPU] Building target hash map" ActivityHeartbeat is still
        live, and a print() here used to land mid-line on top of the
        heartbeat's \\r-overwritten status (no newline between them -- the
        two outputs visibly ran together). The caller holds onto the
        message and prints it only after the heartbeat has stopped.
        """
        if self._base_words_precomputed is None:
            raise RuntimeError("CELF base words are not cached")
        wf, wo, wl = self._base_words_precomputed
        mf = cl.mem_flags
        self._celf_words_resident = False
        for name in ("_celf_base_words_buf", "_celf_base_offsets_buf", "_celf_base_lengths_buf",
                     "_celf_word_flat_upload_buf", "_celf_word_offsets_upload_buf", "_celf_word_lengths_upload_buf"):
            buf = getattr(self, name, None)
            if buf is not None:
                try:
                    buf.release()
                except Exception:
                    pass
                setattr(self, name, None)

        arrays = (wf, wo, wl)
        total_bytes = sum(int(array.nbytes) for array in arrays)
        try:
            free_vram = int(self.get_free_vram() or 0)
        except Exception:
            free_vram = 0
        try:
            max_alloc = int(self.get_max_allocation() or 0)
        except Exception:
            max_alloc = 0
        allocations_fit = max_alloc <= 0 or all(int(array.nbytes) <= max_alloc for array in arrays)
        memory_budget_ok = free_vram <= 0 or total_bytes <= max(16 * 1024 * 1024, int(free_vram * 0.30))

        if allocations_fit and memory_budget_ok and all(int(array.nbytes) > 0 for array in arrays):
            try:
                self._celf_base_words_buf = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=wf)
                self._celf_base_offsets_buf = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=wo)
                self._celf_base_lengths_buf = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=wl)
                self._celf_words_resident = True
                return [(log_info, f"[CELF GPU] Base word list resident on GPU ({total_bytes / (1024 * 1024):.1f} MiB); reused across CELF rescoring")]
            except Exception as exc:
                residency_warning = (log_warn, f"[CELF GPU] Full word-list residency unavailable; using reusable upload buffers: {exc}")
                for name in ("_celf_base_words_buf", "_celf_base_offsets_buf", "_celf_base_lengths_buf"):
                    buf = getattr(self, name, None)
                    if buf is not None:
                        try:
                            buf.release()
                        except Exception:
                            pass
                    setattr(self, name, None)

        word_batch = max(1, int(self.params.get("WORD_SUB_BATCH", 20000)))
        self._celf_word_flat_upload_buf = cl.Buffer(self.context, mf.READ_ONLY, max(1, word_batch * MAX_WORD_LEN))
        self._celf_word_offsets_upload_buf = cl.Buffer(self.context, mf.READ_ONLY, max(4, word_batch * 4))
        self._celf_word_lengths_upload_buf = cl.Buffer(self.context, mf.READ_ONLY, max(4, word_batch * 4))
        fallback_message = (log_info, "[CELF GPU] Base word list uses reusable GPU upload buffers (low-memory fallback)")
        if "residency_warning" in locals():
            # Surface both: why residency was abandoned, then what was used
            # instead. Caller prints them in this order, one per line.
            return [residency_warning, fallback_message]
        return [fallback_message]

    def celf_prepare_candidate_pool(self, chains):
        """Prepare token buffers and candidate chain sequences once per CELF run."""
        self._celf_kernel_dispatch_totals = {
            "total": 0, "score": 0, "winner_compaction": 0, "clear": 0,
        }
        self._celf_kernel_dispatch_last = {
            "total": 0, "score": 0, "winner_compaction": 0, "clear": 0,
        }
        _pool_t0 = time.perf_counter()
        chains = list(chains)
        if not chains:
            raise ValueError("CELF candidate pool cannot be empty")
        # CELF candidates may include Stage-S A-string atoms. Keep those
        # tokens in the GPU index so exact scoring executes the insertion.
        self.prepare_rule_pool(chains, include_a_strings=True)
        seqs, depths = self._compute_chain_seqs(chains, strict=True)
        seqs_np = np.ascontiguousarray(seqs, dtype=np.int32)
        depths_np = np.ascontiguousarray(depths, dtype=np.int32)
        _pool_prepare_s = time.perf_counter() - _pool_t0
        _pool_alloc_t0 = time.perf_counter()
        mf = cl.mem_flags
        # Build/upload the atomic token buffer once, outside the CELF hot loop.
        self._celf_rules_buf, self._celf_rules_offsets_buf, self._celf_rules_lengths_buf = self._get_rules_buffers(mf)
        self._celf_candidate_seq_buf = cl.Buffer(
            self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=seqs_np
        )
        self._celf_candidate_depths_buf = cl.Buffer(
            self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=depths_np
        )
        self._celf_candidate_index = {chain: i for i, chain in enumerate(chains)}
        self._celf_candidate_rules = chains
        self._celf_candidate_count = len(chains)
        scratch_limit = max(4, int(self.params.get("CELF_SEEN_SCRATCH_MB", 32))) * 1024 * 1024
        by_scratch = max(1, scratch_limit // max(4, self._celf_seen_words * 4))
        configured = max(1, int(self.params.get("CELF_RULE_BATCH_SIZE", 32)))
        self._celf_batch_capacity = min(len(chains), configured, by_scratch)
        self._celf_candidate_indices_buf = cl.Buffer(
            self.context, mf.READ_ONLY, self._celf_batch_capacity * 4
        )
        self._celf_gains_buf = cl.Buffer(
            self.context, mf.READ_WRITE, self._celf_batch_capacity * 4
        )
        self._celf_seen_buf = cl.Buffer(
            self.context, mf.READ_WRITE,
            max(4, self._celf_batch_capacity * self._celf_seen_words * 4),
        )
        seen_buffer_bytes = max(4, self._celf_batch_capacity * self._celf_seen_words * 4)
        # Lazy per-word initialization is experimental and stays opt-in until
        # it has been benchmarked on the user's OpenCL driver. Its epoch table
        # is initialized once and then replaces the per-call full bitmap fill.
        if self._celf_lazy_bitmap_init:
            self._celf_seen_epochs_buf = cl.Buffer(self.context, mf.READ_WRITE, seen_buffer_bytes)
            cl.enqueue_fill_buffer(self.queue, self._celf_seen_epochs_buf, np.int32(0), 0, seen_buffer_bytes)
            self._celf_winner_epochs_buf = cl.Buffer(
                self.context, mf.READ_WRITE, max(4, self._celf_seen_words * 4)
            )
        else:
            # The kernel never dereferences this argument when generation=0;
            # keep only a tiny valid buffer rather than doubling bitmap VRAM.
            self._celf_seen_epochs_buf = cl.Buffer(self.context, mf.READ_WRITE, 4)
            self._celf_winner_epochs_buf = cl.Buffer(self.context, mf.READ_WRITE, 4)
        winner_bitmap_bytes = max(4, self._celf_seen_words * 4)
        self._celf_winner_seen_buf = cl.Buffer(self.context, mf.READ_WRITE, winner_bitmap_bytes)
        # Reuse the existing record-mode output buffers for compacted target
        # IDs. The two modes are mutually exclusive within one CELF round,
        # so this avoids another target_count-sized VRAM allocation.
        self._celf_hit_count_buf = cl.Buffer(self.context, mf.READ_WRITE, 4)
        self._celf_hit_slots_buf = cl.Buffer(
            self.context, mf.READ_WRITE, max(1, self._celf_target_count) * 4
        )
        self._celf_winner_ids_buf = self._celf_hit_slots_buf
        self._celf_winner_count_buf = self._celf_hit_count_buf
        self._celf_winner_count_host = np.zeros(1, dtype=np.int32)
        self._celf_winner_ids_host = np.empty(self._celf_target_count, dtype=np.int32)
        self._celf_seen_epoch = 0
        self._celf_last_exact_indices = None
        self._celf_last_exact_row = None
        self._celf_last_exact_generation = 0
        self._celf_winner_snapshot_valid = False
        self._celf_winner_snapshot_version = None
        self._celf_winner_snapshot_generation = 0
        self._celf_active_version = getattr(self, "_celf_active_version", 0) + 1
        self._celf_last_single_cache = None
        log_info(
            f"[CELF GPU] Candidate pool prepared once: {len(self.gpu_rules):,} atomic tokens, "
            f"{self._celf_candidate_count:,} chains; persistent batch workspace={self._celf_batch_capacity}"
        )
        log_info(
            "[CELF GPU] Winner bitmap cache + GPU compaction enabled; "
            f"lazy bitmap initialization={'EXPERIMENTAL' if self._celf_lazy_bitmap_init else 'disabled (standard fill)'}"
        )
        if os.environ.get("RULEST_CELF_PROFILE") == "1":
            log_info(
                f"[CELF PROFILE] candidate-pool seq/host prep={_pool_prepare_s:.3f}s; "
                f"GPU buffer allocation+upload={time.perf_counter() - _pool_alloc_t0:.3f}s"
            )

    def _celf_begin_kernel_operation(self):
        self._celf_kernel_dispatch_last = {
            "total": 0, "score": 0, "winner_compaction": 0, "clear": 0,
        }

    def _celf_note_kernel_dispatch(self, category):
        """Count an actual enqueue_nd_range_kernel call (not fills/copies)."""
        if category not in {"score", "winner_compaction", "clear"}:
            raise ValueError(f"Unknown CELF kernel dispatch category: {category}")
        totals = self._celf_kernel_dispatch_totals
        last = self._celf_kernel_dispatch_last
        totals["total"] += 1
        totals[category] += 1
        last["total"] += 1
        last[category] += 1

    def celf_dispatch_counts(self):
        """Return cumulative and most-recent CELF OpenCL kernel launch counts."""
        totals = dict(getattr(self, "_celf_kernel_dispatch_totals", {}) or {})
        last = dict(getattr(self, "_celf_kernel_dispatch_last", {}) or {})
        return {
            "total": int(totals.get("total", 0)),
            "score": int(totals.get("score", 0)),
            "winner_compaction": int(totals.get("winner_compaction", 0)),
            "clear": int(totals.get("clear", 0)),
            "last_total": int(last.get("total", 0)),
            "last_score": int(last.get("score", 0)),
            "last_winner_compaction": int(last.get("winner_compaction", 0)),
            "last_clear": int(last.get("clear", 0)),
        }

    def celf_score_candidate_indices_gpu(
        self, candidate_indices, record_hits=False, exact_counts=False,
    ):
        """Score candidate-pool indices directly, avoiding repeated rule-string IPC.

        The web/multi-GPU CELF controller already tracks candidates by their
        stable pool index. Passing int32-sized indices across the worker queue
        avoids serializing rule strings and performing a reverse dictionary
        lookup on every one of the many CELF rescoring batches.
        """
        return self.celf_score_chains_gpu(
            None,
            record_hits=record_hits,
            exact_counts=exact_counts,
            candidate_indices=candidate_indices,
        )

    def celf_score_chains_gpu(
        self, chains=None, record_hits=False, progress_callback=None,
        exact_counts=False, candidate_indices=None,
    ):
        """Score resident candidate sequences with reusable GPU workspace.

        Default batches return fast admissible raw-hit upper bounds. `exact_counts`
        enables per-candidate target-ID deduplication without hit-slot readback;
        `record_hits` is the singleton winner mode that also records matched slots.
        """
        self._celf_begin_kernel_operation()
        _profile_on = os.environ.get("RULEST_CELF_PROFILE") == "1"
        _wall_t0 = time.perf_counter()
        _host_enqueue_s = 0.0
        _host_alloc_s = 0.0
        _wait_wall_s = 0.0
        _h2d_events = []
        _fill_events = []
        _seen_clear_events = []
        _kernel_events = []
        _read_events = []
        if getattr(self, "_celf_active_buf", None) is None:
            raise RuntimeError("CELF target table has not been initialized")
        if candidate_indices is None:
            chains = list(chains or ())
            if not chains:
                return np.zeros(0, dtype=np.int64), []
            if record_hits and len(chains) != 1:
                raise ValueError("record_hits=True requires exactly one candidate chain")
            if not getattr(self, "_celf_candidate_index", None):
                raise RuntimeError("CELF candidate pool has not been prepared")
            try:
                indices = [self._celf_candidate_index[chain] for chain in chains]
            except KeyError as exc:
                raise RuntimeError(f"Candidate was not in the prepared CELF pool: {exc}") from exc
            cache_chain = chains[0] if len(chains) == 1 else None
        else:
            if chains:
                raise ValueError("Pass either chains or candidate_indices, not both")
            indices = [int(index) for index in candidate_indices]
            if not indices:
                return np.zeros(0, dtype=np.int64), []
            if record_hits and len(indices) != 1:
                raise ValueError("record_hits=True requires exactly one candidate index")
            candidate_count = int(getattr(self, "_celf_candidate_count", 0))
            if any(index < 0 or index >= candidate_count for index in indices):
                raise ValueError("CELF candidate index is outside the prepared candidate pool")
            candidate_rules = getattr(self, "_celf_candidate_rules", ())
            cache_chain = candidate_rules[indices[0]] if len(indices) == 1 else None
        n_rules = len(indices)
        if record_hits and n_rules != 1:
            raise ValueError("record_hits=True requires exactly one candidate")
        if record_hits and exact_counts:
            # Recording mode already includes exact counting.
            exact_counts = False
        if not getattr(self, "_celf_candidate_index", None):
            raise RuntimeError("CELF candidate pool has not been prepared")
        if not self.context or not self.kernel_celf_score:
            raise RuntimeError("CELF GPU score kernel is unavailable")
        if n_rules > self._celf_batch_capacity:
            raise ValueError(
                f"CELF batch of {n_rules} exceeds persistent capacity {self._celf_batch_capacity}"
            )
        # Modes: 0=raw upper bound, 1=exact counts per candidate, 2=exact + slots.
        do_exact = bool(record_hits or exact_counts)
        score_mode = 2 if record_hits else (1 if exact_counts else 0)
        # The exact-mode `seen` rows are also the winner's target-ID source.
        # Keep the candidate order until selection.py has materialized the
        # winning row; any later score call replaces this mapping.
        self._celf_last_exact_indices = tuple(indices) if exact_counts and not record_hits else None
        self._celf_last_exact_row = (
            {int(candidate_index): row for row, candidate_index in enumerate(indices)}
            if exact_counts and not record_hits else None
        )
        self._celf_last_single_cache = None
        _enqueue_t0 = time.perf_counter()
        _alloc_t0 = time.perf_counter()
        indices_np = np.ascontiguousarray(indices, dtype=np.int32)
        _host_alloc_s += time.perf_counter() - _alloc_t0
        event = cl.enqueue_copy(self.queue, self._celf_candidate_indices_buf, indices_np, is_blocking=False)
        if _profile_on: _h2d_events.append(event)
        event = cl.enqueue_fill_buffer(self.queue, self._celf_gains_buf, np.int32(0), 0, n_rules * 4)
        if _profile_on: _fill_events.append(event)
        seen_generation = 0
        if do_exact and self._celf_lazy_bitmap_init:
            # Positive generations use first-touch clearing. Generation -1
            # is reserved as the short-lived initialization lock.
            if self._celf_seen_epoch >= 0x7FFFFFFE:
                epoch_bytes = max(4, self._celf_batch_capacity * self._celf_seen_words * 4)
                event = cl.enqueue_fill_buffer(
                    self.queue, self._celf_seen_epochs_buf, np.int32(0), 0, epoch_bytes
                )
                if _profile_on:
                    _fill_events.append(event)
                self._celf_seen_epoch = 1
            else:
                self._celf_seen_epoch += 1
            seen_generation = int(self._celf_seen_epoch)
        elif do_exact:
            seen_bytes = n_rules * self._celf_seen_words * 4
            event = cl.enqueue_fill_buffer(self.queue, self._celf_seen_buf, np.uint32(0), 0, max(4, seen_bytes))
            if _profile_on:
                _fill_events.append(event)
                _seen_clear_events.append(event)
            self._celf_profile["seen_clear_calls"] += 1
            self._celf_profile["seen_clear_bytes"] += int(seen_bytes)
        self._celf_last_exact_generation = (
            int(seen_generation) if exact_counts and not record_hits else 0
        )
        if record_hits:
            event = cl.enqueue_fill_buffer(self.queue, self._celf_hit_count_buf, np.int32(0), 0, 4)
            if _profile_on: _fill_events.append(event)

        n_words_total = len(self._base_words_precomputed[1])  # CELF_N_WORDS_TOTAL_SCOPE_FIX
        word_batch = n_words_total if self._celf_words_resident else max(1, int(self.params.get("WORD_SUB_BATCH", 20000)))
        n_words_total = len(self._base_words_precomputed[1])
        for word_start in range(0, n_words_total, word_batch):
            _kb.check_pause()
            word_end = min(word_start + word_batch, n_words_total)
            if self._celf_words_resident:
                num_words = word_end - word_start
                if num_words <= 0:
                    continue
                bb, bo, bl = self._celf_base_words_buf, self._celf_base_offsets_buf, self._celf_base_lengths_buf
                kernel_word_start = word_start
            else:
                bd = self.get_word_batch_data(word_start, word_end)
                num_words = int(bd["num_words"])
                if num_words <= 0:
                    continue
                event = cl.enqueue_copy(self.queue, self._celf_word_flat_upload_buf, bd["words_flat"], is_blocking=False)
                if _profile_on: _h2d_events.append(event)
                event = cl.enqueue_copy(self.queue, self._celf_word_offsets_upload_buf, bd["word_offsets"], is_blocking=False)
                if _profile_on: _h2d_events.append(event)
                event = cl.enqueue_copy(self.queue, self._celf_word_lengths_upload_buf, bd["word_lengths"], is_blocking=False)
                if _profile_on: _h2d_events.append(event)
                bb, bo, bl = self._celf_word_flat_upload_buf, self._celf_word_offsets_upload_buf, self._celf_word_lengths_upload_buf
                kernel_word_start = 0

            # CELF retains its measured flat word×candidate dispatch. The
            # main Stage-S/Stage-2 kernels use 2D word-tile reductions instead.
            total = num_words * n_rules
            global_size = ((total + self.local_work_size - 1) // self.local_work_size) * self.local_work_size
            self.kernel_celf_score.set_args(
                bb, bo, bl,
                self._celf_rules_buf, self._celf_rules_offsets_buf, self._celf_rules_lengths_buf,
                self._celf_candidate_seq_buf, self._celf_candidate_depths_buf,
                self._celf_candidate_indices_buf,
                self._celf_target_hashes_buf, self._celf_slot_target_ids_buf,
                self._celf_occupied_buf, self._celf_active_buf,
                self._celf_target_bytes_buf, self._celf_target_offsets_buf, self._celf_target_lengths_buf,
                self._celf_seen_buf, self._celf_seen_epochs_buf, self._celf_gains_buf,
                self._celf_hit_slots_buf, self._celf_hit_count_buf,
                np.int32(num_words), np.int32(n_rules), np.int32(kernel_word_start),
                np.int32(self.params["MAX_CHAIN_DEPTH"]),
                np.uint32(self._celf_table_mask), np.int32(self._celf_seen_words),
                np.int32(score_mode), np.int32(seen_generation),
            )
            event = cl.enqueue_nd_range_kernel(
                self.queue, self.kernel_celf_score,
                (global_size,), (self.local_work_size,),
            )
            self._celf_note_kernel_dispatch("score")
            if _profile_on: _kernel_events.append(event)
            # NOTE: do NOT report `word_end` here. The kernel above is enqueued
            # asynchronously (no .wait()) -- it has not run yet, let alone
            # finished, at this point. Reporting completion here used to make
            # the CELF progress bar's "scan words" field jump to N/N (fully
            # scanned) the instant a kernel was merely *submitted*, which for
            # the common GPU-resident-wordlist case (word_batch ==
            # n_words_total, so this loop body runs exactly once) meant the
            # bar claimed "100% scanned" before the real, potentially
            # multi-minute GPU compute + readback below had even started --
            # then sat on that stale 100% with no further update until this
            # whole call returned. That read as the tool being frozen/broken
            # (CELF's "selected" count is genuinely 0 until round 1 finishes
            # -- that part is real, not a display bug -- but "scan words"
            # claiming to already be done was not). Report what has actually
            # been dispatched SO FAR (word_start, i.e. before this chunk),
            # which is honest about what has not yet executed.
            if progress_callback is not None:
                progress_callback(word_start, n_words_total)

        _host_enqueue_s += time.perf_counter() - _enqueue_t0
        _alloc_t0 = time.perf_counter()
        host_gains = np.zeros(n_rules, dtype=np.int32)
        host_count = np.zeros(1, dtype=np.int32) if record_hits else None
        _host_alloc_s += time.perf_counter() - _alloc_t0
        gain_event = cl.enqueue_copy(self.queue, host_gains, self._celf_gains_buf, is_blocking=False)
        if _profile_on: _read_events.append(gain_event)
        if record_hits:
            event = cl.enqueue_copy(self.queue, host_count, self._celf_hit_count_buf, is_blocking=False)
            if _profile_on: _read_events.append(event)
            # One queue synchronization covers stats plus every queued word chunk.
            _wait_t0 = time.perf_counter()
            self.queue.finish()
            _wait_wall_s += time.perf_counter() - _wait_t0
        else:
            _wait_t0 = time.perf_counter()
            gain_event.wait()
            _wait_wall_s += time.perf_counter() - _wait_t0
        # The real work (and the real wait) is above. Only now has the GPU
        # actually produced gains for every dispatched word chunk, so this is
        # the one point where reporting full completion is honest -- unlike
        # the per-chunk calls in the dispatch loop above, which report what
        # was *submitted*, never what has *finished*.
        if progress_callback is not None:
            progress_callback(n_words_total, n_words_total)
        self._celf_release_pending_clear_buffers()
        hit_slots = []
        if record_hits:
            n_hits = min(max(0, int(host_count[0])), self._celf_target_count)
            self._celf_last_hit_count = n_hits
            if n_rules == 1:
                self._celf_last_single_cache = (
                    cache_chain, int(host_gains[0]), self._celf_active_version, None, n_hits
                )
            if n_hits:
                _alloc_t0 = time.perf_counter()
                host_slots = np.zeros(n_hits, dtype=np.int32)
                _host_alloc_s += time.perf_counter() - _alloc_t0
                # get_sub_region(0, n_hits * 4) used to be called here on
                # every singleton exact-rescore -- offset is always 0, only
                # the length varies, so this was creating a brand-new
                # sub-buffer object (a real clCreateSubBuffer driver call,
                # not a free Python view) on every one of these calls.
                # Profiling the equivalent pattern in ranker's CELF GPU path
                # found that driver-side cost dominant enough that caching
                # just the *buffer object* cut that call's time by ~8x. Here
                # the size varies every call (n_hits), so it can't be cached
                # the same way -- but since the offset is always 0, the
                # sub-buffer wrapper isn't needed at all: enqueue_copy()
                # reads however many bytes host_slots.nbytes asks for,
                # starting at device_offset=0, directly from the buffer.
                event = cl.enqueue_copy(
                    self.queue, host_slots, self._celf_hit_slots_buf,
                    is_blocking=False,
                )
                if _profile_on: _read_events.append(event)
                _wait_t0 = time.perf_counter()
                event.wait()
                _wait_wall_s += time.perf_counter() - _wait_t0
                hit_slots = [int(slot) for slot in host_slots]
                if n_rules == 1:
                    self._celf_last_single_cache = (
                        cache_chain, int(host_gains[0]), self._celf_active_version, hit_slots, n_hits
                    )
        else:
            self._celf_last_hit_count = 0

        if _profile_on:
            def _event_seconds(events):
                total = 0.0
                for ev in events:
                    try:
                        total += max(0, int(ev.profile.end) - int(ev.profile.start)) / 1e9
                    except Exception:
                        pass
                return total
            stats = self._celf_profile
            stats["calls"] += 1
            stats["batch_calls"] += int(n_rules > 1)
            stats["singleton_calls"] += int(n_rules == 1)
            stats["candidate_scores"] += n_rules
            mode_name = "record" if record_hits else ("exact" if exact_counts else "upper")
            stats[f"{mode_name}_calls"] += 1
            stats[f"{mode_name}_candidates"] += n_rules
            stats[f"{mode_name}_singletons"] += int(n_rules == 1)
            stats["wall_s"] += time.perf_counter() - _wall_t0
            stats["host_enqueue_s"] += _host_enqueue_s
            stats["host_alloc_s"] += _host_alloc_s
            stats["wait_wall_s"] += _wait_wall_s
            stats["kernel_gpu_s"] += _event_seconds(_kernel_events)
            stats["h2d_gpu_s"] += _event_seconds(_h2d_events)
            stats["fill_gpu_s"] += _event_seconds(_fill_events)
            stats["readback_gpu_s"] += _event_seconds(_read_events)
            stats["seen_clear_gpu_s"] += _event_seconds(_seen_clear_events)
            if do_exact:
                stats["exact_record_s"] += _event_seconds(_kernel_events)
            _now = time.perf_counter()
            if _now - getattr(self, "_celf_profile_last_log", 0.0) >= 10.0:
                self._celf_profile_last_log = _now
                self.celf_report_profile()
        return host_gains.astype(np.int64), hit_slots

    def celf_take_cached_single_score(self, chain):
        """Reuse a just-scored singleton without launching another full wordlist scan."""
        cached = getattr(self, "_celf_last_single_cache", None)
        if cached is None:
            return None
        cached_chain, gain, version, host_slots, n_hits = cached
        if cached_chain != chain or version != self._celf_active_version:
            return None
        if host_slots is None:
            if n_hits:
                host = np.zeros(n_hits, dtype=np.int32)
                # Same get_sub_region() removal as celf_score_chains_gpu
                # above -- offset is always 0 here too, so skip the
                # per-call sub-buffer object and copy straight from the
                # buffer.
                event = cl.enqueue_copy(
                    self.queue, host, self._celf_hit_slots_buf,
                    is_blocking=False,
                )
                event.wait()
                host_slots = [int(slot) for slot in host]
            else:
                host_slots = []
            self._celf_last_single_cache = (cached_chain, gain, version, host_slots, n_hits)
        return int(gain), list(host_slots)

    def celf_seen_target_ids_for_candidate(self, candidate_index):
        """Materialize one candidate's exact target-ID bitmap from the last batch.

        CELF's exact-count kernel already marks every distinct active target in
        a compact per-candidate bitmap. Reading this row avoids launching a
        second full base-word scan solely to collect the winning target IDs.
        The row is valid only until the next scoring call, so selection invokes
        this immediately after comparing the batch's exact gains.
        """
        batch_indices = self._celf_last_exact_indices
        if not batch_indices:
            raise RuntimeError("No exact CELF batch is available for winner materialization")
        try:
            batch_row = batch_indices.index(int(candidate_index))
        except ValueError as exc:
            raise RuntimeError(
                f"Candidate {candidate_index} is not present in the most recent exact CELF batch"
            ) from exc
        if self._celf_seen_buf is None or self._celf_seen_words <= 0:
            raise RuntimeError("CELF exact-score bitmap workspace is unavailable")

        started = time.perf_counter()
        seen_words = int(self._celf_seen_words)
        host_seen = np.empty(seen_words, dtype=np.uint32)
        event = cl.enqueue_copy(
            self.queue,
            host_seen,
            self._celf_seen_buf,
            device_offset=batch_row * seen_words * 4,
            is_blocking=False,
        )
        event.wait()

        target_ids = target_ids_from_seen_words(host_seen, self._celf_target_count)

        stats = self._celf_profile
        stats["winner_bitmap_calls"] += 1
        stats["winner_bitmap_bytes"] += int(host_seen.nbytes)
        stats["winner_bitmap_wall_s"] += time.perf_counter() - started
        # The batch is now consumed. Clearing the mapping catches accidental
        # use after a subsequent non-exact operation or a second materialize.
        self._celf_last_exact_indices = None
        self._celf_last_exact_row = None
        return target_ids

    def celf_capture_exact_winner_bitmap(self, candidate_index):
        """Preserve a current exact-batch row as the round's tentative winner.

        This is a device-to-device copy on the in-order CELF queue. It does
        not wait for the copy and therefore does not add a host synchronization
        to every temporary winner update. Later exact batches may safely reuse
        the scratch bitmap because their work is ordered after this snapshot.
        """
        row_map = getattr(self, "_celf_last_exact_row", None)
        if not row_map:
            raise RuntimeError("No exact CELF bitmap rows are available to snapshot")
        candidate_index = int(candidate_index)
        if candidate_index not in row_map:
            raise RuntimeError(
                f"Candidate {candidate_index} is not present in the latest exact CELF batch"
            )
        if self._celf_winner_seen_buf is None or self._celf_seen_buf is None:
            raise RuntimeError("CELF winner bitmap cache is not allocated")

        started = time.perf_counter()
        seen_words = int(self._celf_seen_words)
        byte_count = max(4, seen_words * 4)
        row = int(row_map[candidate_index])
        cl.enqueue_copy(
            self.queue,
            self._celf_winner_seen_buf,
            self._celf_seen_buf,
            src_offset=row * byte_count,
            dst_offset=0,
            byte_count=byte_count,
        )
        snapshot_generation = int(getattr(self, "_celf_last_exact_generation", 0))
        if snapshot_generation > 0:
            epoch_row_offset = row * byte_count
            cl.enqueue_copy(
                self.queue,
                self._celf_winner_epochs_buf,
                self._celf_seen_epochs_buf,
                src_offset=epoch_row_offset,
                dst_offset=0,
                byte_count=byte_count,
            )
        self._celf_winner_snapshot_valid = True
        self._celf_winner_snapshot_version = int(self._celf_active_version)
        self._celf_winner_snapshot_generation = snapshot_generation
        stats = self._celf_profile
        stats["winner_snapshot_calls"] += 1
        stats["winner_snapshot_bytes"] += int(byte_count * (2 if snapshot_generation > 0 else 1))
        stats["winner_snapshot_wall_s"] += time.perf_counter() - started
        return True

    def celf_materialize_winner_target_ids(self):
        """GPU-compact the preserved winner bitmap and fetch only its IDs.

        The scratch exact bitmap is never decoded on the host and the BASE
        wordlist is not rescanned. A count readback determines the compacted
        prefix length, after which only that prefix is transferred.
        """
        if not getattr(self, "_celf_winner_snapshot_valid", False):
            raise RuntimeError("No preserved CELF winner bitmap is available")
        if self._celf_winner_snapshot_version != int(self._celf_active_version):
            self._celf_winner_snapshot_valid = False
            raise RuntimeError("Preserved CELF winner bitmap belongs to a stale active-target version")
        if not self.kernel_celf_compact:
            raise RuntimeError("CELF GPU bitmap compaction kernel is unavailable")

        self._celf_begin_kernel_operation()
        started = time.perf_counter()
        cl.enqueue_fill_buffer(self.queue, self._celf_winner_count_buf, np.int32(0), 0, 4)
        global_size = (
            (self._celf_seen_words + self.local_work_size - 1) // self.local_work_size
        ) * self.local_work_size
        self.kernel_celf_compact.set_args(
            self._celf_winner_seen_buf,
            self._celf_winner_epochs_buf,
            self._celf_winner_ids_buf,
            self._celf_winner_count_buf,
            np.int32(self._celf_target_count),
            np.int32(self._celf_seen_words),
            np.int32(self._celf_winner_snapshot_generation),
        )
        compact_event = cl.enqueue_nd_range_kernel(
            self.queue, self.kernel_celf_compact,
            (max(self.local_work_size, global_size),), (self.local_work_size,),
        )
        self._celf_note_kernel_dispatch("winner_compaction")
        count_event = cl.enqueue_copy(
            self.queue, self._celf_winner_count_host,
            self._celf_winner_count_buf, is_blocking=False,
        )
        count_event.wait()
        n_ids = int(self._celf_winner_count_host[0])
        if n_ids < 0 or n_ids > self._celf_target_count:
            self._celf_winner_snapshot_valid = False
            raise RuntimeError(
                f"GPU CELF bitmap compaction returned invalid ID count {n_ids}"
            )
        if n_ids:
            host_ids = self._celf_winner_ids_host[:n_ids]
            # For a device-buffer -> host-array copy, PyOpenCL derives the
            # transfer length from ``host_ids.nbytes``.  The read-buffer
            # overload does not accept ``byte_count`` (that parameter is only
            # valid for buffer-to-buffer copies), which otherwise forces the
            # verified Record Mode fallback for every selected winner.
            ids_event = cl.enqueue_copy(
                self.queue, host_ids, self._celf_winner_ids_buf,
                is_blocking=False,
            )
            ids_event.wait()
            target_ids = {int(target_id) for target_id in host_ids}
        else:
            target_ids = set()

        if len(target_ids) != n_ids:
            self._celf_winner_snapshot_valid = False
            raise RuntimeError(
                f"GPU CELF bitmap compaction produced {n_ids} slots but {len(target_ids)} unique IDs"
            )

        self._celf_winner_snapshot_valid = False
        self._celf_winner_snapshot_version = None
        self._celf_winner_snapshot_generation = 0
        stats = self._celf_profile
        stats["winner_bitmap_calls"] += 1
        stats["winner_bitmap_bytes"] += int(n_ids * 4)
        stats["winner_bitmap_wall_s"] += time.perf_counter() - started
        stats["winner_compaction_calls"] += 1
        stats["winner_compaction_bytes"] += int(n_ids * 4)
        stats["winner_compaction_wall_s"] += time.perf_counter() - started
        return target_ids

    def celf_clear_last_hit_slots(self):
        """Clear the winning target slots directly from the reusable GPU buffer."""
        self._celf_begin_kernel_operation()
        n_slots = int(getattr(self, "_celf_last_hit_count", 0))
        if n_slots > 0:
            global_size = ((n_slots + self.local_work_size - 1) // self.local_work_size) * self.local_work_size
            self.kernel_celf_clear.set_args(self._celf_active_buf, self._celf_hit_slots_buf, np.int32(n_slots))
            cl.enqueue_nd_range_kernel(self.queue, self.kernel_celf_clear, (global_size,), (self.local_work_size,))
            self._celf_note_kernel_dispatch("clear")
        self._celf_active_version = getattr(self, "_celf_active_version", 0) + 1
        self._celf_last_single_cache = None
        self._celf_winner_snapshot_valid = False
        self._celf_winner_snapshot_version = None
        self._celf_winner_snapshot_generation = 0

    def celf_target_ids_for_slots(self, slots):
        """Translate table slots through the GPU-resident slot->target map."""
        slots_list = [int(slot) for slot in slots]
        if not slots_list:
            return set()
        slots_np = np.ascontiguousarray(
            [slot for slot in slots_list if 0 <= slot < self._celf_table_size],
            dtype=np.int32,
        )
        if slots_np.size == 0:
            return set()
        if self.kernel_celf_gather_target_ids is None:
            raise RuntimeError("CELF GPU target-ID gather kernel is unavailable")

        mf = cl.mem_flags
        slot_buf = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=slots_np)
        target_ids_buf = cl.Buffer(self.context, mf.READ_WRITE, int(slots_np.size) * 4)
        target_ids_host = np.empty(slots_np.size, dtype=np.int32)
        try:
            lws = max(1, min(int(self.local_work_size), int(self.max_work_group_size)))
            global_size = ((int(slots_np.size) + lws - 1) // lws) * lws
            self.kernel_celf_gather_target_ids.set_args(
                self._celf_slot_target_ids_buf, slot_buf, target_ids_buf,
                np.int32(slots_np.size), np.int32(self._celf_table_size),
            )
            cl.enqueue_nd_range_kernel(
                self.queue, self.kernel_celf_gather_target_ids,
                (global_size,), (lws,),
            )
            cl.enqueue_copy(self.queue, target_ids_host, target_ids_buf).wait()
        finally:
            try:
                slot_buf.release()
            except Exception:
                pass
            try:
                target_ids_buf.release()
            except Exception:
                pass
        return {int(target_id) for target_id in target_ids_host
                if 0 <= int(target_id) < self._celf_target_count}

    def _celf_release_pending_clear_buffers(self):
        """Release temporary slot buffers only after queued GPU work has completed."""
        pending = getattr(self, "_celf_pending_clear_buffers", [])
        self._celf_pending_clear_buffers = []
        self._celf_pending_clear_host_arrays = []
        for buf in pending:
            try:
                buf.release()
            except Exception:
                pass

    def celf_reset_active_targets(self):
        """Restore the GPU active bitmap after a rejected speculative CELF attempt."""
        if not getattr(self, "_celf_active_buf", None):
            raise RuntimeError("CELF target table has not been initialized")
        # Ensure async slot uploads/kernels from the discarded run have
        # completed before releasing their host-side staging arrays. The fresh
        # active bitmap copy is then ordered after all prior queue work.
        self.queue.finish()
        self._celf_release_pending_clear_buffers()
        # Device-to-device restore: the immutable occupied bitmap never leaves VRAM.
        cl.enqueue_copy(self.queue, self._celf_active_buf, self._celf_occupied_buf).wait()
        self._celf_active_version = getattr(self, "_celf_active_version", 0) + 1
        self._celf_last_single_cache = None
        self._celf_winner_snapshot_valid = False
        self._celf_winner_snapshot_version = None
        self._celf_winner_snapshot_generation = 0

    def celf_clear_target_ids(self, target_ids):
        """Clear exact winner IDs using the GPU-resident target->slot map."""
        self._celf_begin_kernel_operation()
        target_ids = sorted({int(target_id) for target_id in target_ids
                             if 0 <= int(target_id) < self._celf_target_count})
        if not target_ids:
            return
        target_ids_np = np.ascontiguousarray(target_ids, dtype=np.int32)
        if (self._celf_clear_slots_buf is None
                or len(target_ids) > self._celf_target_count
                or self.kernel_celf_clear_target_ids is None):
            raise RuntimeError("CELF GPU clear-target workspace/kernel is unavailable or too small")
        cl.enqueue_copy(self.queue, self._celf_clear_slots_buf, target_ids_np, is_blocking=False)
        lws = max(1, min(int(self.local_work_size), int(self.max_work_group_size)))
        global_size = ((len(target_ids) + lws - 1) // lws) * lws
        self.kernel_celf_clear_target_ids.set_args(
            self._celf_active_buf, self._celf_target_slots_buf,
            self._celf_clear_slots_buf, np.int32(len(target_ids)),
            np.int32(self._celf_target_count),
        )
        cl.enqueue_nd_range_kernel(
            self.queue, self.kernel_celf_clear_target_ids,
            (global_size,), (lws,),
        )
        self._celf_note_kernel_dispatch("clear")
        # Preserve the async H2D source array until the next queue synchronization.
        self._celf_pending_clear_host_arrays.append(target_ids_np)
        self._celf_active_version = getattr(self, "_celf_active_version", 0) + 1
        self._celf_last_single_cache = None
        self._celf_winner_snapshot_valid = False
        self._celf_winner_snapshot_version = None
        self._celf_winner_snapshot_generation = 0

    def last_gpu_phase_summary(self):
        """Format the GpuPhaseProfile from whichever GPU-heavy call most
        recently ran on this engine (bloom build, STAGE 1, STAGE S or STAGE 2)
        the same way `celf_profile_summary()` formats CELF's -- so every
        stage's detailed row in the unified profiling table looks the same.
        The caller (extractor.py) must fetch this right after the call it
        wants the breakdown for, before the next GPU-heavy call overwrites
        `_last_gpu_phase_profile`. Returns None when profiling wasn't on for
        that call (so nothing was collected), including on MultiGPUEngine,
        which doesn't define this method at all and is skipped via
        getattr(..., None) at the call sites -- the coarse per-stage wall
        time from StageProfiler still shows up either way, just without
        this GPU-event detail in multi-GPU mode."""
        prof = getattr(self, "_last_gpu_phase_profile", None)
        if prof is None:
            return None
        return prof.summary()

    def celf_profile_summary(self):
        """Build the CELF recompute-cost breakdown as a single formatted
        string (host enqueue, GPU events, synchronization), without logging
        it. Shared by `celf_report_profile()` (periodic/standalone log line)
        and by selection.py, which folds this same string into the unified
        per-stage profiling table's "Selection (CELF greedy)" row instead
        of printing a second, separate block. Returns None if no scoring
        calls were collected yet."""
        p = getattr(self, "_celf_profile", {})
        if not p or not p.get("calls"):
            return None
        calls = max(1, int(p["calls"]))
        dispatch = self.celf_dispatch_counts()
        return (
            "score calls={calls:,} (batch={batch:,}, singleton={single:,}), "
            "GPU kernel launches={dispatch_total:,} "
            "(score={dispatch_score:,}, winner_compaction={dispatch_compaction:,}, clear={dispatch_clear:,}); "
            "candidates={candidates:,}; wall={wall:.3f}s; host alloc={alloc:.3f}s; host enqueue={enqueue:.3f}s; "
            "GPU kernel={kernel:.3f}s; H2D={h2d:.3f}s; fills={fills:.3f}s; "
            "readback={readback:.3f}s; synchronization wait={wait:.3f}s; "
            "winner bitmap fetches={bitmap_calls:,} ({bitmap_mb:.1f} MiB, {bitmap_wall:.3f}s); "
            "snapshots={snapshot_calls:,} ({snapshot_mb:.1f} MiB, {snapshot_wall:.3f}s); "
            "GPU compaction={compact_calls:,} ({compact_mb:.1f} MiB, {compact_wall:.3f}s); "
            "seen bitmap clears={seen_clear_calls:,} ({seen_clear_mb:.1f} MiB, GPU={seen_clear_gpu:.3f}s); "
            "modes upper/exact/record calls={upper_calls:,}/{exact_calls:,}/{record_calls:,}, "
            "candidates={upper_candidates:,}/{exact_candidates:,}/{record_candidates:,}, "
            "singletons={upper_singletons:,}/{exact_singletons:,}/{record_singletons:,}; "
            "avg wall/call={avg:.2f}ms".format(
                calls=int(p["calls"]), batch=int(p["batch_calls"]), single=int(p["singleton_calls"]),
                dispatch_total=int(dispatch.get("total", 0)),
                dispatch_score=int(dispatch.get("score", 0)),
                dispatch_compaction=int(dispatch.get("winner_compaction", 0)),
                dispatch_clear=int(dispatch.get("clear", 0)),
                candidates=int(p["candidate_scores"]), wall=float(p["wall_s"]),
                alloc=float(p["host_alloc_s"]), enqueue=float(p["host_enqueue_s"]), kernel=float(p["kernel_gpu_s"]),
                h2d=float(p["h2d_gpu_s"]), fills=float(p["fill_gpu_s"]),
                readback=float(p["readback_gpu_s"]), wait=float(p["wait_wall_s"]),
                bitmap_calls=int(p.get("winner_bitmap_calls", 0)),
                bitmap_mb=float(p.get("winner_bitmap_bytes", 0)) / (1024 * 1024),
                bitmap_wall=float(p.get("winner_bitmap_wall_s", 0.0)),
                snapshot_calls=int(p.get("winner_snapshot_calls", 0)),
                snapshot_mb=float(p.get("winner_snapshot_bytes", 0)) / (1024 * 1024),
                snapshot_wall=float(p.get("winner_snapshot_wall_s", 0.0)),
                compact_calls=int(p.get("winner_compaction_calls", 0)),
                compact_mb=float(p.get("winner_compaction_bytes", 0)) / (1024 * 1024),
                compact_wall=float(p.get("winner_compaction_wall_s", 0.0)),
                seen_clear_calls=int(p.get("seen_clear_calls", 0)),
                seen_clear_mb=float(p.get("seen_clear_bytes", 0)) / (1024 * 1024),
                seen_clear_gpu=float(p.get("seen_clear_gpu_s", 0.0)),
                upper_calls=int(p.get("upper_calls", 0)),
                exact_calls=int(p.get("exact_calls", 0)),
                record_calls=int(p.get("record_calls", 0)),
                upper_candidates=int(p.get("upper_candidates", 0)),
                exact_candidates=int(p.get("exact_candidates", 0)),
                record_candidates=int(p.get("record_candidates", 0)),
                upper_singletons=int(p.get("upper_singletons", 0)),
                exact_singletons=int(p.get("exact_singletons", 0)),
                record_singletons=int(p.get("record_singletons", 0)),
                avg=1000.0 * float(p["wall_s"]) / calls,
            )
        )

    def celf_report_profile(self):
        """Log recompute costs by host enqueue, GPU events and synchronization.
        Used for the periodic in-flight heartbeat (every 10s of CELF scoring,
        see the call site in this file) -- the final tally at the end of
        selection goes through `celf_profile_summary()` into the unified
        stage table instead, so it isn't printed twice."""
        if os.environ.get("RULEST_CELF_PROFILE") != "1":
            return
        summary = self.celf_profile_summary()
        if summary is None:
            log_info("[CELF PROFILE] no scoring calls collected")
            return
        log_info(f"[CELF PROFILE] {summary}")

    def celf_release_target_table(self):
        """Release GPU-resident CELF table and associated host lookup state."""
        # RULEST_CELF_PACKED_TARGETS_V10_1: release packed-target offsets buffer idempotently.
        _celf_offsets_buf = getattr(self, "_celf_target_offsets_buf", None)
        if _celf_offsets_buf is not None:
            try:
                _celf_offsets_buf.release()
            except Exception:
                pass
        self._celf_target_offsets_buf = None

        try:
            if getattr(self, "queue", None) is not None:
                self.queue.finish()
        except Exception:
            pass
        self._celf_release_pending_clear_buffers()
        names = (
            "_celf_target_hashes_buf", "_celf_slot_target_ids_buf", "_celf_target_slots_buf",
            "_celf_occupied_buf",
            "_celf_active_buf", "_celf_target_bytes_buf", "_celf_target_lengths_buf",
            "_celf_base_words_buf", "_celf_base_offsets_buf", "_celf_base_lengths_buf",
            "_celf_word_flat_upload_buf", "_celf_word_offsets_upload_buf", "_celf_word_lengths_upload_buf",
            "_celf_candidate_seq_buf", "_celf_candidate_depths_buf", "_celf_candidate_indices_buf",
            "_celf_gains_buf", "_celf_seen_buf", "_celf_seen_epochs_buf",
            "_celf_winner_seen_buf", "_celf_winner_epochs_buf",
            "_celf_hit_count_buf", "_celf_hit_slots_buf",
            "_celf_clear_slots_buf",
        )
        for name in names:
            buf = getattr(self, name, None)
            if buf is not None:
                try:
                    buf.release()
                except Exception:
                    pass
            setattr(self, name, None)
        self._celf_winner_ids_buf = None
        self._celf_winner_count_buf = None
        self._celf_target_count = 0
        self._celf_table_size = 0
        self._celf_table_mask = 0
        self._celf_bitmap_words = 0
        self._celf_seen_words = 0
        self._celf_candidate_index = {}
        self._celf_candidate_rules = []
        self._celf_candidate_count = 0
        self._celf_batch_capacity = 0
        self._celf_last_hit_count = 0
        self._celf_last_single_cache = None
        self._celf_last_exact_indices = None
        self._celf_last_exact_row = None
        self._celf_last_exact_generation = 0
        self._celf_winner_snapshot_valid = False
        self._celf_winner_snapshot_version = None
        self._celf_winner_snapshot_generation = 0
        self._celf_seen_epoch = 0
        self._celf_active_version = getattr(self, "_celf_active_version", 0) + 1
        self._celf_targets = []
        self._celf_words_resident = False
        self._celf_pending_clear_host_arrays = []

    def verify_pairs_exact(self, base_words, selected_chains, pairs, batch_size=200000):
        """--exact-recovery: for a small set of (chain_idx, base_word_idx)
        pairs (chain_idx indexes into `selected_chains`, base_word_idx
        indexes into `base_words`), compute the ACTUAL mangled output string
        on GPU (same apply() as the bloom-gated kernels, just unconditional
        + no bloom) and return them aligned with `pairs`, so the caller can
        check each one against a real (non-bloom) set of target_words. Meant
        to be called only with the already-small selected ruleset x its
        recorded hits — NOT a full base_words x rules sweep."""
        if not self.compile_kernel() or not self.kernel_verify:
            return [None] * len(pairs)
        # Atomic-token universe for these chains only (not the full phase1
        # pool) — keeps _get_rules_buffers()/rule_index scoped to exactly
        # what's needed for this verification pass.
        atomic = sorted({tok for c in selected_chains for tok in split_rule_chain(c)})
        # If the caller (evaluate_full_coverage's loop in selection.py)
        # already called prepare_rule_pool() with this same chain batch,
        # rule_index already covers every token we need — skip rebuilding
        # gpu_rules/rule_index (and the resulting rules-buffer re-upload in
        # _get_rules_buffers) a second time for nothing.
        if not all(tok in self.rule_index for tok in atomic):
            self.gpu_rules = atomic
            self.rule_index = {r: i for i, r in enumerate(atomic)}
        seqs, depths = self._compute_chain_seqs(selected_chains, strict=True)
        mcd = self.params['MAX_CHAIN_DEPTH']
        seqs_np = np.array(seqs, dtype=np.int32)
        depths_np = np.array(depths, dtype=np.int32)
        bwf, bwo, bwl = self._flatten(base_words)
        results = [None] * len(pairs)
        mf = cl.mem_flags
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start:start + batch_size]
            npairs = len(chunk)
            if npairs == 0:
                continue
            pw = np.array([p[1] for p in chunk], dtype=np.int32)  # base_word idx
            pc = np.array([p[0] for p in chunk], dtype=np.int32)  # chain idx
            bufs = []
            try:
                def B(arr, f=mf.READ_ONLY):
                    b = cl.Buffer(self.context, f | mf.COPY_HOST_PTR, hostbuf=arr); bufs.append(b); return b
                bb = B(bwf); bbo = B(bwo); bbl = B(bwl)
                rb, rbo, rbl = self._get_rules_buffers(mf)
                csb = B(seqs_np); cdb = B(depths_np)
                pwb = B(pw); pcb = B(pc)
                out_buf = cl.Buffer(self.context, mf.WRITE_ONLY, npairs * MAX_OUTPUT_LEN); bufs.append(out_buf)
                out_len_buf = cl.Buffer(self.context, mf.WRITE_ONLY, npairs * 4); bufs.append(out_len_buf)
                gs = ((npairs + self.local_work_size - 1) // self.local_work_size) * self.local_work_size
                self.kernel_verify.set_args(bb, bbo, bbl, rb, rbo, rbl, csb, cdb, pwb, pcb,
                                             np.int32(npairs), np.int32(mcd), out_buf, out_len_buf)
                cl.enqueue_nd_range_kernel(self.queue, self.kernel_verify, (gs,), (self.local_work_size,))
                if not self._safe_queue_finish():
                    self._reset_gpu(RuntimeError("queue.finish() timed out or failed"))
                    continue
                lens = np.zeros(npairs, dtype=np.int32)
                cl.enqueue_copy(self.queue, lens, out_len_buf)
                data = np.zeros(npairs * MAX_OUTPUT_LEN, dtype=np.uint8)
                cl.enqueue_copy(self.queue, data, out_buf)
                for i in range(npairs):
                    ol = int(lens[i])
                    if ol <= 0:
                        results[start + i] = ''
                        continue
                    s = bytes(data[i * MAX_OUTPUT_LEN:i * MAX_OUTPUT_LEN + ol]).decode('latin-1', errors='ignore')
                    results[start + i] = s
            except Exception as e:
                log_warn(f"Verify kernel error: {e}")
                self._reset_gpu(e)
            finally:
                for b in bufs:
                    try: b.release()
                    except Exception: pass
        return results

    def get_generated_atomic_rule_pool(self):
        """Return the compact atom pool prepared by the latest Stage-2 generation."""
        atoms = getattr(self, "_last_generated_atomic_rules", None)
        return list(atoms) if atoms is not None else None

    def prepare_atomic_rule_pool(self, atoms):
        """Force-rebuild the GPU atom index from already-tokenized rule atoms.

        Use this when a caller has maintained the exact atom universe during
        generation or validation. Inputs are sorted/deduplicated here so the
        resulting index is identical to prepare_rule_pool()'s output.
        """
        # collect_atomic_rule_tokens() already returns a sorted, unique list;
        # keep that fast path rather than sorting and hashing it a second time.
        if isinstance(atoms, list) and all(atoms[i - 1] < atoms[i] for i in range(1, len(atoms))):
            atomic = atoms
        else:
            atomic = sorted(set(atoms or ()))
        self.gpu_rules = atomic
        self.rule_index = {rule: index for index, rule in enumerate(atomic)}
        return True

    def prepare_rule_pool(self, chains, *, include_a_strings=True):
        """Force-rebuild gpu_rules/rule_index for the tokens used by chains.

        Stage-S A-string atoms are included by default. This is required
        because Bloom-positive A candidates flow through Stage 2 and CELF;
        otherwise they resolve to a missing index and the GPU can silently
        stop before applying the actual insertion.

        Unlike ensure_rules_ready(), this always rebuilds. When the caller
        already owns the exact atom universe, use prepare_atomic_rule_pool()
        to avoid retokenizing a large chain collection.
        """
        atomic = collect_atomic_rule_tokens(chains, include_a_strings=include_a_strings)
        return self.prepare_atomic_rule_pool(atomic)

    def ensure_rules_ready(self, phase1_rules):
        """Populate gpu_rules/rule_index on demand. Split out of the various
        call sites so it can also be invoked remotely as a single RPC by
        ProcessEngineProxy (a remote caller can't just poke .gpu_rules /
        .rule_index attributes and expect them to affect the real engine
        living in another process)."""
        if not self.rule_index:
            self.gpu_rules = HashcatRuleValidator.validate_rules_for_gpu(phase1_rules)
            self.rule_index = {r: i for i, r in enumerate(self.gpu_rules)}
        return True
