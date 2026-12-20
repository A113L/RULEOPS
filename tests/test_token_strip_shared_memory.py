import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rulest.token_strip as token_strip


def test_packed_word_buffer_round_trips_utf8_and_lazy_ranges():
    words = ["plain", "pāsswörd", "", "nul\x00inside", "終"]
    with token_strip.PackedWordBuffer(words) as packed:
        assert len(packed) == len(words)
        assert packed._offsets.format == "Q"
        assert packed._offsets[-1] == len("".join(words).encode("utf-8"))
        assert list(packed[:]) == words
        assert list(packed.range_view(1, 4)) == words[1:4]
        assert list(packed[1:5:2]) == ["pāsswörd", "nul\x00inside"]
        assert packed[-1] == "終"


def test_word_range_tasks_are_lazy_integer_ranges():
    tasks = token_strip._iter_word_ranges(5, 2)
    assert iter(tasks) is tasks
    assert list(tasks) == [(0, 2), (2, 4), (4, 5)]


def test_ordered_pool_progress_uses_completed_range(monkeypatch):
    progress = {}

    class RecordingProgress:
        def __init__(self, total, **_kwargs):
            progress["total"] = total
            progress["updates"] = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def set_postfix(self, *_args, **_kwargs):
            pass

        def update(self, amount):
            progress["updates"].append(amount)

    class FakeAsyncResult:
        def __init__(self, value):
            self.value = value

        def ready(self):
            return True

        def get(self):
            return self.value

    class FakePool:
        def __init__(self, *, initializer, initargs, **_kwargs):
            initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            token_strip._worker_close_p0()
            return False

        def apply_async(self, function, args=(), callback=None, error_callback=None):
            try:
                value = function(*args)
            except Exception as exc:  # pragma: no cover - defensive, mirrors real Pool
                if error_callback is not None:
                    error_callback(exc)
                raise
            if callback is not None:
                callback(value)
            return FakeAsyncResult(value)

        def terminate(self):
            pass

    class FakeContext:
        Pool = FakePool

    monkeypatch.setattr(token_strip.mp, "get_context", lambda _method: FakeContext())
    monkeypatch.setattr(token_strip, "tqdm", RecordingProgress)
    monkeypatch.setattr(token_strip._kb, "poll", lambda: False)

    result = token_strip.extract_token_strip_rules(
        ["Hello", "hello", "HELLO", "hello", "Hello"],
        {"hello"},
        max_depth=2,
        min_stem_len=4,
        workers=1,
        chunk_size=2,
        backend="cpu",
    )

    assert {"c", "E", "u"}.issubset(set(result))
    assert progress["total"] == 5
    assert progress["updates"] == [2, 2, 1]
    assert sum(progress["updates"]) == progress["total"]


def test_real_pool_matches_single_and_multi_worker_results():
    targets = ["Hello", "hello", "HELLO", "hElLo"]
    base_words = {"hello"}
    single = token_strip.extract_token_strip_rules(
        targets, base_words, max_depth=2, min_stem_len=4,
        workers=1, chunk_size=1,
        backend="cpu",
    )
    parallel = token_strip.extract_token_strip_rules(
        targets, base_words, max_depth=2, min_stem_len=4,
        workers=2, chunk_size=1,
        backend="cpu",
    )
    assert parallel == single


def test_shared_wordlist_stage0_uses_spawn_without_serializing_words(tmp_path):
    from rulest.io_utils import load_wordlist

    target_file = tmp_path / "targets.txt"
    base_file = tmp_path / "base.txt"
    # Duplicate source rows make the shared offset allocation larger than
    # the unique word count; worker attachment must use only the populated prefix.
    target_file.write_bytes(b"Hello\nhello\nHELLO\nhello\n")
    base_file.write_bytes(b"hello\n")
    targets = load_wordlist(target_file)
    base = load_wordlist(base_file, retain_membership_index=True)
    try:
        result = token_strip.extract_token_strip_rules(
            targets,
            base,
            max_depth=2,
            min_stem_len=4,
            workers=2,
            chunk_size=1,
            start_method="spawn",
            backend="cpu",
        )
        assert {"c", "E", "u"}.issubset(set(result))
        assert base.membership_index is None  # Released after Stage 0.
    finally:
        targets.close()
        base.close()


def test_spawn_stage0_preserves_latin1_words(tmp_path):
    from rulest.io_utils import load_wordlist

    target_file = tmp_path / "latin1_targets.txt"
    base_file = tmp_path / "latin1_base.txt"
    target_file.write_bytes(b"caf\xe9!\n")
    base_file.write_bytes(b"caf\xe9\n")
    targets = load_wordlist(target_file)
    base = load_wordlist(base_file, retain_membership_index=True)
    try:
        assert targets[0] == "café!"
        # The punctuation is a suffix in the actual file; exercise the shared
        # worker attachment path with the same latin-1 encoding as the loader.
        result = token_strip.extract_token_strip_rules(
            targets,
            base,
            max_depth=1,
            min_stem_len=4,
            workers=1,
            chunk_size=1,
            start_method="spawn",
            backend="cpu",
        )
        assert "$!" in result
    finally:
        targets.close()
        base.close()


def test_shared_wordlist_keeps_compact_membership_on_fork(tmp_path, monkeypatch):
    from rulest.io_utils import load_wordlist

    target_file = tmp_path / "targets_native.txt"
    base_file = tmp_path / "base_native.txt"
    target_file.write_bytes(b"Hello\nhello\nHELLO\n")
    base_file.write_bytes(b"hello\n")
    targets = load_wordlist(target_file)
    base = load_wordlist(base_file, retain_membership_index=True)
    real_sysconf = token_strip.os.sysconf
    messages = []

    def generous_sysconf(name):
        if name == "SC_AVPHYS_PAGES":
            return 10**9
        if name == "SC_PAGE_SIZE":
            return 4096
        return real_sysconf(name)

    monkeypatch.setattr(token_strip.os, "sysconf", generous_sysconf)
    monkeypatch.setattr(token_strip, "log_info", messages.append)
    try:
        result = token_strip.extract_token_strip_rules(
            targets,
            base,
            max_depth=2,
            min_stem_len=4,
            workers=1,
            chunk_size=2,
            start_method="fork",
            backend="cpu",
        )
        assert {"c", "E", "u"}.issubset(set(result))
        assert any("shared exact hash table" in message and "no Python set expansion" in message
                   for message in messages)
        assert base.membership_index is None
    finally:
        targets.close()
        base.close()


def test_return_set_mode_avoids_sorted_list_materialization():
    targets = ["Hello", "HELLO", "hello"]
    base_words = {"hello"}
    as_list = token_strip.extract_token_strip_rules(
        targets, base_words, max_depth=2, min_stem_len=4, workers=1, chunk_size=1,
        backend="cpu",
    )
    as_set = token_strip.extract_token_strip_rules(
        targets, base_words, max_depth=2, min_stem_len=4, workers=1, chunk_size=1,
        return_set=True,
        backend="cpu",
    )
    assert isinstance(as_set, set)
    assert as_set == set(as_list)


def test_stage0_auto_worker_count_uses_available_affinity_and_cgroup(monkeypatch):
    monkeypatch.setattr(token_strip.mp, "cpu_count", lambda: 64)
    monkeypatch.setattr(token_strip.os, "sched_getaffinity", lambda _pid: set(range(32)), raising=False)
    monkeypatch.setattr(token_strip, "_stage0_cgroup_cpu_limit", lambda: 12)
    # There is no fixed 8-worker cap or stale environment override.
    monkeypatch.setenv("RULEST_TOKEN_STRIP_AUTO_WORKERS", "2")
    assert token_strip.resolve_token_strip_workers(0) == 12


def test_stage0_auto_worker_count_falls_back_to_cpu_count(monkeypatch):
    monkeypatch.setattr(token_strip.mp, "cpu_count", lambda: 24)
    monkeypatch.setattr(
        token_strip.os, "sched_getaffinity",
        lambda _pid: (_ for _ in ()).throw(OSError("affinity unavailable")),
        raising=False,
    )
    monkeypatch.setattr(token_strip, "_stage0_cgroup_cpu_limit", lambda: None)
    assert token_strip.resolve_token_strip_workers(0) == 24


def test_stage0_batch_defaults_to_512_and_is_clamped():
    assert token_strip.resolve_token_strip_chunk_size() == 512
    assert token_strip.resolve_token_strip_chunk_size(0, 64) == 512
    assert token_strip.resolve_token_strip_chunk_size(512, 64) == 512
    assert token_strip.resolve_token_strip_chunk_size(77, 64) == 77
    assert token_strip.resolve_token_strip_chunk_size(900, 2) == 512



def test_stage0_worker_count_uses_all_available_cpus_not_a_ram_guess(monkeypatch):
    monkeypatch.setattr(token_strip, "_stage0_available_cpu_count", lambda: 64)
    # RAM heuristics no longer silently reduce the requested full-CPU run.
    assert token_strip.resolve_token_strip_workers(0) == 64

def test_stage0_explicit_worker_count_is_preserved(monkeypatch):
    monkeypatch.setattr(token_strip.mp, "cpu_count", lambda: 64)
    assert token_strip.resolve_token_strip_workers(12) == 12


def test_offset_rule_buffer_deduplicates_exactly_and_serializes_compact_records(monkeypatch):
    # Force every input onto the same initial hash slot to exercise collision
    # resolution and byte-for-byte equality rather than relying on hash luck.
    monkeypatch.setattr(
        token_strip._OffsetRuleBuffer,
        "_hash",
        staticmethod(lambda _raw: 7),
    )
    buffer = token_strip._OffsetRuleBuffer(initial_capacity=16)
    expected = [f"$x{i}" for i in range(80)]
    for rule in expected:
        assert buffer.add(rule)
    for rule in expected:
        assert not buffer.add(rule)
    payload = buffer.to_bytes()
    decoded = list(token_strip._iter_offset_rule_payload(payload))
    assert decoded == expected
    # Records contain only a 10-byte header plus encoded bytes, not Python
    # object/pickle metadata for every rule.
    assert len(payload) == sum(10 + len(rule.encode("utf-8")) for rule in expected)


def test_offset_rule_buffer_take_payload_transfers_arena_without_copying():
    buffer = token_strip._OffsetRuleBuffer()
    expected = ["l", "u", "c", "r", "T0", "$1"]
    for rule in expected:
        buffer.add(rule)

    payload = buffer.take_payload()
    assert isinstance(payload, bytearray)
    assert list(token_strip._iter_offset_rule_payload(payload)) == expected
    assert len(buffer) == 0
    assert len(buffer._arena) == 0
    assert buffer.add("l")


def test_offset_rule_buffer_supports_membership_iteration_and_clear(monkeypatch):
    monkeypatch.setattr(
        token_strip._OffsetRuleBuffer,
        "_hash",
        staticmethod(lambda _raw: 3),
    )
    buffer = token_strip._OffsetRuleBuffer(initial_capacity=16)
    expected = ["l", "u", "c", "r", "T0", "$1"]
    for rule in expected:
        assert buffer.add(rule)
    assert list(buffer) == expected
    assert all(rule in buffer for rule in expected)
    assert "not-a-rule" not in buffer
    buffer.clear()
    assert len(buffer) == 0
    assert list(buffer) == []
    assert buffer.add("l")


def test_spawn_stage0_converts_small_python_base_set_to_shared_descriptor(monkeypatch):
    captured = {}

    class FakeAsyncResult:
        def __init__(self, value):
            self.value = value

        def get(self):
            return self.value

    class CapturingPool:
        def __init__(self, *, initializer, initargs, **_kwargs):
            captured["membership_spec"] = initargs[0]
            initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            token_strip._worker_close_p0()
            return False

        def apply_async(self, function, args=(), callback=None, error_callback=None):
            try:
                value = function(*args)
            except Exception as exc:
                if error_callback is not None:
                    error_callback(exc)
                raise
            if callback is not None:
                callback(value)
            return FakeAsyncResult(value)

        def terminate(self):
            pass

    class FakeContext:
        Pool = CapturingPool

    monkeypatch.setattr(token_strip.mp, "get_context", lambda _method: FakeContext())
    monkeypatch.setattr(token_strip._kb, "poll", lambda: False)

    result = token_strip.extract_token_strip_rules(
        ["Hello"], {"hello"}, max_depth=2, min_stem_len=4,
        workers=1, chunk_size=512, start_method="spawn",
        backend="cpu",
    )

    assert {"c", "E"}.issubset(set(result))
    assert captured["membership_spec"][0] == "flat64"


def test_stage0_streams_unique_rules_to_callback_without_global_result_set():
    targets = ["Hello", "hello", "HELLO", "hElLo", "Hello"]
    base_words = {"hello"}
    received = token_strip._OffsetRuleBuffer()

    def collect(rule):
        return received.add(rule)

    count = token_strip.extract_token_strip_rules(
        targets,
        base_words,
        max_depth=2,
        min_stem_len=4,
        workers=2,
        chunk_size=1,
        on_rule=collect,
        backend="cpu",
    )
    assert count == len(received)
    assert {"c", "E", "u"}.issubset(received)
