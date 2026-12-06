"""Unit tests for rulest.minimize: signature-based functional minimization."""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from rulest.minimize import compute_rule_signature_hash, minimize_by_signature


PROBES = ['abc', 'Hello', 'test123']


class TestComputeRuleSignatureHash:

    def test_deterministic_for_same_rule_and_probes(self):
        sig1 = compute_rule_signature_hash('l', PROBES)
        sig2 = compute_rule_signature_hash('l', PROBES)
        assert sig1 == sig2

    def test_functionally_equivalent_rules_share_signature(self):
        # 'u' twice in a row behaves like 'u' once on these probe words.
        sig_u = compute_rule_signature_hash('u', PROBES)
        sig_uu = compute_rule_signature_hash('u u', PROBES)
        assert sig_u == sig_uu

    def test_functionally_different_rules_have_different_signatures(self):
        sig_l = compute_rule_signature_hash('l', PROBES)
        sig_u = compute_rule_signature_hash('u', PROBES)
        assert sig_l != sig_u

    def test_unsupported_rule_returns_sentinel(self):
        sig = compute_rule_signature_hash('Q', PROBES)
        assert sig.startswith('__UNSUPPORTED__')
        assert sig == '__UNSUPPORTED__::Q'

    def test_signature_depends_on_probe_words(self):
        sig_a = compute_rule_signature_hash('c', ['abc'])
        sig_b = compute_rule_signature_hash('c', ['xyz'])
        assert sig_a != sig_b


class TestMinimizeBySignature:

    def test_empty_counter_returns_empty_counter(self):
        result = minimize_by_signature(Counter(), PROBES)
        assert result == Counter()

    def test_removes_functionally_duplicate_rules(self):
        # 'l' and 'l l' are functionally identical on these probes.
        counter = Counter({'l': 5, 'l l': 3})
        result = minimize_by_signature(counter, PROBES)
        assert len(result) == 1
        # The single survivor keeps the higher of the two counts.
        assert list(result.values())[0] == 5

    def test_keeps_functionally_distinct_rules(self):
        counter = Counter({'l': 5, 'u': 3, 'c': 1})
        result = minimize_by_signature(counter, PROBES)
        assert len(result) == 3
        assert set(result.keys()) == {'l', 'u', 'c'}

    def test_prefers_shorter_rule_on_tie(self):
        # Same count, functionally equivalent -> shorter chain should survive.
        counter = Counter({'u u u': 10, 'u': 10})
        result = minimize_by_signature(counter, PROBES)
        assert len(result) == 1
        assert list(result.keys())[0] == 'u'

    def test_unsupported_rules_each_keep_one_survivor(self):
        counter = Counter({'Q': 2, 'M': 4})
        result = minimize_by_signature(counter, PROBES)
        # Both are unsupported but distinct sentinel signatures (rule-specific),
        # so both should survive independently.
        assert set(result.keys()) == {'Q', 'M'}


if __name__ == "__main__":
    import pytest
    print(f"Running {__file__} directly — use `pytest {__file__}` for full output.\n")
    raise SystemExit(pytest.main([__file__, "-v"]))


def _reference_minimize(counter, probes):
    """Historic full-probe implementation used as a semantic reference."""
    import hashlib
    from collections import defaultdict
    from rulest.common import py_apply_chain
    groups = defaultdict(list)
    for rule, count in counter.items():
        outputs = []
        for word in probes:
            output = py_apply_chain(rule, word)
            if output is None:
                signature = '__UNSUPPORTED__::' + rule
                break
            outputs.append(output)
        else:
            combined = '\x00'.join(outputs).encode('utf-8', errors='replace')
            signature = hashlib.blake2b(combined, digest_size=16).hexdigest()
        groups[signature].append((rule, count))
    result = Counter()
    for group in groups.values():
        rule, count = min(group, key=lambda item: (-item[1], len(item[0].split()), item[0]))
        result[rule] = count
    return result


def test_progressive_minimization_refines_late_probe_collisions(monkeypatch):
    import rulest.minimize as minimize_module

    probes = ['abc', '!#', 'Hello', 'Password']
    counter = Counter({'@!': 5, '@#': 7, 'l': 6, 'l l': 8, 'u': 2})
    monkeypatch.setattr(minimize_module, 'MINIMIZE_PROBE_BATCH_SIZE', 1)

    result = minimize_module.minimize_by_signature(counter, probes)

    assert result == _reference_minimize(counter, probes)
    # '@!' and '@#' are identical on the first probe but differ on the next.
    assert '@!' in result and '@#' in result


def test_offset_progressive_minimization_matches_full_reference(monkeypatch):
    import rulest.minimize as minimize_module

    probes = ['abc', '!#', 'Hello', 'Password']
    counter = Counter({'@!': 5, '@#': 7, 'l': 6, 'l l': 8, 'u': 2, 'u u': 3})
    monkeypatch.setattr(minimize_module, 'MINIMIZE_PROBE_BATCH_SIZE', 1)
    monkeypatch.setattr(minimize_module, 'MINIMIZE_BATCH_SIZE', 2)

    result = minimize_module.minimize_by_signature(counter, probes)

    assert result == _reference_minimize(counter, probes)


def test_offset_worker_pool_refines_collision_records(monkeypatch):
    import rulest.minimize as minimize_module

    # 500 syntactically distinct rules split into two functional classes.
    # All produce the same output on probe 1; probe 2 separates the classes.
    counter = Counter()
    for depth in range(1, 251):
        counter[' '.join(['@!'] * depth)] = depth
        counter[' '.join(['@#'] * depth)] = depth
    probes = ['abc', '!#']
    monkeypatch.setattr(minimize_module, 'MINIMIZE_PROBE_BATCH_SIZE', 1)
    monkeypatch.setattr(minimize_module, 'MINIMIZE_BATCH_SIZE', 64)

    result = minimize_module.minimize_by_signature(counter, probes)

    expected = _reference_minimize(counter, probes)
    assert result == expected
    assert len(result) == 2


def test_compiled_chain_probe_signatures_match_shared_rule_applicator():
    import rulest.minimize as minimize_module
    from rulest.common import py_apply_chain
    from utilities.hashcat_rule_validation import tokenize_hashcat_rule

    probes = ['abc', 'Password', '!@#', 'a b', 'test123']
    rules = ['l', 'u u', 'c', '$1 ^!', 's a@ @#', 'Q', '']
    for rule in rules:
        expected = [py_apply_chain(rule, word) for word in probes]
        atoms = tokenize_hashcat_rule(rule)
        assert atoms is not None
        actual = [minimize_module._apply_compiled_chain(list(atoms), word)
                  for word in probes]
        assert actual == expected
        assert minimize_module.compute_rule_signature_hash(rule, probes) == \
            minimize_module._probe_chunk_signature(rule, probes, 0, len(probes))


def test_progressive_minimizer_avoids_full_probe_pass_for_unique_rules(monkeypatch):
    import rulest.minimize as minimize_module

    # Most substitutions are distinguishable on the first, deliberately
    # high-entropy alphabet probe.  Only no-op substitutions need later probes.
    replacements = '!@#$%^&*()-_=+[]{}|;:,.<>?/~0123456789'
    counter = Counter()
    for original in 'abcdefghijklmnopqrstuvwxyz':
        for replacement in replacements:
            rule = 's' + original + replacement
            counter[rule] = 1

    monkeypatch.setattr(minimize_module.mp, 'cpu_count', lambda: 1)
    monkeypatch.setattr(minimize_module, 'MINIMIZE_PROBE_BATCH_SIZE', 8)

    calls = [0]
    original_apply = minimize_module._py_apply_single_rule

    def counted_apply(operation, word):
        calls[0] += 1
        return original_apply(operation, word)

    monkeypatch.setattr(minimize_module, '_py_apply_single_rule', counted_apply)
    from rulest.common import BUILTIN_PROBES
    result = minimize_module.minimize_by_signature(counter, BUILTIN_PROBES)

    full_scan_calls = len(counter) * len(BUILTIN_PROBES)
    assert result
    assert calls[0] < full_scan_calls * 0.4


def test_offset_minimizer_returns_original_counter_when_first_pass_is_unique(monkeypatch):
    import rulest.minimize as minimize_module

    # The first prioritized probe distinguishes every substitution, so the
    # offset backend can return the original Counter without a rebuild.
    replacements = '!@#$%^&*()-_=+[]{}|;:,.<>?/~0123456789'
    counter = Counter()
    for original in 'abcdef':
        for replacement in replacements:
            counter['s' + original + replacement] = 1

    monkeypatch.setattr(minimize_module.mp, 'cpu_count', lambda: 1)

    result = minimize_module.minimize_by_signature(counter, minimize_module._PRIORITY_PROBES)

    assert result is counter


def test_offset_minimizer_returns_original_when_late_probes_split_collision(monkeypatch):
    import rulest.minimize as minimize_module

    counter = Counter({'@!': 5, '@#': 7})
    monkeypatch.setattr(minimize_module, 'MINIMIZE_PROBE_BATCH_SIZE', 1)
    monkeypatch.setattr(minimize_module.mp, 'cpu_count', lambda: 1)

    result = minimize_module.minimize_by_signature(counter, ['abc', '!#', 'Hello'])

    assert result is counter
    assert result == Counter({'@!': 5, '@#': 7})




def test_offset_record_uses_compact_fixed_width_layout():
    import rulest.minimize as minimize_module

    assert minimize_module._record_dtype(100).itemsize == 31
    assert minimize_module._record_dtype(0x1_0000_0000).itemsize == 35


def test_unsupported_rules_remain_distinct_in_offset_minimizer():
    counter = Counter({'Q': 2, 'M': 3, 'u': 1})
    result = minimize_by_signature(counter, PROBES)
    assert set(result) == {'Q', 'M', 'u'}


def test_final_collision_resolution_aborts_cleanly_on_early_quit(monkeypatch):
    import numpy as np
    import rulest.minimize as minimize_module

    records = np.zeros(2, dtype=minimize_module._record_dtype(2))
    records["idx"] = np.array([0, 1], dtype=records.dtype["idx"])
    records["kind"] = 0
    records["sig"] = b"\x00" * 16
    keep_mask = np.zeros(2, dtype=np.bool_)
    monkeypatch.setattr(minimize_module._kb, "poll", lambda: True)

    completed = minimize_module._resolve_final_collisions(
        records, 2, ["l", "l l"], Counter({"l": 5, "l l": 3}), keep_mask
    )

    assert completed is False
    assert keep_mask.tolist() == [False, False]


def test_shared_rule_blob_keeps_offsets_and_decodes_without_bytes_slice():
    import rulest.minimize as minimize_module

    info = minimize_module._build_rule_blob(["l", "ąż", "s a@"], shared=True)
    shm, rule_count, blob_size = info
    try:
        assert rule_count == 3
        assert blob_size == len("lążs a@".encode("utf-8"))
        assert isinstance(minimize_module._minimize_rule_blob, memoryview)
        assert minimize_module._rule_at(0) == "l"
        assert minimize_module._rule_at(1) == "ąż"
        assert minimize_module._rule_at(2) == "s a@"
        # Shared-memory-backed offsets and blob are views, not independent
        # per-rule byte/string arrays.
        assert minimize_module._minimize_rule_blob.obj is shm.buf.obj
    finally:
        minimize_module._release_rule_blob()


def test_signature_parse_limit_does_not_encode_the_complete_rule():
    import rulest.minimize as minimize_module

    class NoEncodeRule(str):
        def encode(self, *args, **kwargs):
            raise AssertionError("the complete rule should not be encoded for parse_limit")

    signature, kind = minimize_module._probe_chunk_signature_raw(
        NoEncodeRule("l"), ["ABC"], 0, 1
    )
    assert kind == minimize_module._SUPPORTED_KIND
    assert len(signature) == 16


def test_signature_record_sort_is_in_place_without_lexsort(monkeypatch):
    import numpy as np
    import rulest.minimize as minimize_module

    records = np.zeros(3, dtype=minimize_module._record_dtype(3))
    records["kind"] = [1, 0, 0]
    records["sig"] = [b"b" * 16, b"c" * 16, b"a" * 16]

    def no_lexsort(*args, **kwargs):
        raise AssertionError("in-place sort should not allocate a lexsort index array")

    monkeypatch.setattr(minimize_module.np, "lexsort", no_lexsort)
    minimize_module._sort_signature_records(records)
    keys = [(int(row["kind"]), bytes(row["sig"])) for row in records]
    assert keys == sorted(keys)


def test_low_memory_final_resolution_preserves_winner_and_unsupported_rules():
    import numpy as np
    import rulest.minimize as minimize_module

    rules = ["zz", "bb", "aa", "zeta", "alpha", "Q", "M"]
    counter = Counter({"zz": 5, "bb": 10, "aa": 10, "zeta": 7, "alpha": 7, "Q": 1, "M": 1})
    records = np.zeros(len(rules), dtype=minimize_module._record_dtype(len(rules)))
    records["idx"] = np.arange(len(rules), dtype=records.dtype["idx"])
    records["kind"] = [0, 0, 0, 0, 0, 1, 1]
    records["sig"] = [
        b"a" * 16, b"a" * 16, b"a" * 16,
        b"b" * 16, b"b" * 16,
        b"c" * 16, b"c" * 16,
    ]
    records["hits"] = [5, 10, 10, 7, 7, 1, 1]
    records["depth"] = [1, 2, 1, 1, 1, 1, 1]
    keep_mask = np.zeros(len(rules), dtype=np.bool_)

    assert minimize_module._resolve_final_collisions(
        records, len(records), rules, counter, keep_mask
    )
    assert [rules[i] for i in np.flatnonzero(keep_mask)] == ["aa", "alpha", "Q", "M"]


def test_minimizer_bypasses_the_large_process_local_rule_lru_cache():
    import rulest.minimize as minimize_module

    cached_applier = minimize_module._MINIMIZER_CACHED_RULE_APPLIER
    cached_applier.cache_clear()
    assert minimize_module._apply_compiled_chain(["l", "u"], "AbC") == "ABC"
    assert cached_applier.cache_info().currsize == 0

    # The stage drops entries left behind by earlier pipeline work, then stays
    # uncached during its bulk rule/probe loop.
    cached_applier("l", "AbC")
    assert cached_applier.cache_info().currsize == 1
    result = minimize_module.minimize_by_signature(Counter({"l": 1}), ["abc"])
    assert result == Counter({"l": 1})
    assert cached_applier.cache_info().currsize == 0

    # The standalone signature helper can still opt into the shared cache.
    minimize_module.compute_rule_signature_hash("l", ["AbC"])
    assert cached_applier.cache_info().currsize > 0
    cached_applier.cache_clear()


def test_minimizer_shared_rule_blob_is_attachable_from_spawn_worker():
    import multiprocessing as mp
    import rulest.minimize as minimize_module

    if "spawn" not in mp.get_all_start_methods():
        return

    info = minimize_module._build_rule_blob(["l", "u", "s a@"], shared=True)
    shm, rule_count, blob_size = info
    pool = None
    try:
        pool = mp.get_context("spawn").Pool(
            processes=1,
            initializer=minimize_module._minimize_worker_init,
            initargs=(['ABC'], shm.name, rule_count, blob_size),
        )
        result = pool.map(minimize_module._minimize_worker_initial, [(0, 3, 0, 1)])
        assert len(result[0][1]) == 16 * 3
        assert len(result[0][2]) == 3
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        minimize_module._release_rule_blob()
