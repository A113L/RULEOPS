from __future__ import annotations


def test_stage2_candidate_validation_returns_compact_metadata_in_source_order():
    from rulest.validation_workers import validate_stage2_candidates

    atomic = ["l", "u", "A0/xy/", "bad-op", "x01"]
    seeds = ["r u", "l A0/xy/", "x01 $1", "l u"]

    serial = validate_stage2_candidates(
        atomic, seeds, exclude_aggressive_truncation=True,
        workers=1, parallel_threshold=10_000,
    )
    parallel = validate_stage2_candidates(
        atomic, seeds, exclude_aggressive_truncation=True,
        workers=2, parallel_threshold=1,
    )

    serial_rows = (list(serial[0]), bytes(serial[1]), bytes(serial[2]))
    parallel_rows = (list(parallel[0]), bytes(parallel[1]), bytes(parallel[2]))
    assert parallel_rows == serial_rows

    indices, costs, a_flags = parallel_rows
    assert indices == [0, 1, 2, 5, 6, 8]
    assert costs == bytes([1, 1, 2, 2, 3, 2])
    assert a_flags == bytes([0, 0, 1, 0, 1, 0])


def test_stage2_validation_combined_sequence_has_indexing_without_copying():
    from rulest.validation_workers import _ConcatSequence

    first = ["l", "u"]
    second = ["r u", "l u"]
    combined = _ConcatSequence(first, second)

    assert len(combined) == 4
    assert list(combined) == ["l", "u", "r u", "l u"]
    assert [combined[index] for index in range(len(combined))] == list(combined)
    assert combined[-1] == "l u"
