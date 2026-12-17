from __future__ import annotations

import itertools


def _expand_manifest(manifest):
    atoms = manifest["atoms"]
    output = set()
    for descriptor_idx, depth in enumerate(manifest["descriptor_depths"]):
        first_slot = int(manifest["descriptor_slot_offsets"][descriptor_idx])
        choices = []
        for slot_idx in range(first_slot, first_slot + int(depth)):
            offset = int(manifest["slot_offsets"][slot_idx])
            count = int(manifest["slot_counts"][slot_idx])
            choices.append([
                atoms[int(manifest["choice_values"][offset + i])]
                for i in range(count)
            ])
        output.update(" ".join(row) for row in itertools.product(*choices))
    return output



def _expand_date_manifest(manifest, atoms):
    output = set()
    bracket_atoms = [atoms[int(index)] for index in manifest["bracket_ids"]]
    for i, mode_value in enumerate(manifest["descriptor_modes"]):
        mode = int(mode_value)
        date_start = int(manifest["descriptor_starts"][i])
        date_count = int(manifest["descriptor_counts"][i])
        date_length = int(manifest["descriptor_lengths"][i])
        prefix_count = int(manifest["descriptor_prefix_counts"][i])
        auxa_offset = int(manifest["descriptor_auxa_offsets"][i])
        auxa_count = int(manifest["descriptor_auxa_counts"][i])
        auxb_offset = int(manifest["descriptor_auxb_offsets"][i])
        auxb_count = int(manifest["descriptor_auxb_counts"][i])
        auxa = manifest["auxa_values"][auxa_offset:auxa_offset + auxa_count]
        auxb = manifest["auxb_values"][auxb_offset:auxb_offset + auxb_count]
        for date_offset in range(date_count):
            raw = manifest["date_chars"][(date_start + date_offset) * 8:(date_start + date_offset + 1) * 8]
            date = "".join(str(int(value)) for value in raw[:date_length])
            app = [f"${char}" for char in date]
            pre = [f"^{char}" for char in reversed(date)]
            for a_value in auxa:
                for b_value in auxb:
                    a = int(a_value)
                    b = int(b_value)
                    if mode == 0:
                        tokens = app
                    elif mode == 1:
                        tokens = pre
                    elif mode == 2:
                        tokens = [atoms[a]] + app
                    elif mode == 3:
                        tokens = [atoms[a]] + pre
                    elif mode == 4:
                        tokens = [bracket_atoms[(a >> j) & 1] for j in range(prefix_count)] + app
                    elif mode == 5:
                        tokens = [bracket_atoms[(a >> j) & 1] for j in range(prefix_count)] + pre
                    elif mode == 6:
                        tokens = app + [atoms[a]]
                    elif mode == 7:
                        tokens = [atoms[a]] + pre
                    elif mode == 8:
                        tokens = app + [atoms[a]]
                    elif mode == 9:
                        tokens = [atoms[a]] + pre
                    elif mode in (10, 11):
                        tokens = [atoms[a]] + app + [atoms[b]]
                    elif mode == 12:
                        tokens = [atoms[a], atoms[b]] + pre
                    else:
                        raise AssertionError(f"unknown date mode {mode}")
                    output.add(" ".join(tokens))
    return output

def test_stage_s_gpu_cartesian_manifest_matches_legacy_depth_2_and_3():
    from rulest.gpu_engine import GPUEngine
    from rulest.stage_s_gpu import (
        build_stage_s_gpu_manifest, build_stage_s_date_manifest,
        iter_stage_s_fixed_sequences,
    )
    from rulest.common import split_rule_chain

    engine = GPUEngine.__new__(GPUEngine)
    for max_depth in (2, 3, 4, 5):
        legacy = engine.build_numeric_seed_families(max_depth)
        expected = {
            " ".join(split_rule_chain(chain))
            for depth, chains in legacy.items() if depth >= 2
            for chain in chains
        }
        manifest = build_stage_s_gpu_manifest(max_depth)
        date_manifest = build_stage_s_date_manifest(max_depth, manifest["atom_index"])
        actual = _expand_manifest(manifest)
        actual.update(_expand_date_manifest(date_manifest, manifest["atoms"]))
        for batch in iter_stage_s_fixed_sequences(max_depth, manifest["atom_index"], batch_size=4096):
            for row in batch:
                indices = [int(value) for value in row if value >= 0]
                actual.add(" ".join(manifest["atoms"][index] for index in indices))
        assert actual == expected
        assert all(int(depth) >= 2 for depth in manifest["descriptor_depths"])


def test_stage_s_fixed_stream_is_bounded_and_shards_are_disjoint():
    from rulest.stage_s_gpu import build_stage_s_gpu_manifest, iter_stage_s_fixed_sequences

    seeds = ["l $1", "u ^2 $3", "l"]
    manifest = build_stage_s_gpu_manifest(3, seeds)
    atom_index = manifest["atom_index"]

    def collect(shard_index, shard_count):
        chains = []
        for batch in iter_stage_s_fixed_sequences(
            3, atom_index, seeds, batch_size=17,
            shard_index=shard_index, shard_count=shard_count,
        ):
            assert batch.shape[0] <= 17
            assert batch.shape[1] == 3
            for row in batch:
                ids = [int(value) for value in row if value >= 0]
                chains.append(" ".join(manifest["atoms"][index] for index in ids))
        return chains

    all_chains = collect(0, 1)
    shard0 = collect(0, 2)
    shard1 = collect(1, 2)
    assert set(shard0).isdisjoint(set(shard1))
    assert set(shard0) | set(shard1) == set(all_chains)
    assert "l" not in all_chains  # Stage 1 already covers depth-one rules.


def test_stage_s_date_manifest_keeps_q6_q7_sampling_and_depths_stable():
    from rulest.stage_s_gpu import build_stage_s_gpu_manifest, build_stage_s_date_manifest
    from rulest.common import SPECIAL_CHARS_CORE

    atom_manifest = build_stage_s_gpu_manifest(7)
    first = build_stage_s_date_manifest(7, atom_manifest["atom_index"])
    second = build_stage_s_date_manifest(7, atom_manifest["atom_index"])

    # Date sampling used to follow Python set iteration order. Stable sorted
    # sampling makes candidate ordinals identical on every GPU worker/process.
    assert first["date_chars"].tolist() == second["date_chars"].tolist()
    assert first["descriptor_prefix"].tolist() == second["descriptor_prefix"].tolist()

    modes = [int(value) for value in first["descriptor_modes"]]
    days = [f"{day:02d}" for day in range(1, 32)]
    months = [f"{month:02d}" for month in range(1, 13)]
    date4 = {day + month for day in days for month in months}
    date4.update(month + day for day in days for month in months)
    date4.update(str(year) for year in range(1960, 2031))
    ordered_date4 = sorted(date4)
    assert 10 in modes  # Q6: prefix-special + sampled date + suffix-special
    assert 11 in modes  # Q7: transform + sampled date + suffix-special
    assert 12 in modes  # Q7: transform + prefix-special + reversed date

    for index, mode in enumerate(modes):
        start = int(first["descriptor_prefix"][index])
        end = int(first["descriptor_prefix"][index + 1])
        date_count = int(first["descriptor_counts"][index])
        date_len = int(first["descriptor_lengths"][index])
        auxa_count = int(first["descriptor_auxa_counts"][index])
        auxb_count = int(first["descriptor_auxb_counts"][index])
        assert end - start == date_count * auxa_count * auxb_count
        if mode == 10:
            assert date_len == 4
            assert auxa_count == 5 and auxb_count == 5
            assert date_count == len(ordered_date4[::2])
            assert end - start == date_count * 5 * 5
        elif mode in (11, 12):
            assert date_len == 4
            assert date_count == len(ordered_date4[::3])
            assert auxa_count == 4
            assert auxb_count == len(SPECIAL_CHARS_CORE)
            assert end - start == date_count * 4 * len(SPECIAL_CHARS_CORE)


def test_stage_s_fixed_count_matches_streamed_rows_and_shard_totals():
    from rulest.stage_s_gpu import (
        build_stage_s_gpu_manifest, count_stage_s_fixed_sequences,
        iter_stage_s_fixed_sequences,
    )

    seeds = [
        "l $1", "u ^2 $3", "l", "not-a-rule",
        "c $4 $5", "r ^6",
    ]
    manifest = build_stage_s_gpu_manifest(4, seeds)
    atom_index = manifest["atom_index"]
    exact_total = count_stage_s_fixed_sequences(4, atom_index, seeds)

    streamed_total = sum(
        int(batch.shape[0])
        for batch in iter_stage_s_fixed_sequences(4, atom_index, seeds, batch_size=2_000)
    )
    assert exact_total == streamed_total

    shard_counts = []
    for shard_index in range(3):
        shard_counts.append(sum(
            int(batch.shape[0])
            for batch in iter_stage_s_fixed_sequences(
                4, atom_index, seeds, batch_size=2,
                shard_index=shard_index, shard_count=3,
            )
        ))
    assert sum(shard_counts) == exact_total
    assert shard_counts == [
        (exact_total - shard + 2) // 3 if shard < exact_total else 0
        for shard in range(3)
    ]
