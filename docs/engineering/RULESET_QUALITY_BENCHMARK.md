# RULEOPS Ruleset Quality Benchmark

> [← Documentation index](../README.md)

**Benchmark date:** 2026-11-25  
**Report refreshed:** 2026-12-09  
**Benchmark data:** [Google Sheets benchmark table](https://docs.google.com/spreadsheets/d/1ctT9o-hdMaJMe9ZM7e6t9x0uDmGphvOixe0FHnHGCEI/edit?gid=1513384572#gid=1513384572)  
**Repository reference:** [A113L/hashcat-rules-comparison at `cc99ee6`](https://github.com/A113L/hashcat-rules-comparison/commit/cc99ee6a69b767b0991ebdb17ba8b3870bfbbb72)  
**Analysis prepared with:** **OpenAI GPT-6**.

## Executive summary

This report compares the 500 ruleset rows in the supplied benchmark export. RULEOPS membership is determined exclusively by the `is_ruleops` field; the `tool_method` field supplies the category labels used for the family analysis. The current snapshot contains **185 RULEOPS rows** and **315 non-RULEOPS rows**, with no duplicate filenames. The current export includes nine Recondite rulesets marked as RULEOPS and attributed to Concentrator, debugged against the approximately 70-million-entry MD5 hash corpus.

The report evaluates recovered percentage, ruleset size, the reported `speed` field, and `ratio_coverage_per_1k_rules`. It compares benchmark outcomes, not RULEOPS application runtime, ruleset-generation time, or a controlled GPU-throughput benchmark.

| Metric | RULEOPS (`is_ruleops=TRUE`) | Other (`FALSE`) |
|---|---:|---:|
| Benchmark rows | **185** | 315 |
| Unique rule names | 185 | 315 |
| Median recovered | **30.42%** | 13.73% |
| Mean recovered | **28.34%** | 17.77% |
| Median ruleset size | 38,292 | 10,413 |
| Median reported speed* | 8,641.00 | 3,885.00 |
| Median coverage-per-1k-rules ratio | 0.7359 | 0.8217 |

The RULEOPS cohort has a higher median recovery in **all eight ruleset-size buckets**. Its largest median recovery advantages are in the 75k–200k bucket (+13.72 percentage points), the 15k–30k bucket (+11.37 pp), and the ≥800k bucket (+8.70 pp). The overall coverage-per-1k-rules median is lower for RULEOPS because the two cohorts have different ruleset-size distributions; within each of the eight size buckets, the RULEOPS median ratio is higher.

\* The source export labels this field `speed` but does not state its unit. It is reported as supplied and should not be treated as a hardware-normalized performance measurement.

## 1. Scope, source and attribution

The numeric analysis uses the 500-row benchmark table linked above. The same benchmark data is also stored in the repository's `benchmarks/` directory. The supplied nomenclature CSV is used as the interpretation guide for the `tool_method` categories.

The export contains these fields: `filename`, `coverage_percent`, `rule_count`, `speed`, `ratio_coverage_per_1k_rules`, `is_ruleops`, `rank_overall`, and `tool_method`. It contains ranks 1–500 and 500 distinct filenames.

**Attribution rules:**

- `is_ruleops=TRUE` is the authoritative RULEOPS membership key.
- `is_ruleops=FALSE` means non-RULEOPS for this comparison, even if a filename resembles a RULEOPS family.
- The final `tool_method` column supplies the category label. Filename patterns are supporting clues only and do not override either field.
- No additional provenance is inferred from a filename alone.

The current CSV marks all nine Recondite entries as `TRUE` and assigns them the category **“Concentrator; debugged against ~70M MD5 hash corpus.”** They are therefore included in the RULEOPS cohort and Concentrator family, rather than in the external comparison group. Other Concentrator labels are retained as separate method descriptions in the source; the family roll-up combines them for the broader Concentrator comparison.

The Sapphire-prefixed entries are also not all assigned to the same method. Seven rows carry the `Concentrator - sapphire_* family` label, `sapphire_v2.rule` is labelled as a Ranker (CELF) exception, and `sapphire.optimized.rule` is labelled as an early exhaustive-rank RULEOPS ruleset. All nine are marked RULEOPS in this export.

## 2. Recovery at comparable ruleset sizes

Rows are grouped by `rule_count`. Values are medians within each size bucket, not paired tests of files. Bucket boundaries are lower-inclusive and upper-exclusive, except for the first and final buckets.

| Ruleset size | RULEOPS n | Other n | RULEOPS median recovery | Other median recovery | Difference | RULEOPS median ratio | Other median ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| <1.5k | 32 | 117 | **6.31%** | 3.67% | **+2.64 pp** | 34.0200 | 25.6117 |
| 1.5k–5k | 10 | 12 | **15.45%** | 13.65% | **+1.80 pp** | 9.1970 | 3.4430 |
| 5k–15k | 25 | 36 | **21.49%** | 20.68% | **+0.81 pp** | 2.5277 | 2.3407 |
| 15k–30k | 23 | 14 | **29.59%** | 18.22% | **+11.37 pp** | 1.1836 | 0.8239 |
| 30k–75k | 28 | 41 | **33.33%** | 29.02% | **+4.31 pp** | 0.6694 | 0.5776 |
| 75k–200k | 28 | 35 | **39.32%** | 25.60% | **+13.72 pp** | 0.2603 | 0.2010 |
| 200k–800k | 34 | 40 | **41.77%** | 39.70% | **+2.07 pp** | 0.1426 | 0.1037 |
| ≥800k | 5 | 20 | **51.55%** | 42.86% | **+8.70 pp** | 0.0293 | 0.0289 |

![Median recovery by ruleset size](../assets/ruleset-benchmark-recovery-by-size.png)

[Open full-size recovery chart](../assets/ruleset-benchmark-recovery-by-size.png)

![Median coverage-per-1k-rules ratio by ruleset size](../assets/ruleset-benchmark-efficiency-by-size.png)

[Open full-size coverage-per-1k-rules chart](../assets/ruleset-benchmark-efficiency-by-size.png)

The direction is consistent across all eight buckets: the RULEOPS cohort has the higher median recovery in each. The median `ratio_coverage_per_1k_rules` is also higher for RULEOPS within every bucket, even though its overall median is lower. This reflects the different ruleset-size distributions in the two cohorts. The ≥800k result uses only five RULEOPS rows, so it is more sensitive to individual entries than the larger buckets.

## 3. Strongest RULEOPS-associated rulesets

The following are the 12 highest-recovery entries among rows marked `is_ruleops=TRUE`, ordered by recovered percentage.

| Ruleset | Recovered | Rules count | Overall rank | `tool_method` category |
|---|---:|---:|---:|---|
| `A1131.3M.rule` | **53.97%** | 3,207,290 | 4 | Concentrator; extracted by top N; without debugging |
| `sapphire_v1.rule` | **52.06%** | 1,270,145 | 5 | Concentrator - sapphire_* family |
| `sapphire_v4.rule` | **51.55%** | 1,760,303 | 8 | Concentrator - sapphire_* family |
| `a1131_750K.rule` | **49.70%** | 750,001 | 10 | Ranker (CELF) - a1131_* family |
| `sapphire_v3.minimized.rule` | **49.69%** | 742,903 | 11 | Concentrator - sapphire_* family |
| `a1131_10_740k_r2.rule` | **49.56%** | 747,502 | 13 | Concentrator; minimum-occurrence filtering |
| `a1131_500K.rule` | **47.95%** | 499,980 | 16 | Ranker (CELF) - a1131_* family |
| `recondite_full.rule` | **46.56%** | 517,344 | 20 | Concentrator; debugged against ~70M MD5 hash corpus |
| `rulest_large_th2.500000.rule` | **45.12%** | 500,001 | 23 | RULEST (mainly CELF-selected) |
| `rulest_rules_strip_1p7m.rule` | **44.65%** | 1,743,241 | 27 | Older RULEST extraction pipeline (frequency-sorted) |
| `concentrator_MT_250000.rule` | **44.59%** | 250,000 | 28 | Concentrator (MT); debugged against ~70M MD5 hash corpus |
| `rulest_large.rule` | **44.54%** | 499,996 | 29 | RULEST (mainly CELF-selected) |

![Top 12 RULEOPS-associated rulesets by recovery](../assets/ruleset-benchmark-top-ruleops.png)

[Open full-size top RULEOPS chart](../assets/ruleset-benchmark-top-ruleops.png)

The three highest-recovery rows marked non-RULEOPS are `Fordyv4a.rule` (56.94%, 4,003,430 rules), `Fordyv4b.rule` (56.28%, 6,901,692 rules), and `Fordyv3-2Mil.rule` (54.53%, 1,999,904 rules). They remain above the highest individual RULEOPS-associated result, `A1131.3M.rule` (53.97%).

## 4. Results by RULEOPS tool family

This summary groups the exact `tool_method` labels into broader families. The `is_ruleops` flag was applied before grouping. Family medians are descriptive and should be read with their sample sizes.

| Family | Rows | Median recovery | Mean recovery | Median rules count | Median reported speed* | Median ratio |
|---|---:|---:|---:|---:|---:|---:|
| RULEST (all labelled RULEST variants) | 90 | **30.20%** | 28.10% | 39,747.5 | 6,783.74 | 0.6882 |
| Ranker / CELF | 36 | 24.34% | 23.65% | 17,500.5 | 8,474.17 | 1.7014 |
| Ranker (exhaustive rank; early RULEOPS) | 7 | 31.08% | 32.05% | 62,618 | 17,584.67 | 0.5548 |
| Concentrator, excluding Sapphire | 32 | **29.77%** | 28.09% | 30,199.5 | 13,316.00 | 1.0992 |
| Sapphire (Concentrator category) | 7 | **40.15%** | 37.70% | 100,000 | 8,641.00 | 0.4015 |
| RULEOPS direct generation & selection | 8 | **41.61%** | 41.20% | 285,438 | 9,307.50 | 0.1450 |
| Rulestripper | 3 | 40.00% | 38.51% | 571,767 | 2,196.92 | 0.0719 |
| Aether | 2 | 15.72% | 15.72% | 5,467 | 17,325.00 | 7.0768 |

The non-Sapphire Concentrator group now contains **32 rows**, including all nine Recondite entries. Adding the seven rows explicitly labelled `Concentrator - sapphire_* family` gives **39 Concentrator-derived rows**, with a median recovery of **31.82%** and a mean of **29.81%**. The `sapphire_v2` and `sapphire.optimized` entries are excluded from that total because the source category column assigns them to Ranker (CELF) and early exhaustive rank, respectively.

RULEST is the largest family group (90 rows). Rulestripper and Aether have only three and two rows respectively; their family medians should not be treated as conclusive tool rankings.

![Median recovery by RULEOPS tool family](../assets/ruleset-benchmark-ruleops-families.png)

[Open full-size family chart](../assets/ruleset-benchmark-ruleops-families.png)

\* The unit for `speed` is not specified in the benchmark export.

## 5. Recondite rulesets

The current export contains **nine Recondite rulesets**. Every one is marked `is_ruleops=TRUE` and carries the `Concentrator; debugged against ~70M MD5 hash corpus` method label. Their coverage ranges from **3.30% to 46.56%** as ruleset size ranges from 22 to 517,344 rules.

| Recondite ruleset | Recovered | Rules count | Reported speed* | Coverage-per-1k-rules ratio | Overall rank |
|---|---:|---:|---:|---:|---:|
| `recondite_full.rule` | **46.56%** | 517,344 | 3,374.99 | 0.0900 | 20 |
| `recondite_161763.rule` | **42.51%** | 161,763 | 9,810.31 | 0.2628 | 43 |
| `recondite_86657.rule` | **38.42%** | 86,657 | 16,613.09 | 0.4434 | 107 |
| `recondite_35399.rule` | **32.76%** | 35,399 | 27,825.30 | 0.9255 | 153 |
| `recondite_18992.rule` | **27.43%** | 18,992 | 30,334.00 | 1.4443 | 206 |
| `recondite_3455.rule` | **20.15%** | 3,455 | 21,488.00 | 5.8321 | 264 |
| `recondite_675.rule` | **12.70%** | 675 | 13,837.00 | 18.7852 | 315 |
| `recondite_75.rule` | **5.47%** | 75 | 5,649.00 | 68.0000 | 387 |
| `recondite_22.rule` | **3.30%** | 22 | 2,962.00 | 145.9091 | 419 |

Across these nine entries, median recovery is **27.43%** and mean recovery is **25.48%**. The median ruleset size is 18,992, median reported speed is 13,837, and median coverage-per-1k-rules ratio is 1.4443. These figures describe the Recondite entries as a group; they do not establish that ruleset size alone caused the coverage differences. The reported `speed` unit is unspecified.

![Recondite rulesets by recovered percentage](../assets/ruleset-benchmark-recondite.png)

[Open full-size Recondite chart](../assets/ruleset-benchmark-recondite.png)

## 6. Sapphire-prefixed results

There are nine Sapphire-prefixed rows in the benchmark. Collectively, they have a median recovery of **40.15%** and a mean of **38.21%**. The category column does not classify all nine as Concentrator output: seven are in the Sapphire Concentrator family, one is a Ranker (CELF) exception, and one is an early exhaustive-rank RULEOPS entry.

| Sapphire ruleset | Recovered | Rules count | Reported speed* | Ratio | Source category |
|---|---:|---:|---:|---:|---|
| `sapphire_v1.rule` | 52.06% | 1,270,145 | 1,502.40 | 0.0410 | Concentrator - sapphire_* family |
| `sapphire_v4.rule` | 51.55% | 1,760,303 | 1,066.84 | 0.0293 | Concentrator - sapphire_* family |
| `sapphire_v3.minimized.rule` | 49.69% | 742,903 | 2,192.21 | 0.0669 | Concentrator - sapphire_* family |
| `sapphire_v2.rule` | 43.98% | 250,001 | 5,854.54 | 0.1759 | Ranker (CELF) - sapphire_v2 exception |
| `sapphire_large.rule` | 40.15% | 100,000 | 16,398.55 | 0.4015 | Concentrator - sapphire_* family |
| `sapphire_medium.rule` | 36.14% | 50,000 | 30,294.12 | 0.7228 | Concentrator - sapphire_* family |
| `sapphire.optimized.rule` | 35.99% | 64,870 | 17,584.67 | 0.5548 | Ranker (exhaustive rank) (early RULEOPS ruleset) |
| `sapphire_small.rule` | 25.50% | 10,000 | 28,257.00 | 2.5500 | Concentrator - sapphire_* family |
| `sapphire_tiny.rule` | 8.80% | 250 | 8,641.00 | 34.4000 | Concentrator - sapphire_* family |

\* The unit for `speed` is not specified in the benchmark export.

## 7. Coverage-per-1k-rules ratio and reported speed

The benchmark export supplies `ratio_coverage_per_1k_rules`. This is a coverage-per-rule measure, not wall-clock runtime or GPU throughput. Its overall median is 0.7359 for RULEOPS and 0.8217 for the other cohort. The size-stratified table in Section 2 shows that the RULEOPS median ratio is higher in every size bucket. The difference between the overall and stratified comparisons is consistent with the cohorts having different ruleset-size distributions.

The median reported `speed` field is 8,641.00 for RULEOPS and 3,885.00 for the other cohort. Do not interpret that difference as a controlled speed advantage. The CSV does not specify the speed unit, and the benchmark notes identify an RTX 3060 Ti while also noting that Hashcat versions may differ. Version and configuration differences can affect reported speed.

## 8. Benchmark data and execution notes

The supplied benchmark notes describe a shared MD5 target hashlist used for the comparison. They describe wordlist-derived entries filtered and converted to MD5 for the A1131-string workflow, and identify `hashmob.medium.found` as the wordlist source. The notes also mention **111450**, but do not make clear whether that figure is the number of hash values, filtered words, or another parameter; it is therefore not treated here as a verified cardinality. The same target hashlist is described as having been used for the compared rulesets.

The stated GPU is an **NVIDIA RTX 3060 Ti**. Hashcat versions may differ between runs. Consequently, the `speed` column should be treated as reported contextual data only; it is not sufficient to establish a controlled, hardware-normalized speed comparison. This report does not compare RULEOPS application runtime, GPU kernel speed under a fixed software stack, or ruleset-generation duration.

## 9. Interpretation

The supplied benchmark table supports the following conclusions:

1. **RULEOPS-associated rows have higher median recovery in all eight size buckets.** The direction is consistent across the full size-stratified comparison.
2. **The largest recovery gaps are in the 75k–200k and 15k–30k buckets.** Their median differences are +13.72 pp and +11.37 pp respectively.
3. **The Recondite entries are part of the RULEOPS Concentrator cohort in this export.** All nine are marked `is_ruleops=TRUE`; `recondite_full.rule` reaches 46.56% recovery and overall rank 20.
4. **The overall cohorts have different size distributions.** RULEOPS has a larger median ruleset size (38,292 versus 10,413), so overall medians should not replace the size-stratified comparison.
5. **The highest individual results still belong to non-RULEOPS rows.** The three highest external results are above the highest RULEOPS-associated row, although their ruleset sizes are also large.
6. **Attribution must follow the boolean field and category column.** In particular, Recondite entries are included because the current CSV explicitly marks them as RULEOPS; the Sapphire rows retain their individual category exceptions.
7. **Family rankings require sample-size context.** RULEST has 90 rows, while Aether has two and Rulestripper has three.
8. **Reported speed is not a controlled performance result.** The speed unit is absent, and the benchmark notes warn that Hashcat versions may differ.

## 10. Limitations and reproducibility

- This is an analysis of the supplied benchmark export and its associated notes, not a newly executed Hashcat campaign.
- All 500 rows in the current export are retained. The export has 500 unique filenames and ranks 1–500; no duplicate filename rows were found.
- `is_ruleops` is authoritative for cohort membership. The `tool_method` column is authoritative for the family labels used here. A filename pattern alone is not sufficient evidence for attribution.
- All nine Recondite rows are classified as RULEOPS in the current CSV. Their method is explicitly recorded as Concentrator output debugged against an approximately 70-million-entry MD5 hash corpus.
- The shared MD5 hashlist and `hashmob.medium.found` wordlist are described in the supplied run notes. The role of the note’s `111450` figure is ambiguous, and the exact filtering/conversion commands and complete target-hash manifest are not included in the exported table.
- The export does not specify the unit for `speed`. The run notes identify an RTX 3060 Ti but warn that Hashcat versions may differ; no per-row software version, command line, run duration, repeat count, or normalized throughput data is supplied.
- Median comparisons within size buckets are descriptive, not paired tests. The ≥800k bucket contains only five RULEOPS rows.
- The `ratio_coverage_per_1k_rules` field is a coverage-per-rule measure. It must not be presented as elapsed time, GPU throughput, or RULEOPS application performance.
- The five benchmark charts in `docs/assets/` were regenerated from the current 500-row export, including the nine Recondite entries and current `is_ruleops` / `tool_method` attribution. The ratio chart uses a logarithmic vertical axis because the values span several orders of magnitude.

### Source files

- [Google Sheets benchmark table](https://docs.google.com/spreadsheets/d/1ctT9o-hdMaJMe9ZM7e6t9x0uDmGphvOixe0FHnHGCEI/edit?gid=1513384572#gid=1513384572)
- Repository archive: `benchmarks/` (same benchmark data is stored in the repository)
- [Benchmark README at the referenced commit](https://github.com/A113L/hashcat-rules-comparison/blob/cc99ee6a69b767b0991ebdb17ba8b3870bfbbb72/README.md)
- [RULEOPS rules catalog at the referenced commit](https://github.com/A113L/hashcat-rules-comparison/blob/cc99ee6a69b767b0991ebdb17ba8b3870bfbbb72/RULEOPS_RULES.md)
- [Referenced source commit](https://github.com/A113L/hashcat-rules-comparison/commit/cc99ee6a69b767b0991ebdb17ba8b3870bfbbb72)
- [Regenerated chart summary CSV](../assets/ruleset-benchmark-summary.csv)
- [Regenerated benchmark chart assets](https://github.com/A113L/RULEOPS/tree/main/docs/assets) — local bundle includes the refreshed images; it has not been pushed to GitHub.

---

**Prepared by OpenAI GPT-6**
