# Comparison: RULEOPS, RuleOptimizer-CUDA, and greedy.py

> **Provenance of this measurement.**  
> The quantitative results and experimental setup described below are taken from  
> *Zaawansowane techniki łamania skrótów* (Advanced Hash Cracking Techniques),  
> Waffle / Cynosure Prime, December 2026, §21.4 “Porównanie z RULEOPS” (Comparison with RULEOPS),  
> pages 170–171, including Figure 108.  
> The experiment used the same rule pool, the same base wordlist, and the same held-out plaintext sample  
> for all three tools. This document restates that published comparison in English for the RULEOPS  
> documentation set; it does not re-run the experiment.

## Scope

This note compares three tools that perform **greedy / CELF-style selection** over a fixed pool of Hashcat rules:

| Tool | Author / origin | Role in the experiment |
|------|-----------------|------------------------|
| **RULEOPS** (Rule Ranker / CELF path) | A1131 (this project) | Ranking + exact marginal-gain selection; may emit identity rules (`:` / `l`) |
| **RuleOptimizer-CUDA** | Vavaldi (HashMob) | Score existing rules, then greedy/CELF-style optimize |
| **chef/greedy.py** | Accompanying script from the book | Classic greedy set-cover on a `procrule -l` log; counts bare base words before ranking |

All three implement the same high-level idea: repeatedly pick the rule that adds the most *new* cracked plaintexts given the rules already chosen, until no rule adds anything further.

## Experimental setup (from the book)

- **Rule pool:** 756 rules from `broad.rule`
- **Base words:** `words.dic`
- **Training targets:** first half of “service 1” (see book §5.12)
- **Evaluation:** held-out half of service 1, and a second service (service 2)
- **Runtime:** each tool finished selection in under one minute on the described hardware
- **Metric:** number of accounts solved when the ordered rule file is applied (including bare base words)

## Selection outcomes on the training half

| Tool | Rules retained | Notes |
|------|----------------|-------|
| RuleOptimizer-CUDA | 366 | — |
| RULEOPS | 366 | Prepends `:` (identity) before the ranked list |
| greedy.py | 365 | Counts bare base words as already solved before ranking starts |

The two GPU tools kept **almost the same rules in almost the same order**:

- The first ten rules were identical.
- The full lists differed in only **two** of the 366 positions.
- Example divergence: RuleOptimizer-CUDA kept `sa@ so0 $5 $1`; RULEOPS kept `$5 $1`.  
  Each of those two rules added a single password; on a base word that already lacked the relevant characters they produced the same candidate.

## Held-out results (Figure 108 in the book)

### Service 1 — held-out half (≈ 5 000 accounts scale)

| Selector | Accounts solved (incl. bare words) |
|----------|------------------------------------|
| greedy.py | **4 364** |
| RULEOPS | 4 362 |
| RuleOptimizer-CUDA | 4 362 |

### Service 2

All three selectors solved **1 754** accounts.

### Early ranking behaviour (first ~10 rules)

After the first ten lines of each ordered file:

| Selector | Solved (service 1 held-out) |
|----------|-----------------------------|
| greedy.py | 2 251 |
| RuleOptimizer-CUDA | 2 185 |
| RULEOPS | 2 116 |

**Why the early gap?**  
RuleOptimizer-CUDA and RULEOPS spend their first lines on identity-style rules (`l`, and in RULEOPS also `:`).  
`greedy.py` had already credited the bare base words before ranking began, so its cumulative curve starts higher.  
After those initial lines the three curves **coincide**.

## Interpretation

1. **On this particular pool and sample the three selectors are essentially equivalent.**  
   Final held-out recovery differs by at most a handful of accounts; rule order after the identity prefix is nearly identical.

2. **Differences are mostly bookkeeping, not algorithm.**  
   - Whether bare words / identity rules are counted up-front (`greedy.py`) or emitted as explicit rules (RULEOPS / RuleOptimizer-CUDA).  
   - Tiny rule-equivalence choices (`sa@ so0 $5 $1` vs `$5 $1`).

3. **What the experiment does *not* claim**  
   - It does not measure generation quality (RULEOPS can *create* candidate rules; the other two only reorder an existing pool).  
   - It does not measure wall-clock time or VRAM on large (tens of millions of rules / targets) workloads.  
   - It is a single fixed pool (`broad.rule`) and two services; results may differ on other distributions or much larger rule sets.

4. **Practical takeaway for RULEOPS users**  
   When the input is an already-generated rule file of moderate size, RULEOPS Rule Ranker / CELF, RuleOptimizer-CUDA, and a correct greedy implementation produce interchangeable ordered subsets.  
   RULEOPS’s additional value lies upstream (RULEST generation, Token-Strip, A-string families, Concentrator behavioural deduplication, web UI, multi-GPU OpenCL path) and in exact GPU marginal-gain scoring at larger scale.

## Related RULEOPS documentation

- [Rule Ranker CELF internals](CELF_RANKER.md)
- [RULEST CELF](RULEST_CELF.md)
- [Ruleset quality benchmark](RULESET_QUALITY_BENCHMARK.md)
- [User guide — CLI + UI](../guides/USER_GUIDE.md)

## References

- Waffle, *Zaawansowane techniki łamania skrótów*, Cynosure Prime, December 2026, §21.4 and Figure 108.  
- RuleOptimizer-CUDA: <https://github.com/0xVavaldi/RuleOptimizer-CUDA-hashcat>  
- HashMob public rulesets produced with RuleOptimizer-CUDA (discussed in the same chapter).  
- RULEOPS source and engineering notes in this repository.
