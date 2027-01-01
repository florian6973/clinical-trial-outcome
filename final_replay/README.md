# Final registry analysis

The December 2025 AACT snapshot yielded 73,427 trials with posted results. Each trial contributed once per distinct outcome title. We used Qwen responses, a fixed 139-entry retrieval index and clinical rules. The category used a provisional name. We selected the final name from eight saved 32B responses and source wording without changing the category.

## Reproduce the counts

Run `python3 final_replay/verify.py` from the repository root with Python 3.11 or later. No model, account or GPU is required.

- [Outcome records](outcomes.jsonl.gz) contains one JSON array per line in this order — ClinicalTrials.gov ID, raw title, selected name, category. Each ID and title matches the [public source extract](../publication_data/release/linked_outcome_records.csv.gz). Use this file for final predictions. Unclear combines 1,182 empty and 244 unresolved responses.
- [Registry counts](registry.csv) supports Tables 2–3 and Figures 3–4 together with the outcome file. The primary denominator is trials in each group. For title composition, divide pairs by total pairs within that group. Disease areas overlap. A trial can report more than one category. The 1,426 unresolved pairs remain in the denominators.
- [Phase strata](strata.csv) separates oncology from other trials. [Co-reporting](oncology.csv) uses oncology trials reporting survival or time to an event as the denominator. The either column counts trials with symptoms or pain, quality of life or a patient-reported outcome once, even when both categories occur.
- [Development results](development.csv) summarize agreement with consensus on the same 150 outcomes used to refine the rules. Intervals do not capture rule selection. The 50 joint examples are excluded. These data do not estimate independent performance.

## Name comparison

For Table 2A, ignore case, repeated spaces and hyphens or dashes between letters as implemented in verify.py. The 259,875 distinct strings form 233,199 groups. Of these, 194,885 occur once. The 100 most frequent groups cover 74,215 pairs. The explorer ranks the 500 names used in the most distinct trials, which can produce a different order.

The frozen [selection and comparison rules](general.py) use select for prepared responses and standard with broad=False on the comparison keys from [rules.py](rules.py) and [base.py](base.py). These scoring keys do not determine name frequency. For example, a difference between a lesion count and percentage reduction remains meaningful. Always check definitions, timing and denominators before pooling.

The source digest for the uncompressed internal replay is `ab3fdcfbd3812a56e850684c011b554a8a1106c6c04320cd1bbafae56412d3b8`. The [export](export.py) omits internal identifiers, rule diagnostics and scoring keys. Public digests are in [SHA256SUMS](SHA256SUMS). The release permits count verification. Regenerating model outputs, scoring individual ratings or rebuilding disease linkage requires additional inputs. No private annotations or licensed terminology identifiers are included. See [source attribution](../publication_data/LICENSE_AND_PROVENANCE.md).

[Live comparisons](https://trial-trends.replit.app/?view=results) · [Dashboard source at release](https://github.com/jamesbbaker/ClinicalTrialOutcomeTrends/tree/8511982be1138cf61481779a51deb296ef46dc9e)
