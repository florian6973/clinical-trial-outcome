# Study annotations and supporting figures

These files come from
[`florian6973/clinical-trial-outcome`](https://github.com/florian6973/clinical-trial-outcome)
at commit `a81eb347e3e446dc58b6f36ca81dc2cd7479757c` and the supplementary Word
document in this repository.

## Annotation artifacts

| File | Records | Role |
|---|---:|---|
| `manual-ann-ner-fp.yaml` | 250 | Primary outcome-title structuring annotations (object, measure, specifier, time, unit, and range) |
| `manual-ann-ner-jb.yaml` | 108 | Second-annotator structuring records available at the pinned public commit |
| `group-ann-fp.csv` | 100 | First annotator's term-to-concept grouping labels, including the complete retrieval prompt and explanation |
| `group-ann-jb.csv` | 100 | Second annotator's labels for the same term-to-concept grouping examples |

The [title structuring code](../../legacy/original_2024/Outcome%20Structuring/ner/llm/annotations.py) specifies an 80/20 split with seed 0. The [grouping code](../../legacy/original_2024/Term%20to%20Concept%20Normalization/2_prepare_finetuning_data.py) specifies a 90/10 split with seed 42 on a separate input file. The two 100-row files cover the same 100 prompts. Neither file establishes the membership of a separate selector test.

## Figure artifacts

The nine historical images under `figures/` are preserved for provenance. For the revised registry evaluation use the [audit results](../../qwen_pipeline/revision/registry_agreement.csv).

## Integrity

`SHA256SUMS` records each file checksum. The annotations retain their original
CSV or YAML format; no labels were changed.
