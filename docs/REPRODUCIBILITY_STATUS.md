# Reproducibility materials

This repository links the JAMIA manuscript, publication data, and Qwen
implementation.

## Study materials

| Component | Included material |
|---|---|
| Study cohort | Release manifests and validation code for 73,427 trials with posted results |
| Outcome data | A 467,903-row outcome extract with release manifests and validation code |
| Disease mapping | Public disease labels, 24 disease areas, aggregate counts, and terminology licensing notes |
| Outcome structuring | Prompts, schemas, code, and 250 primary annotations |
| Term grouping | Two independently completed 100-row annotation files |
| Outcome normalization | NV-Embed-v2 retrieval, Qwen2.5 LoRA training and inference code, configuration, and evaluation code |
| Model comparison | Unexecuted example of a six-checkpoint experiment matrix and learning-curve sizes of 0, 50, 100, 150, and 200 examples |
| Descriptive analyses | Outcome complexity, error examples, category ranking, disease-area crosswalk, figures, and checksums |

## What the records establish

Qwen2.5-32B-Instruct was the final outcome concept selector. The [legacy scripts](../legacy/original_2024/Term%20to%20Concept%20Normalization) specify LoRA rank 8, alpha 32, dropout 0.1, AdamW at 0.00001, three epochs and a combined 512-token limit. The validation script loads an adapter and uses the validation file monitored during training. The batch script names the base checkpoint without explicitly loading an adapter. The production adapter, training membership and any separate test predictions remain unverified. The configuration in this repository cannot establish test independence or the effect of fine-tuning.

The 250 title annotations and the 100 paired grouping prompts cover different tasks. The [registry audit](../qwen_pipeline/revision/paired_review.md) uses archived outputs. The historical study categorization reference covers 441 rows from 300 studies and does not measure individual SNOMED CT identifier accuracy. The condition code names US release files dated September 2024. The production terminology edition and index remain unverified.

## Validation

Run these commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 \
  publication_data/validate_publication_data.py --deep

PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s publication_data/tests -v

PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=qwen_pipeline/src \
python3 -m qwen_pipeline.cli validate-config

PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=qwen_pipeline/src \
python3 -m qwen_pipeline.cli experiments
```

Full Qwen execution requires the reviewed task data, reference vocabularies,
model access, and licensed terminology where applicable.
