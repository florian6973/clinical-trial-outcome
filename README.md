# Normalization of ClinicalTrials.gov Outcome Measures to Enable Comparative Effectiveness Research

James B. Baker, Florent Pollet, Poonnakarn Panjasriprakarn and Chunhua Weng

## Manuscript analysis

Use the [final registry replay](final_replay/) for the study results. It includes 467,903 trial–title pairs, 22 outcome categories and a separate unresolved group. The [interactive dashboard](https://trial-trends.replit.app/?view=results) displays the disease and phase comparisons.

Run `python3 final_replay/verify.py` to verify the final counts. The [frozen source revision](https://github.com/florian6973/clinical-trial-outcome/tree/b159ffbedb4a7d55103267c4b9d63ac697e74eb8) documents the sampling data and development work.

## Archived source materials

The following directories preserve source labels, annotations and historical configurations. Their outcome labels and category counts differ from the final analysis.

- [`qwen_pipeline/`](qwen_pipeline/) contains the archived normalization
  pipeline and evaluation code.
- [`publication_data/`](publication_data/) contains the public study data,
  annotations, and descriptive analyses.
- [`docs/REPRODUCIBILITY_STATUS.md`](docs/REPRODUCIBILITY_STATUS.md) summarizes
  the available study materials.
- The interactive companion is maintained in the
  [Clinical Trial Outcome Atlas](https://github.com/jamesbbaker/ClinicalTrialOutcomeTrends)
  repository.

## Archived workflow

1. Structure each free-text outcome title into its main object and modifiers.
2. Retrieve approved outcome groups or SNOMED CT concepts with NV-Embed-v2 and
   FAISS.
3. Process each category in turn. Qwen selects a match or proposes a new outcome
   group when no approved group fits.
4. Review proposed groups before adding them to later passes. Then map outcomes
   to 21 categories, group conditions into disease areas, and join the labels to
   trial dates and phases.

## Validate the checked-in artifacts

Run these checks from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=qwen_pipeline/src \
python3 -m qwen_pipeline.cli validate-config

PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=qwen_pipeline/src \
python3 -m qwen_pipeline.cli experiments

PYTHONDONTWRITEBYTECODE=1 \
python3 -m unittest discover -s qwen_pipeline/tests -v

PYTHONDONTWRITEBYTECODE=1 \
python3 publication_data/validate_publication_data.py --deep

PYTHONDONTWRITEBYTECODE=1 \
python3 publication_data/validate_outcome_release.py --deep

PYTHONDONTWRITEBYTECODE=1 \
python3 -m unittest discover -s publication_data/tests -v
```

Qwen commands that use a GPU or write files require `--execute`. See
[`qwen_pipeline/README.md`](qwen_pipeline/README.md) for source preparation and
licensing requirements.

## Data and license

The publication release contains study identifiers, raw outcome titles,
project disease labels, analysis categories, and aggregate counts. See
[`publication_data/LICENSE_AND_PROVENANCE.md`](publication_data/LICENSE_AND_PROVENANCE.md).
Code is available under the MIT License. Data and third-party
terminology remain subject to their source licenses.
