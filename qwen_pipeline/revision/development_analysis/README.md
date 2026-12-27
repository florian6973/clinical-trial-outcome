# JAMIA development comparisons

Run python3 figure.py from this directory with matplotlib installed to regenerate Figure 2 from Comparison.csv and verification/summary.csv. The PNG and PDF use identical aggregate data. Private/check.png is a preview when running locally. The archive and the later experiments use different workflows. Only registry results use the historical assignments. All outcome model comparisons use the original 150 development cases.

## Reproduction with restricted inputs

Run python3 metrics.py /path/to/study from this directory. This requires the author's study tree, including OptionA/Private/data.csv (one record per case, with case, reference, category and frozen), Evaluation/{predictions,extended,choices,retrieval}.json and CategoryStudy prompt and output files. The script verifies IDs and matched user messages, applies the two category aliases and calculates Wilson intervals and macro F1. The vote uses the order reported in C9. Use score.py with a private directory containing data.csv, index139.json and extended.json for the earlier comparisons in results.csv. canonical.py describes the frozen naming step.

The experiments directory contains the scripts used inside CategoryStudy. Place them there for local reproduction. guide.py, setup.py, second.py, guide_prompt.py and matched.py build prompts using frozen records, calibration cases and guide_rows.json. Run run.py with the MLX model name and variant category or calibrated for Qwen3-4B-Instruct-2507-4bit and Qwen2.5-{14B,32B}-Instruct-4bit. Use manual for the 14B sensitivity analysis and generate.py with matched for 32B. These scripts require local MLX model caches. They resume existing JSONL outputs.

## Condition comparisons

COMETA is available from https://github.com/cambridgeltl/cometa under the source terms. Supply cometa.zip and extract the dictionary and stratified general test file under the names in validation.py. Supply the Liu workbook under the path used by liu.py. Run liu.py, testset.py, index.py, rank.py cometa, rank.py liu and candidate.py in that order. Only load locally generated index files. Filter codes.json to keys beginning with liu for trial.json. Run run.py with Qwen3-4B-Instruct-2507-4bit codes and Qwen2.5-14B-Instruct-4bit trial. Then execute code_score.py, backoff.py and backscore.py. Dependencies include Python, openpyxl, scikit-learn, scipy, numpy, mlx and mlx-lm. The Liu IDs are workbook comparators. Only COMETA provides an external mention-linking test here.

Private ratings, references, model weights and licensed terminology are excluded. This package cannot reconstruct historical training or establish independent outcome performance.

## Verification experiment

See [verification](verification/README.md) for the additional prompt, retrieval methods and scoring rules. The 32B verifier reproduced 109 of 150 categories and 60 of 150 names. The prior workflow reproduced 92 names. The same outcomes informed development. Coverage is reported separately from agreement with the selected identifier. The Liu comparison uses workbook identifiers. The COMETA comparisons use the general stratified test split and a training lookup. See [aggregate results](verification/summary.csv). The scripts require restricted inputs for case-level rescoring. No new registry assignments were released.
