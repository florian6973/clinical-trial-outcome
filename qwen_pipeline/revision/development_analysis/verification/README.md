# Retrieval and verification experiment

Private development analysis. Leave raw prompts, row-level judgments, terminology and local model artifacts out of public exports. The paper, frozen workflow and new cohort were excluded from edits.

## Outcomes

prepare.py reads original source fields, the frozen proposed name, an alternative extraction, BGE and lexical neighbors from the historical/calibration vocabulary, and votes from ten previous predictions. The 32B Qwen2.5 Instruct verifier sees the category guide and can generate a different label. The comparator uses the original nine-run plurality. The verifier has no reference field in the prompt. Previous refinement on the same records limits generalization. Exact name scoring ignores case and whitespace. Two aligned category labels are retained. Additional sensitivity rules accept a new name only with two supporting outputs or substitute the verifier category only if no prior majority exists.

## Conditions

retrieve.py ranks forms using 65% character trigram and 35% word TF-IDF with additional exact and inflection bonuses. rerank.py uses mean token embeddings from PubMedBERT to rerank up to 40 IDs and retains 12. Exact normalized first forms bypass verification. Qwen3-4B-Instruct-2507 chooses one letter with the first as fallback. COMETA uses the original training lookup for familiar terms. Liu always uses term-only prediction. The test reference identifies the disorder subset only at scoring. Coverage is availability of the correct code among candidates or via lookup. It is an upper bound. The consensus sensitivity rule changes prior outputs only if the reranker and verifier agree on the replacement. Prior comparisons use Liu lexical ranking and COMETA train lookup plus the earlier Qwen fallback. Liu workbook IDs are comparison values and lack independent identifier adjudication.

## Run from this private folder

Use the same local MLX environment and sibling data directories. Run prepare.py then generate.py Qwen2.5-32B-Instruct-4bit verify. Run retrieve.py, rerank.py, then choose_code.py Qwen3-4B-Instruct-2507-4bit check. Each model resumes its JSONL. Use score.py out end to score all saved outputs. Gained and lost count paired changes against the corresponding prior method. A gain in coverage does not imply a gain in selected identifiers. All sensitivity analyses are exploratory.

One 32B outcome response returned two lines. The strict scorer counts the entire malformed response as a miss in both tasks. Parsing its first category alone would add one match. The first eight cases completed before the GPU memory limit interrupted the run. The remaining cases used smaller batches and a chunked prefix with the same prompts and model. All IDs must match before scoring.
