# Paired outcome review

Run the following command with Python 3.10+ and openpyxl installed. Supply the coordinator workbook with original ratings. Keep case files local.

    python qwen_pipeline/revision/paired_agreement.py coordinator.xlsx local_data/paired

The input uses the Pair review sheet (case ID in A, alternating reviewer concepts, categories and assessment types in D–I), James (ID in A, ratings in F–H), and James pairs (ID in A, peer in B, peer ratings in E, G, I). Data start on row 5. The script reads the James sheet directly, bypassing cached formulas. It writes cases.csv and agreement.json.

## Before adjudication

Freeze the original ratings. Retain all 150 assigned records, excluding the 50 calibration examples. Report each reviewer pair separately. Document assistance and access to other ratings. Keep draft-assisted comparisons separate from independent human estimates. Treat Unclear and Not applicable as distinct recorded choices. Report verbatim concept agreement alongside case-folded, whitespace-normalized matches. Compute unweighted Cohen’s kappa only for closed fields. Wilson intervals describe case-level proportions within a pair and do not account for repeated trials or rater effects.

## Decision procedure

1. Use the original registry title and description, with condition and trial title as context. Keep model predictions concealed. For each field, retain the agreed value or record the disputed alternatives.
2. Check whether different strings denote the same measure in this record. Record spelling, synonym, specificity, different construct or insufficient evidence. Preserve clinically material differences in timing, threshold, tissue, instrument or subscale. Never convert a synonym judgment into a pre-adjudication text match.
3. Ask the reviewer outside the pair to record a proposed label and reason before seeing competing labels where possible. Record prior exposure. Refer unresolved items or cases requiring independent clinical review to an uninvolved qualified reviewer. Document the final decision, rationale, reviewer and date. Have a second reviewer verify decisions for draft-assisted cases. Keep unresolved fields explicit.
4. Retain the 22-category annotation. For an analysis against a 21-category system, define and freeze a separate common coding rule and report affected counts. Do not assume every diagnosis corresponds to the same legacy category.
5. Before scoring, document sampling, training overlap and missing predictions. Compare methods on the same eligible cases with per-field denominators and coverage. Report agreement separately from accuracy.
