# Registry audit

The 100 historical grouping prompts assessed candidate coverage and reviewer agreement. The team calibrated its guide on 50 additional examples. Neither set contributes to the 150-case registry estimates. Three reviewers each rated 100 outcomes, with 50 shared by each pair. This yields 300 assignments on 150 distinct trials. Final clinical review of the 100 historical, 50 calibration and 150 audit examples was separate from scoring.

The registry comparison uses all three reviewers before adjudication. All 100 JB ratings agreed with prior assisted suggestions. The tool had access to returned ratings. We cannot establish independence. The FP and PP sensitivity analysis includes 200 ratings. The workbooks concealed the registry predictions. The review guide added a diagnosis option.

[Table 1 and S2A data](registry_agreement.csv) include Wilson intervals per reviewer and bootstrap intervals for pooled estimates. Use Python with NumPy to run registry_agreement.py PRIVATE.csv in a working directory. The private wide file contains case, pair (reviewer first names separated by " / "), concept0/1, category0/1, assessment0/1, Archive_concept, Archive_category, Archive_assessment, Title_concept and Prefix_concept. The script resamples 50 outcomes within each of three pairs 10,000 times and keeps both ratings together.

[Final development analysis](frozen/README.md) uses one adjudicated reference per outcome. Figure 2 uses the final reference. See frozen/Figure2.csv for the three final rows and supporting comparisons.

## Prepare the paired export

Run the following command with Python 3.10+ and openpyxl installed. Supply the coordinator workbook with original ratings. Keep case files local.

    python qwen_pipeline/revision/paired_agreement.py coordinator.xlsx local_data/paired

The input uses the Pair review sheet (case ID in A, alternating reviewer concepts, categories and assessment types in D–I), James (ID in A, ratings in F–H), and James pairs (ID in A, peer in B, peer ratings in E, G, I). Data start on row 5. The script reads the James sheet directly, bypassing cached formulas. It writes cases.csv and agreement.json.

## Before adjudication

Freeze the original ratings. Retain all 150 assigned records, excluding the 50 calibration examples. Report each reviewer pair separately. Document assistance and access to other ratings. Keep draft-assisted comparisons separate from independent human estimates. Treat Unclear and Not applicable as distinct recorded choices. Report verbatim concept agreement alongside case-folded, whitespace-normalized matches. Compute unweighted Cohen’s kappa only for closed fields. Wilson intervals describe case-level proportions within a pair and do not account for repeated trials or rater effects.

## Recommended decision procedure

1. Use the original registry title and description, with condition and trial title as context. Keep model predictions concealed. For each field, retain the agreed value or record the disputed alternatives.
2. Check whether different strings denote the same measure in this record. Record spelling, synonym, specificity, different construct or insufficient evidence. Preserve clinically material differences in timing, threshold, tissue, instrument or subscale. Never convert a synonym judgment into a pre-adjudication text match.
3. Ask the reviewer outside the pair to record a proposed label and reason before seeing competing labels where possible. Record prior exposure. Refer unresolved items or cases requiring independent clinical review to an uninvolved qualified reviewer. Document the final decision, rationale, reviewer and date. Have a second reviewer verify decisions for draft-assisted cases. Keep unresolved fields explicit.
4. Retain the 22-category annotation. For an analysis against a 21-category system, define and freeze a separate common coding rule and report affected counts. Do not assume every diagnosis corresponds to the same legacy category.
5. Before scoring, document sampling, training overlap and missing predictions. Compare methods on the same eligible cases with per-field denominators and coverage. Report agreement separately from accuracy.

## Agreed coding rules

The first 20 decisions in [adjudication_decisions.csv](adjudication_decisions.csv) reflect discussion of proposed labels. They are separate from intake ratings. The case IDs are local study identifiers. The file is a selected subset. The paired workbook documents decisions on 36 discrepancies and revisits three initial matches. The physician reviewer subsequently endorsed the final mappings across all three collections. We retained original ratings for the audit.

**Concept wording** — Use the shortest name that preserves the measure. Retain instrument, version and named domains when clinically distinct. Omit routine visits, thresholds and redundant abbreviations. Keep Cmax and AUC in parentheses. (E324, E234)

**Cognitive tests** — Use Mental Health and Cognitive Outcomes for attention, executive function and memory. Use PerfO for a documented task and Unclear when only a score is given. (E056, E225, E253, E267, E418)

**Signs and symptoms** — Use Signs, Symptoms and Pain for a single sign or symptom, including clinician-graded redness. Classify combined symptom and functional impact by the overall construct. (E057, E234)

**Clinical events** — Use Disease occurrence or new diagnosis for newly identified conditions. Classify progression of established disease under Disease Control. Code the assessment method separately. (E290, E340, E405)

**Assessment type** — PRO indicates a direct patient report, ClinRO a clinician judgment, ObsRO an observer report and PerfO a standardized task. Use Unclear if the assessor or method is unspecified. Use Not applicable for derived measures or counts without a single clinical assessment. (E201, E290, E296, E324, E340)

**Functional measures** — Use Functional Status for the ability assessed by a functional scale. Use the specific domain when a scale measures one symptom. (E381)

**Imaging** — Use Imaging Outcomes for an imaging-derived finding. Count clinical exams as healthcare use and research image collection as Other Clinical Endpoints. (E466)

**Time and events** — Use Survival/Time-to-Event for elapsed time or a survival probability. Prioritize the quantity reported when only the statistical model uses event times. (E148, E195, E405)

**Healthcare use** — Include procedures and consumption of medication. Record the reporter as Unclear when a home device could reflect either manual or automatic capture. (E195, E455)

**Composites** — Keep named clinical scores. For a heterogeneous bundle, use a short umbrella label and retain all components in the description. (E296, E453)

**Registry clarification** — During adjudication only, document lookups for undefined abbreviations. E062 uses NCT02717442. The diary supports an inferred PRO. Preserve the original excerpt and both initial ratings. (E062)

**Category versions** — The annotation guide adds one diagnosis category to the 21 registry categories. Two expanded names clarify scope. Preserve original labels when calculating pre-adjudication agreement. (22 annotation categories)
