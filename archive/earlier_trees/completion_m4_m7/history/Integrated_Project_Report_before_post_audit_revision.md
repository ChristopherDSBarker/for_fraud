# Integrated Project Report — Working Continuation

**Status: partial working report; not a completed joint submission.**

**Current source correction:** The team read-only folder supplies a dictionary, operational affected-period/matched-control label definition and a documented November 5 workshop. Earlier statements that a dictionary or team evidence was absent are superseded by the Team evidence integration section at the end. Specific rules the team itself leaves open and source/value formula conflicts remain documented limits.

This is the authoritative local report for the continuation. M1–M3 contain substantial prior work and are incorporated by reference. The November 17 handout audit finds all three partial at the integrated-team level: M1 now has additional source-backed reading drafts and synthesis, but verification/extension details remain partial; M2 retains unverified faculty rule details; M3 retains unresolved definition and full source-mapping gaps. Collaboration is complete per explicit user confirmation. Existing notebook content is preserved with additive audit supplements. Finance-team files and the existing READONLY playbook are preserved. No teammate agreement, contribution, or future result is invented.

## 1. Research and literature synthesis

The existing Bao brief remains in `write_up/Milestone_1.ipynb`, including its correction discussion. The playbook review added `completion_m4_m7/Research_Briefs_and_Synthesis.md`: six-question Beneish and Dechow drafts, an eight-question proposed Breiman methodology brief, cross-paper synthesis and a clearly limited Ergun–Sefer extension review, all with primary-source links. These additions preserve prior work.

M1 is **partial**, not checked complete. The detailed extension metrics were not available from the publisher abstract; no exact benchmark gain or actual team judgment is invented. Methodology-paper selection is proposed rather than attributed to an unrecorded team decision. The eight existing Bao AUC/NDCG comparison entries were verified against the official 2022 erratum, Table 1 Panel B; remaining original-paper/repository settings are not certified by that table check. Collaboration completion is accepted from the user's explicit confirmation, separately from these written/source-verification items.

## 2. Outcome / label design

Continue from `write_up/Milestone_2_Outcome_Label_Design.ipynb`. Preserve the supplied AAER_related labels. Finance notes describe affected-period associations and matched controls, but exact faculty matching/affected-year rules, disclosure dates, and negative construction remain unverified in available evidence. A positive prediction is a screening signal, not proof of intentional fraud. Original M2 text is unchanged.

## 3. Feature design and rationale

Continue from `write_up/Milestone_3_Feature_Design_Profiling.ipynb`. The workshop's preliminary team set (#10, #25, #32, #39) is accounts_receivable, asset_growth, roa, accruals. That team starting strategy, rather than the earlier individual shortlist, feeds the new development pipeline. It is not a final freeze. Definitions of ROA/accruals and field units/versions still need confirmation. Source definitions are not overwritten by numerical guesses.

## 4. Data, time design, and model development

### M4 findings

Train: 1,309 observations, 848 firms, 324 positives (24.75%). Validation: 277 observations, no firm overlap with training, 76 positives (27.44%). Both splits cover 2009–2018. Thus validation measures unseen-company transfer within overlapping years, not future-year performance. No additional row exclusions or faculty label rules are invented.

The audit checks schema, unique keys, missingness, labels, company overlap, filing references, feature selection, and fold boundaries. Exact t−1 candidate inputs use the same firm and immediately preceding fiscal year. Only 364 training and 68 validation rows have such history; their positive-label rates are 36.26% and 47.06%. One training source filing is dated later than its target reference filing. These facts make an unqualified historical forecast claim untenable. Actual prediction cutoffs, versions, and label availability remain pending.

### Development experiment and interpretation

L2 logistic regression and random forest use the same four features and fold-fitted preprocessing: named selection, infinity-to-missing conversion, 1st/99th-percentile clipping, median imputation with missing indicators, and scaling. Both use identical 5-fold company-separated splits. Logistic searches 10 configurations; forest tests 12 reproducible sampled configurations. Average precision is the CV objective. The same training-OOF F1 threshold rule is used for both; this is not yet an approved capacity/cost policy.

This experiment uses retrospective as-supplied snapshot features and does not establish historical forecast validity. The original forecast code retains its t−1 release constraint; a later, separately documented snapshot artifact lock preserves the existing models without asserting that all milestone requirements are complete.

| Model | Validation base rate | AP | AUROC | Precision | Recall | F1 | TN/FP/FN/TP |
|---|---:|---:|---:|---:|---:|---:|---|
| model1 | 0.2744 | 0.3840 | 0.5810 | 0.2744 | 1.0000 | 0.4306 | 0/201/0/76 |
| model2 | 0.2744 | 0.4555 | 0.6400 | 0.2706 | 0.9079 | 0.4169 | 15/186/7/69 |

**MEAL interpretation:** The main finding is weak operational alert quality despite some ranking signal. Evidence is 201 logistic and 186 forest false positives at their training-selected thresholds. Logistic flags every validation row and its F1 matches the always-positive baseline; forest has higher AP/AUROC but lower thresholded F1. This means ranking gains cannot establish a useful review policy. The next decision must resolve timing and operational tradeoffs before any final freeze; no post-blind adjustment is allowed.

### M4/M5 audit

- Already existed: faculty data, prior M1–M3, team workshop choices, class examples.
- Implemented: `risk_workflow.py`, 15 tests, M4 audit/candidate tables, two fitted development pipelines, searches, configurations, thresholds, and validation outputs.
- Tested: company separation, feature-name/schema validation, training-only preprocessing, exact-year lag joins, stable serialization, blind-gate refusal, and isolated synthetic freeze/predict/reveal.
- Evidence: `artifacts/m4/`, `artifacts/m5_development/`, `artifacts/continuation_test_results.json`, and executed M4/M5 notebooks.
- Blocked: final t−1 production timing, source versions/definitions, label availability, operational threshold judgment, and real reading/team authorizations.
- Faculty rubric: partial; engineering/development work is evidenced, final timing/freeze conditions are not.

## 5. Blind test and error analysis

**Current M6A evidence:** the two existing retrospective snapshot models, fitted preprocessing, parameters and thresholds were copied into `completion_m4_m7/snapshot_release_v2` and locked before scoring the designated blind input. Both models generated preserved scores and binary predictions for **339 observations** in `completion_m4_m7/blind_submission/predictions.csv`. The associated receipt records the input/prediction/lock hashes and UTC timestamp. The code did not refit models, alter thresholds or read outcome labels. A first header-only attempt stopped because CIK was omitted; version 2 accepts the actual supplied schema.

This is a retrospective snapshot artifact lock, not certification that every M4/M5 source/timing/reading requirement is complete. It does not bypass or rewrite the separate original forecast workflow. The supplied blind data omit company identifiers, so company-overlap checks and firm-cluster blind intervals are unavailable without a genuine mapping. These limitations remain visible.

**External submission remains unverified.** A local timestamp is not proof of instructor submission. **M6B remains unchecked:** genuine reveal labels, blind metrics, real TP/TN/FP/FN classifications and Accounting case interpretation are not present. The reusable reveal command verifies the preserved hashes and aligns actual labels by observation ID before calculating metrics without retraining. The teaching templates and synthetic lifecycle tests do not supply genuine outcomes. Validation cases remain rehearsal/development evidence only.

## 6. Collaboration and individual contribution

The supplied workshop sheets are existing collaboration evidence. This continuation adds only the actual assistant implementation session at the user's request: data/code audit, fold-safe development, automated tests and documentation. This is not a claim of student authorship, new finance-team participation, or a completed human discussion. Collaboration completion is accepted from the user’s explicit confirmation. Existing named workshop/homework contributions are preserved; no additional meeting, individual mastery demonstration or final defense is inferred.

## 7. Integrated conclusions and limitations

The continuation now supports reproducible audits and a controlled retrospective comparison on the team's feature strategy. The apparent ranking advantage of forest does not remove weak alert quality, label uncertainty, or unverified historical timing. Current artifacts are development evidence, not deployable fraud verdicts or a completed freeze. Genuine M6 reveal results, actual blind case explanations and the final course defense are not evidenced. Collaboration is complete per user confirmation; preserved blind predictions now exist.

## Reproducibility appendix

Run from the project root with Python 3.9.6 (versions pinned in `requirements-continuation.txt`).

```bash
python3 -m pip install -r requirements-continuation.txt
python3 -m unittest -v test_risk_workflow
python3 risk_workflow.py audit
# Intentional model-development rerun; replaces development outputs:
python3 risk_workflow.py develop
# Only after real evidence/production design are supplied:
python3 risk_workflow.py freeze
python3 risk_workflow.py predict --input Account_CS_data/blind_test_features.csv --output artifacts/submission/predictions.csv
# Only after predictions are preserved and labels genuinely revealed:
python3 risk_workflow.py reveal --input artifacts/submission/predictions.csv --labels PATH_TO_REVEALED_LABELS.csv
```

`continuation_config.json` documents the current fixed design. Executable choices are in `risk_workflow.py`; changing the JSON alone does not alter model settings. `release_approvals.json` is an explicit pending-evidence template, not simulated approval. The existing `PROJECT_PLAYBOOK.md` is READONLY and was neither generated nor edited by this continuation.

The final report and presentation need real instructor deadlines and final human approval. Suggested handout dates remain provisional.


## Additive M1–M3 audit — November 17, 2026

The supplements appended to the three existing notebooks distinguish individual technical completion from full team milestone completion. They preserve all prior cells, code and outputs. M1 adds requirement mapping, concept checks and clarifications to the preserved accounting discussion; M2 adds conceptual label distinctions and evidence needed to close the memo; M3 adds reconciliation of the earlier individual shortlist with the later four-feature development set and conditional accounting rationale. No paper brief, faculty rule, human exchange or final team approval is invented. Remaining research source checks, authoritative definitions and actual joint decisions must be incorporated before claiming completion.


## M4–M7 implementation supplement — November 17, 2026

### Requirement interpretation
The handout is the assessment source; this supplement records implementation choices. The handout permits defensible lags, averages or trends rather than imposing a universal t−1 design. The earlier workflow's t−1-only release block reflects its existing implementation constraint, not a universal handout requirement. Do not bypass it by editing a manifest. Select and implement a supported timing design before release. Existing evidence/approval files are local safeguards, not additional faculty submissions. The handout requires two final deliverables, not seven separate final submissions. Suggested dates remain provisional.

### §4 addition: M4 data and time design
The supplied development data contain 1,309 training rows (848 firms, 324 positives) and 277 validation rows (180 firms, 76 positives). Both cover 2009–2018, with no firm overlap. The experiment therefore evaluates transfer to different companies in overlapping years. It does not demonstrate future-period performance. The explicit four-field allowlist excludes IDs and the target. Training-fitted clipping, median imputation, missing indicators and scaling remain inside each CV pipeline. Missingness is retained as uncertainty; source values are not overwritten.

The new exact-prior-year sensitivity experiment uses only same-company consecutive-year inputs. Each target keeps its original label; features come from its source year. It retains 363 training and 68 validation rows after excluding missing history and one training source-reference date later than the target-reference date. Training prevalence changes from 24.75% to 36.09%; validation prevalence changes from 27.44% to 47.06%. Every excluded observation and reason is saved in the eligibility files. This change in population prevents interpreting a cross-sample metric difference as the causal benefit of lagging.

Reference-date order is only a diagnostic. Actual prediction dates, per-field source versions, historical label discovery dates and exact formulas remain unverified. Quarterly/amended filings require interpretation. No scraping or student data collection was added. The full original audit is preserved.

**Ask AI:** “Explain what was observable at the prediction cutoff and show the eligibility counts before and after lagging.”
**Answer:** The code now exposes exact history and relative reference dates, but available evidence cannot establish full point-in-time validity. Faculty/source definitions must close that gap.
**Common mistake:** Calling a grouped split chronological, or calling a lagged fiscal year proof that information was public.

### §4 addition: M5 controlled development and interpretation
Both original model artifacts were hash-checked and reproduced their saved validation metrics. The original logistic regression and forest are unchanged. Constant-score always-negative and always-positive baselines use the same validation observations. Their AUROC is 0.5 and AP equals the validation positive rate. All-positive F1 equals the original logistic F1, making its threshold weakness explicit.

| model | average_precision | auroc | precision | recall | f1 | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| model1 | 0.3840 | 0.5810 | 0.2744 | 1.0000 | 0.4306 | 0 | 201 | 0 | 76 |
| model2 | 0.4555 | 0.6400 | 0.2706 | 0.9079 | 0.4169 | 15 | 186 | 7 | 69 |
| always_negative | 0.2744 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 201 | 0 | 76 | 0 |
| always_positive | 0.2744 | 0.5000 | 0.2744 | 1.0000 | 0.4306 | 0 | 201 | 0 | 76 |

The alternative forest improves ranking metrics in this sample, but it still produces 186 false alerts and misses 7 positives at its existing threshold. This is a descriptive result; no statistical superiority claim is established. The 201 logistic false positives mean its current threshold flags every row. High recall alone does not demonstrate usable screening. A workload/cost policy remains a team decision.

Saved interpretations include scaled logistic coefficients, with missing indicators distinguished from source fields, and ten-repeat permutation AP changes. These describe model dependence rather than causal accounting effects. Correlated fields and the small validation sample limit interpretation. Training-only OOF threshold sensitivity is available for discussion; parameters were already tuned on the same training set, so these OOF summaries are development evidence, not unbiased final performance. They do not authorize choosing a new threshold using blind outcomes.

The new lag experiment uses the same eligible observations, four features, three saved company-separated folds and AP objective for both models. Logistic tunes C over 0.01, 0.1, 1 and 10 and class weighting over none/balanced (8 configurations). Forest tunes depth 3/6, minimum leaf 5/10 and weighting none/balanced_subsample (8 configurations), with 200 trees. Seed 42 controls reproducibility. The same training-OOF maximum-F1 rule selects each threshold. All preprocessing is fitted in folds.

| model | n | base_rate | average_precision | auroc | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| model1 | 68 | 0.4706 | 0.5983 | 0.5373 | 0.4706 | 1.0000 | 0.6400 |
| model2 | 68 | 0.4706 | 0.6350 | 0.6493 | 0.4706 | 1.0000 | 0.6400 |

Both lag models flag all 68 validation rows at their training-selected thresholds. Thus the lag sensitivity does not solve the alert problem. Do not replace the original model with this candidate because its AP is higher on a different, much more positive sample. These candidates remain development artifacts.

**Ask AI:** “Compare the models with a simple baseline, explain their errors, and save the exact configuration.”
**Answer:** The additional evidence includes search tables, folds, model files, hashes, observed errors and interpretation tables. Final feature/timing/threshold selection and freeze remain pending.
**Common mistake:** Treating AP, AUROC and accuracy as interchangeable, or selecting a threshold after blind reveal.

### §5 addition: M6 blind-test execution and case analysis
The existing guarded prediction/reveal commands and their isolated synthetic lifecycle test remain available. This run did not read either real blind feature file or any blind label file. No freeze, pre-reveal submission or reveal result is invented. A label-free blind prediction run can proceed only after a valid final freeze; after submission, preserve predictions and receipt evidence before receiving outcomes. The reveal command matches observation IDs, checks prediction hashes and computes both models' metrics without fitting. A local timestamp is not submission evidence.

The new validation case-review files support rehearsal only. Deterministic representative cases include forest FN OBS000266 (label 1, score 0.1488 below threshold 0.17), FP OBS000581 (label 0, score 0.1715 above threshold), TN OBS000632 (label 0, score 0.1543), and TP OBS000023 (label 1, score 0.1837). Missing feature values and observed supplied features are retained in the table. These are classification observations, not verified causes or actual blind cases. Accounting teammates should examine authorized evidence and supply legitimate alternative explanations; no explanation is inferred from the label alone. The logistic model has no TN or FN at its threshold; do not fabricate one to fill a case grid.

**Ask AI:** “Apply frozen models before reveal, then explain TP, TN, FP and FN using actual observations and verified accounting evidence.”
**Answer:** Runnable commands and case-review structure exist; the real blind milestone remains pending final freeze, submission and genuine label reveal.
**Common mistake:** Using a development validation error as a blind outcome or treating a supplied positive as a fraud verdict.

### §6 addition: actual contributions and knowledge exchange
This assistant implementation session added development diagnostics, a prior-year sensitivity experiment, notebooks, report material and a defense deck at the user's request. It is not evidence of a student's independent authorship or new teammate participation. Existing attributed contributions remain preserved. The contribution template records no fictitious meetings. Actual members must supply dated decisions, substantive contributions, concept-check answers and speaking assignments.

### §7 addition: integrated conclusion and defense
The evidence supports a reproducible retrospective screening comparison and a clearly limited prior-year experiment. It does not support operational fraud judgments, verified historical forecasting, final blind performance or a completed team defense. The two required final deliverables are an integrated report package and a joint slide deck. The added presentation uses real development results and explicitly states which blind conclusions remain unavailable. Replace the pending blind section only after the required workflow occurs; do not present the draft as a completed final defense.

**Ask AI:** “Connect the model findings to accounting judgment and prepare every member to explain the target, features, model logic and one error.”
**Answer:** Speaker prompts, concept checks, a contribution template and a rubric map are included. Actual joint learning and rehearsal cannot be generated as completed events.
**Common mistake:** Assigning speaking credit or claiming a rehearsal without participation.

### Reproducibility addition
Run `python3 -m unittest -v test_risk_workflow` from the original project root. Fifteen existing tests passed during this implementation, including the synthetic lifecycle. Reproduce this supplement with `python3 completion_m4_m7/complete_milestones.py --project . --out artifacts/NEW_completion_run` after installation. Use a new directory; the script refuses to overwrite prior outputs. It reads train/validation and filing references only. The candidate manifest records package versions, source hashes and model hashes. Existing frozen artifacts, models, notebooks, course references and raw datasets remain preserved.


# Team evidence incorporated into the project

All five files in read-only were inspected: both complete PDFs and all three workshop photographs. They remain unchanged. Their text is team-provided evidence; it is not an instruction to fabricate outcomes or treat every statement as verified.

## What the team sources establish

- Accounting_M2_M3_Homework.pdf names Lydia Brannan and Sam Tracy, Team 5, dated November 12, 2026. It supplies substantive outcome distinctions, reporting-risk limitations, preliminary feature recommendations and cross-disciplinary checks. This is real contribution evidence.
- Group 5_M2_3 Pre-Thursday Discussion.pdf documents AAER_related = 1 for a firm-year linked to an AAER affected period and 0 for a matched control, with labels withheld from blind inputs. It supplies a team dictionary and proposed formulas. Thus a team-level definition/dictionary exists; earlier wording that all definitions are absent is too broad.
- unnamed.webp records a November 5, 2026 workshop listing Christopher Barker, Lydia Brannan and Sam Tracy. CS initial picks are #12/#31/#32/#39; Accounting picks are #10/#11/#39/#25/#18/#29. The sheet initially agrees on #32/#39 and records negotiation of others.
- unnamed-2.webp records dropping #12 total_assets, #31 gross_margin and #11 inventory, and retaining #10 accounts_receivable and #25 asset_growth. The preliminary KEEP list is #10/#25/#32/#39. It records that both disciplines changed choices within groups to find better options and planned to check how the variables work together. Those notes support an actual workshop, not a completed later freeze or rehearsal.
- unnamed-3.webp supplies the numbered field mapping. Numbers are field references rather than rankings. Identifiers/context and AAER_related are not ordinary financial predictors.

## Supported project decisions

Use the workshop four-feature set as the team-supported starting point. Preserve earlier individual profiling as technical evidence and an alternative, rather than replacing the team's choices. Use the team operational label definition while preserving faculty-supplied labels. Cite both the team's definition and its limitations. Incorporate the actual workshop and Accounting homework in report §6; do not require another meeting merely to establish that this workshop occurred.

## Conflicts and limits actually stated in the sources

The homework itself leaves multi-year boundaries, non-accounting AAER inclusion, control matching, control contamination and source filing versions open. These are documented uncertainties rather than reasons to pretend no label definition exists. The matrix proposes ROA = net_income / total_assets, yet the existing numerical audit finds low agreement. The matrix describes accruals as net_income minus operating_cash_flow, while the homework also describes scaling by average assets. The matrix's inventory ratio description uses average inventory/COGS while the supplied inventory_to_sales values previously matched inventory/revenue. Preserve source values and retain these conflicts in the report. Team literature mappings are proposed links; they do not replace verifying exact paper variables.

The folder does not contain the required full reading briefs, the shared extension judgment, a final model-freeze decision, actual blind predictions/labels, submission evidence or a completed defense. Its own workshop explicitly says preliminary selection, not freeze. The available materials support continued implementation and meaningful collaboration credit evidence; they do not establish all seven milestones as complete.


## Current implementation and return guide — November 17, 2026

Collaboration is complete per the user’s explicit confirmation; previous pending-collaboration wording is historical, not a demand for another meeting. The original team materials remain unchanged. The slides and demo1 are example templates, not extra assignment requirements or sources of actual outcomes.

The existing retrospective snapshot experiment is now locked in completion_m4_m7/snapshot_release_v2. It preserves both original models, the four workshop features, fitted preprocessing, parameters, and thresholds of 0.19 and 0.17. This separate artifact lock does not modify the original forecast workflow or certify historical availability. It uses the supplied snapshot for retrospective classification; timing/source uncertainties and the existing formula discrepancies remain explicit limitations. No blind-driven fitting or threshold change occurred.

Both locked models generated predictions for all 339 rows in the supplied blind_test_features.csv. The first header-only attempt found CIK absent and stopped; the corrected version accepts the actual schema and preserves observation_id/fiscal_year. Version 2 predictions and their timestamp/hashes are in completion_m4_m7/blind_submission. They are LOCAL preserved predictions, not a claim of instructor submission or measured performance. No genuine reveal-label file is present in the supplied data archive. The handout explicitly withholds labels until after predictions are submitted; teaching-template labels cannot replace them.

The reusable reveal function validates IDs and frozen hashes, then calculates AP, AUROC, precision, recall, F1 and confusion counts for both models without refitting. Actual blind TP/TN/FP/FN classifications and accounting explanations require genuine outcomes. The report and deck must receive those genuine findings before a final blind-performance conclusion is possible.

For collaborators returning later, START_HERE.md provides the reading order, file map, commands, assumptions, AI prompts/answers and common mistakes. Code functions document inputs, outputs and side effects. The team audit is importable without command-line side effects; the development extension explicitly loads the selected project; the demo locates its project from folder markers rather than a personal username. project_status.py verifies saved evidence read-only and distinguishes pending real events from software errors.


## Playbook review update — November 17, 2026

The READONLY playbook was preserved. `completion_m4_m7/PLAYBOOK_EVIDENCE_AUDIT.md` maps all 125 checkbox items to specific evidence or a gap. It records 63 narrowly evidenced items, 17 partial items and 45 unchecked items; these counts are not a grade or milestone-completion percentage. Every M6B item remains unchecked. The review reran 15 original workflow tests successfully. Synthetic tests prove code behavior only. The project folder has no Git metadata, so this audit makes no branch/commit claim.

Earlier appended progress notes describe historical states. The current seven report sections and this dated audit take precedence for present status. No unfinished work is checked complete merely because code, a draft or an assistant-generated checklist exists.
