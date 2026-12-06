# Playbook evidence audit — November 17, 2026

The original PROJECT_PLAYBOOK.md is READONLY and was not edited. Its two existing checked items are supported by the recorded handout/team-material review. This audit does not convert partial work or user confirmation into independently verified completion.

The project folder is not a Git checkout: no branch, commit or remote state is asserted. This is a local-file audit. The authoritative working report is write_up/Integrated_Project_Report.md; distributed copies are snapshots.

## Findings and work continued

- Existing pipeline tests: 15 passed in this review. Helper tests: recorded separately. Synthetic freeze/reveal proves software behavior only.
- Original development model metrics, frozen snapshot artifacts and real 339-row prediction hashes exist. This supports engineering claims, not a complete historical-timing design or real blind performance.
- Main report §5 contained stale “no real blind observations read” wording. It has been corrected to the actual preserved prediction state. Historical appendices remain explicitly historical.
- Eight Bao AUC/NDCG comparison entries were checked against the official erratum, Table 1 Panel B and match; remaining original settings are not certified.
- M1 was not fully evidenced. Source-backed Beneish/Dechow drafts, a proposed Breiman methodology brief and a synthesis were added. The shared LLM extension remains partial because only its abstract is accessible; actual detailed metrics and team judgment are not invented.
- Collaboration is complete per the user's explicit confirmation. Existing workshop/homework supports actual contributions. Individual mastery, a new rehearsal, actual instructor submission and a defense are not inferred from that confirmation.
- M6B remains entirely unchecked: genuine outcome labels, blind metrics and actual error interpretation are absent. Local predictions do not establish external submission.
- The handout permits a defensible time design; the playbook's t−1 wording is a local design choice, not a universal handout requirement. PCA, SVM, confidence intervals and a particular filename are likewise conditional or implementation choices, not extra mandatory deliverables.

## Status meaning

EVIDENCED means the specific narrow item has a named artifact or executed check. It does not mark the entire milestone complete. PARTIAL means some work exists but the full item is not established. UNCHECKED means insufficient completion evidence; it must stay unchecked. User-confirmed collaboration is recorded separately rather than claimed as a new observed meeting.

Items reviewed: 125. Counts: {'EVIDENCED': 63, 'PARTIAL': 17, 'UNCHECKED': 45}.

## 0. Requirements, sources, and ownership

| Line | Status | Item | Evidence or remaining gap |
| --- | --- | --- | --- |
| 12 | EVIDENCED | Read the full project handout and supplied finance-team materials. | Prior full handout/team-source review; Team_Evidence_Integration.md |
| 13 | EVIDENCED | Identify the team’s documented preliminary feature choices. | read-only/unnamed-2.webp and continuation_config.json |
| 14 | UNCHECKED | Confirm actual deadlines with both instructors. The handout’s dates are suggested checkpoints. | No sufficient independent completion evidence established in this review; do not check off. |
| 15 | UNCHECKED | Clarify the undefined “Files 01–07” convention before adopting filenames. | No sufficient independent completion evidence established in this review; do not check off. |
| 16 | PARTIAL | Maintain **one shared Integrated Project Report** with seven sections and a reproducibility appendix. | Authoritative write_up report exists; blind section cannot be finalized before genuine reveal |
| 17 | EVIDENCED | Preserve the finance team’s `read-only` folder. | development_evidence/team_source_hashes.json; current hashes verified |
| 18 | PARTIAL | Preserve existing individual milestone notebooks and student edits. | Prior cells retained except user-authorized roster omission; supplements appended |
| 19 | PARTIAL | Start a dated contribution log containing only work and communication that actually occurred. | Source-backed dated contributions exist; completion accepted per user, no new meeting inferred |
| 20 | PARTIAL | Record the provenance of each definition: faculty instructions, team interpretation, literature, or numerical inference. | Team_Evidence_Integration and formula checks identify major sources; full per-field provenance not independently verified |

## 1. Current team starting point

| Line | Status | Item | Evidence or remaining gap |
| --- | --- | --- | --- |
| 37 | EVIDENCED | Use these four features as the documented starting configuration. | risk_workflow.py FEATURES and snapshot_release_v2/snapshot_lock.json |
| 38 | EVIDENCED | Reconcile differences between this list and the earlier individual M3 recommendations. | M3 additive shortlist reconciliation; Team_Evidence_Integration.md |
| 39 | UNCHECKED | Record evidence and rationale for every addition, removal, or transformation. | No sufficient independent completion evidence established in this review; do not check off. |
| 40 | UNCHECKED | Treat a larger feature set as an experimental alternative requiring justification—not an automatic requirement. | No sufficient independent completion evidence established in this review; do not check off. |
| 41 | UNCHECKED | Do not force a 12–25-feature target; the handout requires a defensible subset. | No sufficient independent completion evidence established in this review; do not check off. |

## M1. Research foundation → Report §1

| Line | Status | Item | Evidence or remaining gap |
| --- | --- | --- | --- |
| 47 | UNCHECKED | Audit the existing Bao brief against the handout questions and the 2022 correction. | No sufficient independent completion evidence established in this review; do not check off. |
| 48 | PARTIAL | Complete or verify the Beneish and Dechow briefs. | Research_Briefs_and_Synthesis.md adds sourced drafts; review not asserted as a completed team event |
| 49 | PARTIAL | Complete the team-selected peer-reviewed ML methodology brief required for CS. | Breiman brief drafted; actual team-selected paper not independently evidenced |
| 50 | PARTIAL | Build a cross-paper synthesis table: | Sourced synthesis added; unresolved exact proxies and extension limits remain |
| 55 | PARTIAL | Identify 2–4 transferable features or design ideas per core accounting paper. | Bao existing and new draft synthesis; check exact paper-variable mapping before final claim |
| 56 | UNCHECKED | Distinguish an exact published variable from a conceptually related project proxy. | No sufficient independent completion evidence established in this review; do not check off. |
| 57 | UNCHECKED | Verify any reported coefficients, thresholds, sample counts, and performance values against the relevant paper. | No sufficient independent completion evidence established in this review; do not check off. |
| 58 | UNCHECKED | Record the precise model/version when discussing M-score or F-score. | No sufficient independent completion evidence established in this review; do not check off. |
| 59 | UNCHECKED | Prepare Accounting→CS and CS→Accounting concept-check questions. | No sufficient independent completion evidence established in this review; do not check off. |
| 60 | PARTIAL | Complete the shared Ergun & Sefer extension reading before model freeze. | Abstract reviewed; detailed benchmarks/metrics unavailable; earlier artifact lock is not full M5 completion |
| 61 | PARTIAL | Draft an extension recommendation; label it a **draft** until the team supplies its joint judgment. | Draft recommendation added, actual joint judgment not invented |

## M2. Outcome and label design → Report §2

| Line | Status | Item | Evidence or remaining gap |
| --- | --- | --- | --- |
| 67 | EVIDENCED | State Y using the supplied operational label: `AAER_related`. | M2 notebook and integrated report §2 |
| 68 | EVIDENCED | Describe a positive prediction as a screening flag for the project’s AAER-related outcome—not proof of fraud. | M2 notebook and START_HERE.md |
| 69 | EVIDENCED | Confirm and document the firm-year observation key. | M2 executed identifier and duplicate checks |
| 70 | UNCHECKED | Distinguish: | No sufficient independent completion evidence established in this review; do not check off. |
| 74 | EVIDENCED | Never convert an unknown label to zero automatically. | risk_workflow.load_development label checks; M2 notebook |
| 75 | UNCHECKED | Obtain the authoritative faculty label definition and affected-year instructions. | No sufficient independent completion evidence established in this review; do not check off. |
| 76 | EVIDENCED | Record the team’s “affected period versus matched control” description as team-provided evidence until independently confirmed. | Team_Evidence_Integration.md and M2 source correction |
| 77 | UNCHECKED | Clarify multi-year cases, control matching, non-accounting actions, restatements, and inclusion/exclusion rules. | No sufficient independent completion evidence established in this review; do not check off. |
| 78 | EVIDENCED | Preserve supplied labels unless faculty authorize reconstruction or correction. | Read-only loads; no label-writing code or applied relabeling |
| 79 | UNCHECKED | Define first affected year, last affected year, and public reveal date **only when source evidence supports them**. | No sufficient independent completion evidence established in this review; do not check off. |
| 80 | UNCHECKED | Record exclusions with counts and reasons. Do not invent financial-sector, utility, or reveal-year exclusions. | No sufficient independent completion evidence established in this review; do not check off. |
| 81 | EVIDENCED | Distinguish error, material misstatement, restatement, fraud, and enforcement. | M2 additive conceptual distinction table and team homework |
| 82 | EVIDENCED | Explain detection bias, negative-label contamination, delayed discovery, and uncertain year mapping. | M2 uncertainty/consequence table |

## Label and leakage checks

| Line | Status | Item | Evidence or remaining gap |
| --- | --- | --- | --- |
| 86 | EVIDENCED | Verify valid binary labels and missing-label handling. | M2 executed structural checks and original workflow tests |
| 87 | EVIDENCED | Check duplicate observation IDs and duplicate firm-years. | M2 notebook; load_development() |
| 88 | EVIDENCED | Exclude labels, identifiers, and post-event fields from X through an explicit allowlist. | risk_workflow.NamedFeatures and FEATURES; extra-column tests |
| 89 | EVIDENCED | Verify that changing Y does not alter raw feature construction. | M2 executed permutation probe; original tests |
| 90 | UNCHECKED | Audit source versions and information-availability dates. | No sufficient independent completion evidence established in this review; do not check off. |
| 91 | UNCHECKED | Check label availability at each historical model-training date. | No sufficient independent completion evidence established in this review; do not check off. |
| 92 | EVIDENCED | Mark unavailable timing/case checks **pending**, rather than reporting a blanket “no leakage” conclusion. | M2 pending temporal checks; report limitations |

## M3. Feature decisions → Report §3

| Line | Status | Item | Evidence or remaining gap |
| --- | --- | --- | --- |
| 98 | UNCHECKED | Give every candidate field a documented role and decision. | No sufficient independent completion evidence established in this review; do not check off. |
| 99 | PARTIAL | Include: feature name, construct, literature connection, expected relationship, Keep/Drop/Transform/Review decision, technical evidence, and rationale. | Technical matrix covers candidates; full source-backed accounting/literature mapping remains partial |
| 100 | UNCHECKED | Distinguish literature-based expectations from observed sample associations. | No sufficient independent completion evidence established in this review; do not check off. |
| 101 | UNCHECKED | Provide legitimate non-fraud explanations for major warning signals. | No sufficient independent completion evidence established in this review; do not check off. |
| 102 | EVIDENCED | Profile types, missingness, zeros, signs, quantiles, ranges, and extreme values. | M3 executed profile and field_audit.csv |
| 103 | EVIDENCED | Compare Pearson and Spearman associations with observed-pair counts. | M3 executed redundancy table |
| 104 | EVIDENCED | Use a declared correlation threshold as a review flag—not an automatic deletion rule. | M3 methodology and rationale |
| 105 | EVIDENCED | Explain every dropped variable. | M3 per-field technical rationale; finance workshop drops remain separately sourced |
| 106 | EVIDENCED | Distinguish existing derived fields from newly engineered features. | M3 transformation/engineering table |
| 107 | PARTIAL | Resolve conflicting definitions, especially `roa`, `accruals`, and inventory-related ratios. | Discrepancies measured and documented; not resolved by guessing |
| 108 | EVIDENCED | Save a **candidate** feature configuration by explicit column name. | artifacts/candidate_features.json |
| 109 | UNCHECKED | Reserve “frozen” status for M5. | No sufficient independent completion evidence established in this review; do not check off. |

## Dataset audit

| Line | Status | Item | Evidence or remaining gap |
| --- | --- | --- | --- |
| 117 | EVIDENCED | Record rows, unique firms, year ranges, class prevalence, and per-column missingness. | artifacts/m4 audit_summary.json and field_audit.csv |
| 118 | EVIDENCED | Audit train/validation firm overlap and year coverage. | artifacts/m4 audit_summary.json |
| 119 | EVIDENCED | Preserve blind data from model selection. | Development input allowlist; snapshot lock dated before blind prediction; no blind outcomes available |
| 120 | EVIDENCED | Report retained/excluded counts and class prevalence after eligibility filtering. | development_evidence/lag_population_changes.csv and eligibility tables |

## Prediction timing

| Line | Status | Item | Evidence or remaining gap |
| --- | --- | --- | --- |
| 124 | PARTIAL | Specify the prediction date, target year, and intended deployment question. | Retrospective snapshot question documented; historical information cutoff unverified |
| 125 | PARTIAL | For the requested **t−1 design**, use features from fiscal year t−1 or earlier. | Lag sensitivity implemented; playbook-specific phrasing is not a universal handout requirement |
| 126 | EVIDENCED | Require the same company and the correct preceding year. | exact_lag1() and its synthetic gap test; lag sensitivity only |
| 127 | UNCHECKED | Verify filing availability before the prediction cutoff; a fiscal-year lag alone is insufficient. | No sufficient independent completion evidence established in this review; do not check off. |
| 128 | EVIDENCED | Do not substitute the previous available row when a year is missing. | exact_lag1() exact-year join and tests |
| 129 | EVIDENCED | Flag rows without eligible history; do not fabricate lagged values. | train_lag_eligibility.csv and validation_lag_eligibility.csv |
| 130 | EVIDENCED | Compare label prevalence before and after history-based exclusions. | lag_population_changes.csv and report timing supplement |

## Validation and preprocessing

| Line | Status | Item | Evidence or remaining gap |
| --- | --- | --- | --- |
| 134 | EVIDENCED | Use firm-grouped validation when evaluating transfer to unseen companies. | StratifiedGroupKFold by CIK; tests confirm no fold firm overlap |
| 135 | UNCHECKED | Use chronological evaluation when making claims about future periods. | No sufficient independent completion evidence established in this review; do not check off. |
| 136 | EVIDENCED | Recognize that grouped folds alone do not enforce time ordering. | Report clearly states overlapping years; no out-of-time claim |
| 137 | EVIDENCED | Save identical folds for both model comparisons. | artifacts/m4/cv_folds.csv; development_evidence/lag_cv_folds.csv |
| 138 | EVIDENCED | Fit imputation, clipping, transformations, scaling, selection, and PCA inside training folds. | Implemented operations are pipeline-fitted; PCA is not part of locked model |
| 139 | UNCHECKED | Document missing-value treatment per feature. | No sufficient independent completion evidence established in this review; do not check off. |
| 140 | UNCHECKED | Guard zero, negative, and near-zero denominators as appropriate. | No sufficient independent completion evidence established in this review; do not check off. |
| 141 | EVIDENCED | Evaluate class weighting or in-fold resampling. | Both original hyperparameter searches include class weights |
| 142 | EVIDENCED | Test that held-out transformations cannot change fitted preprocessing parameters. | test_heldout_transform_cannot_change_training_statistics passed |

## Controlled comparison

| Line | Status | Item | Evidence or remaining gap |
| --- | --- | --- | --- |
| 150 | EVIDENCED | Implement L2 logistic regression as the interpretable baseline. | model1.joblib; risk_workflow.build_pipeline() |
| 151 | EVIDENCED | Implement a substantially different alternative, such as a tree ensemble. | model2.joblib random forest; build_pipeline() |
| 152 | EVIDENCED | Explain the additive-versus-interaction hypothesis. | M1 Bao brief; integrated report and deck |
| 153 | EVIDENCED | Use the same eligible observations, feature strategy, folds, and metric definitions. | Controlled original comparison and separate controlled lag comparison |
| 154 | EVIDENCED | Declare average precision as the proposed primary tuning metric. | GridSearchCV/RandomizedSearchCV scoring=average_precision |
| 155 | EVIDENCED | Also report AUROC, precision, recall, F1, confusion counts, prevalence, and lift. | Original development manifest and validation_metrics.csv; NOT blind metrics |
| 156 | EVIDENCED | Define a reasonable hyperparameter search space and budget for each model. | risk_workflow.develop() and saved search tables |
| 157 | EVIDENCED | Select parameters using training-only CV and the declared development protocol. | risk_workflow.develop(); training-only model search |
| 158 | EVIDENCED | Use the same threshold-selection **rule** for both models; numerical thresholds may differ. | choose_threshold() training OOF maximum-F1, existing thresholds preserved |
| 159 | EVIDENCED | State whether the rule reflects review capacity, precision, or another justified objective. | Lock documents maximum-F1 engineering objective, not a confirmed workload optimum |
| 160 | EVIDENCED | Keep PCA and SVM homework comparisons separately identifiable. | Original course materials stay separate and read-only |
| 161 | UNCHECKED | Compare raw agreed features against PCA extensions using the same split and model when required. | No sufficient independent completion evidence established in this review; do not check off. |

## Freeze evidence

| Line | Status | Item | Evidence or remaining gap |
| --- | --- | --- | --- |
| 165 | UNCHECKED | Resolve or explicitly document outstanding faculty decisions. | No sufficient independent completion evidence established in this review; do not check off. |
| 166 | EVIDENCED | Save feature names, transformations, parameters, thresholds, split definitions, and seeds. | Development manifest, folds and snapshot_lock.json; artifact scope only |
| 167 | EVIDENCED | Save fitted pipelines and pinned dependencies. | snapshot_release_v2 models and requirements-continuation.txt |
| 168 | EVIDENCED | Hash model/configuration artifacts. | snapshot_lock.json; checked by project_status.py |
| 169 | UNCHECKED | Make `predict_blind.py` select columns by name and reject missing required columns. | No sufficient independent completion evidence established in this review; do not check off. |
| 170 | EVIDENCED | Record the frozen configuration in a manifest. | snapshot_release_v2/snapshot_lock.json; explicitly retrospective artifact lock |
| 171 | EVIDENCED | Test reproduction before declaring freeze. | Original saved validation metrics reproduced before real blind scoring |
| 172 | PARTIAL | Label incomplete approval or provenance requirements **pending**. | Timing/source gaps retained; local approval template is not a new faculty requirement |
| 173 | EVIDENCED | Freeze only the configuration actually chosen and documented. | snapshot_lock.json copies existing models/thresholds without retuning |

## M6A. Blind predictions → Report §5

| Line | Status | Item | Evidence or remaining gap |
| --- | --- | --- | --- |
| 179 | EVIDENCED | Run only the frozen pipelines on the designated blind observations. | 339-row blind_submission/predictions.csv and matching lock receipt |
| 180 | EVIDENCED | Preserve row IDs, model scores, and predictions at frozen thresholds. | blind_submission/predictions.csv; CIK withheld by supplied blind schema |
| 181 | EVIDENCED | Hash predictions and record a UTC timestamp before label reveal. | prediction_receipt.json; no real reveal labels supplied |
| 182 | EVIDENCED | Preserve the exact input/configuration/model hashes. | prediction_receipt.json and snapshot_lock.json |
| 183 | UNCHECKED | Submit or share predictions through the instructor-required channel. | No sufficient independent completion evidence established in this review; do not check off. |
| 184 | UNCHECKED | Record actual submission evidence. | No sufficient independent completion evidence established in this review; do not check off. |
| 185 | EVIDENCED | Do not join blind labels or redesign models based on blind results. | Receipt labels_read=false; preserved artifacts unchanged; no reveal file |

## M6B. Reveal and error analysis → Report §5

| Line | Status | Item | Evidence or remaining gap |
| --- | --- | --- | --- |
| 191 | UNCHECKED | Join revealed labels using verified observation IDs. | No genuine revealed labels or real blind evaluation. Synthetic tests and validation tables do not complete this item. |
| 192 | UNCHECKED | Do not retrain, retune, or change thresholds. | No genuine revealed labels or real blind evaluation. Synthetic tests and validation tables do not complete this item. |
| 193 | UNCHECKED | Report each model’s metrics alongside the blind-set base rate. | No genuine revealed labels or real blind evaluation. Synthetic tests and validation tables do not complete this item. |
| 194 | UNCHECKED | Show TP, FP, FN, and TN counts. | No genuine revealed labels or real blind evaluation. Synthetic tests and validation tables do not complete this item. |
| 195 | UNCHECKED | Report lift/ranking results where useful. | No genuine revealed labels or real blind evaluation. Synthetic tests and validation tables do not complete this item. |
| 196 | UNCHECKED | If reporting confidence intervals, account for repeated firms in resampling. | No genuine revealed labels or real blind evaluation. Synthetic tests and validation tables do not complete this item. |
| 197 | UNCHECKED | If comparing models statistically, use paired observations and an appropriate paired procedure. | No genuine revealed labels or real blind evaluation. Synthetic tests and validation tables do not complete this item. |
| 198 | UNCHECKED | Inspect representative TP, TN, FP, and FN cases. | No genuine revealed labels or real blind evaluation. Synthetic tests and validation tables do not complete this item. |
| 199 | UNCHECKED | Separate observed case evidence from proposed accounting explanations. | No genuine revealed labels or real blind evaluation. Synthetic tests and validation tables do not complete this item. |
| 200 | UNCHECKED | Describe the observed dominant error mechanism; do not assume it will be financial distress. | No genuine revealed labels or real blind evaluation. Synthetic tests and validation tables do not complete this item. |
| 201 | UNCHECKED | Explain investigation costs, missed-risk costs, and why prediction is not a verdict. | No genuine revealed labels or real blind evaluation. Synthetic tests and validation tables do not complete this item. |
| 202 | UNCHECKED | State evaluation limitations and the scope of supported conclusions. | No genuine revealed labels or real blind evaluation. Synthetic tests and validation tables do not complete this item. |

## M7. Integrated package and defense

| Line | Status | Item | Evidence or remaining gap |
| --- | --- | --- | --- |
| 208 | UNCHECKED | Complete report sections: | No sufficient independent completion evidence established in this review; do not check off. |
| 216 | EVIDENCED | Add a reproducibility appendix with code, configurations, dependencies, and run instructions. | Integrated report appendix and START_HERE.md |
| 217 | EVIDENCED | Keep unresolved items visible. | This audit, milestone status and report limitation sections |
| 218 | PARTIAL | Build one joint presentation with substantive roles for every member. | 14-slide joint draft exists; substantive speaking/defense performance not independently observed |
| 219 | UNCHECKED | Ensure every member can explain Y, major features, model logic, and one error. | No sufficient independent completion evidence established in this review; do not check off. |
| 220 | UNCHECKED | Prepare cross-disciplinary Q&A and rehearse. | No sufficient independent completion evidence established in this review; do not check off. |
| 221 | PARTIAL | Audit each rubric criterion as met, partial, pending, or not applicable. | Category evidence map exists; no score or universal completion inferred |
| 222 | EVIDENCED | Include only real contributions and discussion records. | Source-backed workshop/homework attribution plus explicit user collaboration confirmation; AI work identified separately |

