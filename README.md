# Financial reporting risk project

For the final defense, open [Final_Presentation.pptx](submission/Final_Presentation.pptx). Its visible slides explain the study, results, definitions and limitations without requiring Notes view. Speaker notes add the complete MEAL speaking script for rehearsal. The same script, rehearsal sequence and 16 Q&A answers are inside [Milestone_7_Integrated_Defense.ipynb](write_up/Milestone_7_Integrated_Defense.ipynb). No separate script file is needed.

Start the supporting study overview with [milestone_all.ipynb](write_up/milestone_all.ipynb). It contains the study's findings, full candidate-decision table, validation metrics and confusion counts, worked validation cases, contribution record, confirmed group recommendation and embedded figures. Reading it does not require opening another notebook or evidence file.

The faculty handout at reference/CS_Accounting_Project_Handoutv2.pdf is the requirements authority. It specifies one integrated report package and one joint presentation. The seven detailed milestone notebooks retain the underlying work; they are checkpoints and supporting analysis, not seven additional final submissions.

## Current scope

M1–M4 contain the supplied-data analyses with documented provenance/timing limits. M5 documents the two frozen numerical models and their thresholds. M6A preserves predictions for 339 observations per release. M6B includes verified December 4 public metrics for both original models. The 339 preserved decisions still need aligned outcomes for project-cutoff evaluation and blind error cases. The worked labeled cases are from validation.

Existing collaboration is recorded. No new meeting, second graded collaboration artifact or replacement release is required by this review. The refreshed deck has 28 populated slides. The integrated report and slides include the December 1 A/B/C batches and the December 3 150-trial search. All 150 candidates failed the predeclared promotion gate. The best AP was 0.3622 against matched B29 0.3552. The later exploratory five-candidate evaluation gave P5_10 public AP 0.3515 versus B29 0.3474 on 302 rows (+0.0041). The December 3 morning dashboard showed rank 1 of 11 teams; the leaderboard checked at 5:26 PM PST shows rank 2 of 12 behind group 7 at 0.3633. This dated public result does not overturn the failed development uncertainty gate. The frozen project pair remains unchanged.

## Where things belong

| Location | Role |
| --- | --- |
| write_up/ | One overview, seven detailed notebooks and existing report/deck working exports |
| submission/ | Existing final-export copies and generated support ZIPs |
| Account_CS_data/ | Supplied datasets; preserve their contents |
| read-only/ | Preserved collaboration work and its original supporting files; do not edit |
| reference/ | Faculty handout and course reference copies; the handout governs requirements |
| artifacts/, completion_m4_m7/, revision_20261117/, development_diagnostics/, reproducibility/ | Existing executable support, preserved releases, results and verification; stable paths support reproducibility |
| archive/ | Superseded work and the five older optional root profiling exports; retained, not deleted |

The unchanged support layout avoids breaking fitted-artifact and notebook references. Extra analysis remains available, but the reader's entry point is the overview. Source_Code.zip and Supporting_Artifacts.zip are generated snapshots; extract them together and edit working files, not ZIP members.

## Verify the saved work

Run from the project root in the pinned environment:

```sh
/usr/bin/python3 -B reproducibility/check_environment.py --strict
/usr/bin/python3 -B reproducibility/verify_saved_work.py
```

After notebook-only edits, refresh supporting packages while preserving the report/deck:

```sh
/usr/bin/python3 -B reproducibility/refresh_submission.py --preserve-final-exports
```

If genuine outcomes are released, the existing complete_reveal.py workflow remains unchanged, and M6 documents the saved-score evaluator. Keep the original release primary and the capacity sensitivity secondary; do not select or alter either using revealed outcomes. Conditional continuation is part of the same project.

## Read or verify the latest VM result locally

The overview, M5 and integrated M7 manuscript contain the full methods, pass table and decision inline. The 150 trials used only training data. Their raw OOF arrays, folds, logs and executed source are preserved under development_diagnostics/cloud_trials_20261203/vm_evidence/. The readable score export has 994,840 rows and exact raw-score parity.

```sh
/usr/bin/python3 -B development_diagnostics/cloud_trials_20261203/verify_vm_results.py --evidence development_diagnostics/cloud_trials_20261203/vm_evidence/cs330-challengers-20261203
/usr/bin/python3 -B reproducibility/verify_saved_work.py
```

After reviewed report/deck exports change, run reproducibility/refresh_submission.py without --preserve-final-exports to refresh both final copies and ZIPs. Extract Source_Code.zip and Supporting_Artifacts.zip together. VM search source and tests belong in Source_Code.zip; raw arrays, score export and receipts belong in Supporting_Artifacts.zip. The VM was verified stopped after transfer, and this documentation refresh requires no cloud compute.

## Keep the active handoff small

The two handout deliverables are the integrated report package and the joint deck. Use submission/ for the handoff and write_up/ for editable working sources. Milestones are supporting checkpoints. archive/, work/ and tmp/ contain historical or build material, not additional deliverables; they are excluded from the handoff. They remain preserved under the no-deletion instruction. Do not duplicate the script into another guide or create a replacement model for the defense.

The older completion_m4_m7/Financial_Reporting_Risk_Defense_Draft.pptx is historical preparation. The current handoff deck is submission/Final_Presentation.pptx. Use its Notes view for the complete script rather than opening older draft decks found by a broad filename search.

## Latest competition result and construction comparison

The overview, M5 and integrated report explain how P5_10 differs from December 1 B29 and the frozen pair. B29 and P5_10 both use histogram gradient boosting. P5_10 changes the additional inputs to revenue, leverage and gross-margin change, uses training-derived percentile ranks and native missing-value branches, and changes the tree settings. Missing-value flags already existed in the frozen models. The observed public AP gain belongs to the complete configuration; individual changes were not isolated. All five actual results and hash checks are saved in competition_submission/top5_20261203/Submission_Results.json. No VM was started for the final local fits or this documentation update.

## One error explanation per student

The opening group-members blocks in write_up define Student 1–4. The overview, M6 and M7 now assign each student a distinct actual false-positive or false-negative validation case, with the fixed score/cutoff, accounting explanation, legitimate alternative and evidence limits stated inline. Slides 14–17 carry case-preparation coverage; slide 22 summarizes it. M7 now contains a prepared speaking allocation for all four students; actual rehearsal and defense remain unverified. Correct TP/TN examples remain supplementary. This is preparation, not evidence of completed speaking or genuine blind-case analysis. Group names remain in opening attribution blocks, with the named slide 22 speaking table added under the latest instruction; other body assignments use student labels.

## Aggregate reveal and Day 23 update

The leaderboard provides a genuine aggregate blind reveal for the competition candidate P5_10. Its completed December 3 evaluation reports AP 0.3515, AUROC 0.6425, precision 0.2692, recall 0.0921 and F1 0.1373 on 302 hidden public rows, using the service cutoff 0.5 for classification metrics. The execution processed 606 inputs. The supplied blind files contain 339 and 267 rows, which sum to 606; matching counts alone do not establish the server's exact row membership. This external result supports aggregate evaluation while row identities and private-subset outcomes remain unavailable.

M6 now contains the completed blind scoring and its aggregate leaderboard reveal, with explicit model and population limits. P5_10 is a separate boosted-tree candidate, so these metrics cannot be assigned to the sealed logistic/forest pair or its 339 preserved predictions. Row-level blind TP/FP/FN/TN examples and a direct blind comparison of those two frozen classifiers remain unverified. The four assigned validation errors remain labeled validation illustrations. The aggregate reveal therefore supplies partial M6B evidence without inventing row labels, claiming full rubric completion or changing any frozen model after reveal.

The later December 3 diversified VM experiment compared 12 fixed model configurations and six fixed blends on the combined 1,586-row train/validation population (400 positives, 1,028 companies). Two repeats of five outer company-separated folds evaluated selection using three inner folds. Every transform learned from fitting rows only. The best fixed outer arm, prob_bag, averaged P5_10 with five whole-company bootstrap HGB fits and achieved mean pooled AP 0.4177 versus matched P5_10 0.4089. Its post-hoc paired interval for the +0.0089 difference was [-0.0013, 0.0180], so improvement remains unestablished. This development AP is not a public score and this blend has not been submitted or adopted.

Day 23 reinforces the handout's evidence-based defense: keep companies separate, fit preprocessing only on fitting rows, compare candidates on the same folds, retain unsuccessful experiments, and distinguish AP from trapezoidal PR-AUC. Its neural-network notebook is an optional project resource, not a requirement to replace the frozen models or claim an unrun neural network. The presentation guidance allocates 12 minutes to the talk and 3 minutes to Q&A, with every member participating. The prepared route uses slides 1, 2, 5, 8, 10, 14, 15, 16, 17, 21, 22 and 23; the other slides support Q&A. A prepared speaking allocation is recorded; live rehearsal and delivery remain group actions. The competition freeze is December 7, 2026 at 11:59 PM PST, distinct from the handout's provisional milestone schedule.

The public metric derivation is recorded in competition_submission/top5_20261203/Aggregate_Reveal_Verification.json. The complete confusion table and interpretation appear in M6, the overview, and the report. Run python3 -B reproducibility/verify_saved_work.py to verify saved evidence.

The protected artifacts/milestone_status.json remains a historical preservation snapshot. Read the current aggregate-reveal section above and its verification receipt for the updated interpretation.

## Missing-value and frozen-forest readiness check

Missing financial information remains missing at the source and feature-construction stages. An absent exact prior year cannot be substituted with a different year, and a zero prior-year denominator makes the change ratio undefined. Neither case is filled with a literal zero. A genuinely observed zero numerator may still produce a valid zero ratio with a valid denominator. The frozen pair subsequently reuses its training-fitted medians and four missing indicators; this documented model step does not rewrite source values. The read-only audit found all expected financial columns in both supplied blind files and no financial field that was complete in both train and validation but newly missing in blind inputs. It inspected schema and missing counts only, without using blind labels or selecting a model.

The unchanged competition_submission/Original_Forest_Submission.zip again matched all 277 saved forest validation scores exactly. The live upload page showed 0 of 5 rolling-day slots remaining on December 3, with the next slot December 4 at 10:18 AM PST. The package remains ready for that slot; no server evaluation of this forest has occurred. Even a completed forest evaluation would cover one frozen classifier on the public subset, not both classifiers or individual blind errors.

The companion competition_submission/Original_Logistic_Submission.zip exports the other unchanged frozen model; Logistic_Adapter_Verification.json records validation parity within 1.11e-16. These require separate server evaluations. Server cutoff 0.5 differs from project cutoffs 0.19/0.17, so public classification metrics must retain that qualification.

## Source provenance

The faculty handout governs requirements. The read-only/ folder preserves collaboration work. Reading briefs and synthesis are derived analysis and must rely on available source material.

## Current authorized priorities

Both frozen-model adapters are locally ready. The latest user instruction is no uploads: verify all work first. The live site last showed zero available slots until December 4 at 10:18 AM PST. competition_submission/Frozen_Pair_Public_Evaluation.json records the blocked status without inventing public results. M7 contains a concrete twelve-minute speaking allocation and shared Q&A. Course submission is distinct from generating packages and still requires a genuine course upload receipt.


On December 4, both unchanged project models completed public evaluation on 302 hidden rows. Logistic AP was 0.3063 and forest AP was 0.3025. Forest AUROC was 0.5959 and logistic AUROC was 0.5641. At the service cutoff of 0.50, the derived TP/FP/FN/TN counts were 1/2/75/224 and 0/6/76/220, respectively. See competition_submission/Frozen_Pair_Public_Evaluation.json for the two receipts and the rounding derivation. The original 0.19/0.17 decisions are in the preserved prediction receipt.

The November 17 PST snapshot lock is the authoritative record of the retained configurations. The working development manifest links to the lock, prediction receipt and byte-identical historical manifest. The approval record distinguishes the November 5 workshop feature decision from the individual capacity-policy and validation-case confirmations. The fourth reading is omitted from the project scope per User.md.

## December 4 stability-focused experiment

The latest [experiment review](development_diagnostics/course_transfer_20261204/Experiment_Review.txt) documents seven configurations and thirteen fixed recipes, evaluated using nested company-separated folds and purged temporal tests. Selection penalized variation in paired annual AP changes rather than choosing the highest development score alone. The final fitting-population choice retained P5_10. The new selection procedure failed its improvement gate; a weighted blend showed partial stability gains with losses on other measures. No new model was promoted or submitted. These development results do not establish a lower hidden-public error margin or a guaranteed public score.

The [verified local results package](development_diagnostics/course_transfer_20261204/CS330_Course_Transfer_Local_Verified_20261204.zip) contains the source, saved scores, exploratory local model bundle, verification receipts and comparison figure. Verification recomputed 42 AP/AUROC metric pairs, checked 48 split records, reproduced two paired intervals and matched 56 visible VM summary values. All 65 protected files remained unchanged, and the VM was visibly confirmed Stopped. The original full VM archive download was unsuccessful; this package clearly labels its independent local reproduction and includes a hash-matched VM results receipt. Full per-fit neural/density audit remains in the remote archive. The local continuation's unused optional-library metadata import failure and recovery checks are disclosed in the review and verification receipt.

This archive is supplemental experimental evidence; it does not refresh or replace the existing final report, presentation, source/support submission ZIPs, or frozen releases. Read `Experiment_Review.txt` first and `Package_Manifest.json` for package hashes.
