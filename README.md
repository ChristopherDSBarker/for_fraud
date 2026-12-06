# Financial reporting risk project

## Group 5 project summary

Group 5 compared logistic regression and a random forest for screening financial-reporting risk. Both models used accounts receivable, asset growth, return on assets, and accruals. On labeled validation data, average precision was 0.3840 for logistic regression and 0.4555 for the random forest. Average precision measures how well a model ranks positive cases across score thresholds. The forest ranked validation cases better by this measure.

The public Reveal results cover 302 hidden rows at the service cutoff of 0.50. Logistic regression detected one of 76 positive cases and the forest detected zero. The 339 original-cutoff predictions show how many cases each model would flag for review. Outcomes for those rows are unavailable. The team uses labeled validation cases to explain individual errors in the defense.

The integrated report and joint presentation are ready for submission. The defense schedule and full Reveal comparison appear below. [Integrated report](submission/Integrated_Project_Report.pdf) · [Final presentation](submission/Final_Presentation.pptx) · [Study overview](write_up/milestone_all.ipynb) · [Defense script and 16 Q&A answers](write_up/Milestone_7_Integrated_Defense.ipynb)

The faculty handout at reference/CS_Accounting_Project_Handoutv2.pdf is the requirements authority. The original handout is supplied separately. The archive manifest records its fingerprint and the notebooks retain the page references. It specifies one integrated report package and one joint presentation. The seven detailed milestone notebooks retain the underlying work; they are checkpoints and supporting analysis, not seven additional final submissions.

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

The opening group-members blocks in write_up define Student 1–4. The overview, M6 and M7 now assign each student a distinct actual false-positive or false-negative validation case, with the fixed score/cutoff, accounting explanation, legitimate alternative and evidence limits stated inline. Slides 14–17 carry case-preparation coverage; slide 22 summarizes it. M7 includes a timed speaking allocation for all four students. Correct TP/TN examples remain supplementary. This is preparation, not evidence of completed speaking or genuine blind-case analysis. Group names remain in opening attribution blocks, with the named slide 22 speaking table added under the latest instruction; other body assignments use student labels.

## Milestone 6 Reveal

The competition page named Reveal evaluated both unchanged original models on December 4. Each processed 606 inputs, with public metrics for 302 hidden rows. At the service cutoff of 0.50, logistic flagged three rows and detected one of 76 positives. Forest flagged six rows and detected zero.

| Model | AP | AUROC | Precision | Recall | F1 | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic | 0.3063 | 0.5641 | 0.3333 | 0.0132 | 0.0253 | 1 | 2 | 75 | 224 |
| Random forest | 0.3025 | 0.5959 | 0.0000 | 0.0000 | 0.0000 | 0 | 6 | 76 | 220 |

The 339 local decisions use the project cutoffs of 0.19 and 0.17. Confusion metrics at those cutoffs and individual blind cases require aligned outcomes. The public counts come from rounded service metrics. The four assigned FP/FN cases in the report use labeled validation observations. [Original-pair public receipts](competition_submission/Frozen_Pair_Public_Evaluation.json)

P5_10 scored 0.3515 public AP as a separate exploratory candidate. CompanyBag1586 and Ratio26 later scored 0.3285 and 0.3211, respectively. The diversified development experiment’s paired interval included zero. The frozen comparison uses the original snapshot, with the capacity release as a sensitivity analysis. [P5_10 receipt](competition_submission/top5_20261203/Aggregate_Reveal_Verification.json) · [December 4 exploratory receipts](competition_submission/dec4_20261204/Submission_Results.json)

The 28-slide deck includes a twelve-minute route and three minutes of shared Q&A. The team’s delivery and course handoff still need completion evidence. The review ledger maps all 72 detailed rubric rows. The printed Accounting feature items sum to 23 under a 25-point heading. Reading #4 is omitted per User.md. [Evidence ledger](reproducibility/Handout_72_Criterion_Evidence.csv)

The dated audit and milestone JSONs under artifacts/ record the state at the time they were written. The notebooks and evidence ledger explain subsequent results and the remaining source limits.

## Defense run order and open requirements

The presentation uses 12 speaking slides from the full deck. The four speakers can follow this order in presentation view. The slide notes contain each speaker’s script.

| Clock | Speaker | Slides |
| --- | --- | --- |
| 0:00–2:00 | Christopher | 1–2 |
| 2:00–3:00 | Lydia | 5 |
| 3:00–4:00 | Christopher | 8 |
| 4:00–5:00 | Sam | 10 |
| 5:00–6:00 | Paige | 14 |
| 6:00–7:00 | Lydia | 15 |
| 7:00–8:00 | Sam | 16 |
| 8:00–9:00 | Christopher | 17 |
| 9:00–10:00 | Christopher | 21 |
| 10:00–11:00 | Paige | 22 |
| 11:00–12:00 | Christopher | 23 |
| 12:00–15:00 | All four | Q&A |

If asked about the difference between the project cutoffs and Reveal, use this answer.

> “Reveal evaluated both frozen models on 302 public rows at the service cutoff of 0.50. In TP, FP, FN, TN order, logistic returned 1, 2, 75, 224 and forest returned 0, 6, 76, 220. The 339 preserved project decisions use cutoffs of 0.19 and 0.17. The Reveal page gives aggregate metrics, so we can report public blind performance and review workload. The labeled examples we explain are from validation.”

The saved Reveal receipts are the blind evaluation evidence for this submission. The 339 preserved decisions show review workload at the original cutoffs. Original-cutoff error rates and individual blind outcomes remain unobservable from the available records. The defense uses the labeled validation cases to demonstrate case-level accounting interpretation.

The report and deck are prepared. The team still has to upload them through Sakai and deliver the presentation and Q&A. The presentation guide also requires each student to submit their own feedback after each other team's presentation.

## Missing-value handling and adapter parity

Missing financial data stay missing at source. An absent exact prior-year observation or a zero denominator leaves a change ratio undefined. The frozen pair uses training-fitted medians and missing indicators when generating scores. The schema audit found no expected financial column absent from the supplied blind files.

Across the 277 saved validation scores, the portable forest adapter matched exactly and the logistic adapter differed by at most 1.11e-16. The December 4 leaderboard receipts preserve both evaluations. [Schema audit](reproducibility/Feature_Missingness_Audit.json)

The Group 5 workbooks document the first Accounting–CS exchange and show how preliminary feature recommendations changed before the workshop selection and model freeze. The M1, M3 and M7 notebooks explain the evidence inline. The local handoff includes all three original workbooks.

The supplemental December 4 stability experiment on GitHub evaluated seven fitted configurations and thirteen fixed recipes. The new selection procedure missed its improvement standard, so P5_10 remained the reference choice. These are development results. [Experiment review](https://github.com/ChristopherDSBarker/for_fraud/blob/1be99b29d318cbfe39cf9bba6d124c93fd06f5c2/development_diagnostics/course_transfer_20261204/Experiment_Review.txt) · [Verified results archive](https://github.com/ChristopherDSBarker/for_fraud/blob/1be99b29d318cbfe39cf9bba6d124c93fd06f5c2/development_diagnostics/course_transfer_20261204/CS330_Course_Transfer_Local_Verified_20261204.zip)

## Source provenance

The faculty handout governs requirements. The read-only/ folder preserves collaboration work. Reading briefs and synthesis are derived analysis and must rely on available source material.

The November 17 PST snapshot lock records the retained configuration. The working development manifest links to the lock, prediction receipt and byte-identical historical manifest. The approval record distinguishes the November 5 team feature decision from later individual confirmations. [Snapshot lock](completion_m4_m7/snapshot_release_v2/snapshot_lock.json) · [Release approvals](release_approvals.json)
