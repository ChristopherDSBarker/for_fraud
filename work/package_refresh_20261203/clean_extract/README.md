# Financial reporting risk project

Start with [milestone_all.ipynb](write_up/milestone_all.ipynb). It contains the study's findings, full candidate-decision table, validation metrics and confusion counts, four worked cases, contribution record, confirmed team recommendation and embedded figures. Reading it does not require opening another notebook or evidence file.

The faculty handout at reference/CS_Accounting_Project_Handoutv2.pdf is the requirements authority. It specifies one integrated report package and one joint presentation. The seven detailed milestone notebooks retain the underlying work; they are checkpoints and supporting analysis, not seven additional final submissions.

## Current scope

M1–M4 contain the supplied-data analyses with documented provenance/timing limits. M5 has verified models and thresholds plus a participant-confirmed recommendation to retain the numerical submission and reserve narrative/LLM analysis for future work; exact extension benchmark/metric findings remain unverified. M6A preserves predictions for 339 observations per release. Outcome-based M6B follows reveal; current labeled error analysis is explicitly EVIDENCED — substituted (validation), without claiming a faculty waiver or predicting grades.

Existing collaboration is recorded. No new meeting, second graded collaboration artifact or replacement release is required by this review. The refreshed deck has 28 populated slides. The integrated report and slides include the December 1 A/B/C batches and the December 3 150-trial search. All 150 candidates failed the predeclared promotion gate. The best AP was 0.3622 against matched B29 0.3552. No new submission or replacement of the frozen project pair followed. Exact Ergun–Sefer benchmark numbers remain unverified; reproducibility/Ergun_Sefer_Source_Status.json records the primary-source access limit.

## Where things belong

| Location | Role |
| --- | --- |
| write_up/ | One overview, seven detailed notebooks and existing report/deck working exports |
| submission/ | Existing final-export copies and generated support ZIPs |
| Account_CS_data/, read-only/, reference/ | Supplied inputs, collaboration/bonus records and authority; preserve their contents |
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
