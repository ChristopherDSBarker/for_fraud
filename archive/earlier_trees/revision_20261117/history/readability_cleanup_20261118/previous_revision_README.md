# Financial reporting risk implementation revision

Read the integrated report first. It is the project manuscript; this README contains the work instructions. The report is one text supplied in editable Word, PDF and Markdown formats. Earlier work logs are historical material, not an additional final report.

## What this revision implements

- A complete 31-field review and faithful transcription of the seven explicit workshop decisions. Blank recorded reasons remain blank rather than becoming invented team statements.
- A tested six-feature ratio alternative with nested company-grouped tuning, saved folds, searches, metrics and models. It did not beat the original forest's validation ranking, so original models remain preserved.
- A threshold-only capacity scenario using the original models and scalar cutoffs from training OOF scores. The forest flags 23/277 validation rows, precision 60.9%, recall 18.4%. This is a severe workload/coverage tradeoff, not an overall improvement claim.
- A separately locked pre-reveal threshold revision and 339 new preserved primary-blind predictions. Original locks and predictions remain unchanged. Earlier blind scores are disclosed. No genuine labels were used, and no external submission occurred.
- A clean seven-section report with research synthesis, the matched-control prevalence caveat, methods, actual development results and explicit remaining limits.
- A 72-line evidence map matching both handout rubrics. It assigns no estimated grade and does not label unfinished outcomes complete.

## Reuse from the project root

```bash
python3 -m unittest discover -s revision_20261117 -p 'test_business_models.py' -v
python3 revision_20261117/business_models.py --project . --out artifacts/NEW_ratio_experiment
python3 revision_20261117/capacity_analysis.py --project . --out artifacts/NEW_capacity_analysis
```

The development commands fit models and write NEW evidence folders. They do not modify old models or read blind data. Do not use them to optimize after genuine blind reveal. Use the pinned project requirements for modeling. The fitted new candidate uses a stable `business_models` module identity and selects raw fields by name.

The capacity revision evaluator is already copied inside its lock:

```bash
python3 revision_20261117/capacity_release/snapshot_blind_workflow.py reveal \
  --project . \
  --release revision_20261117/capacity_release \
  --submission revision_20261117/capacity_blind_submission \
  --input PATH_TO_GENUINE_LABELS.csv \
  --out revision_20261117/blind_reveal
```

It checks hashes, aligns all prediction IDs, computes metrics without refitting and refuses to overwrite a previous reveal. Do not manufacture labels from examples or from the model itself.

## From how to do it to completed work

| Ask AI | Implemented answer | Common mistake |
| --- | --- | --- |
| Separate team decisions from new reasoning | Workshop_Decisions_Transcribed.csv and Feature_Decision_Matrix.csv | Invent a reason where the original row is blank |
| Evaluate normalized financial constructs fairly | Six-feature grouped nested experiment and saved results | Claim that ratios must improve performance |
| Define a review workload before seeing blind labels | Training-derived capacity thresholds, separately locked | Call a 10% scenario an established business cost optimum |
| Write a readable integrated study | Seven-section report with sources and actual findings | Put agent instructions or repeated progress logs in the manuscript |
| Show which rubric requirements have evidence | Handout_72_Criterion_Evidence.csv | Treat written/code evidence as proof of a real reveal or defense |

## What remains incomplete

The dataset has no revealed labels. Actual blind metrics and real case explanations therefore remain incomplete. The full Ergun–Sefer benchmark/metric review is limited by the accessible source, and an actual joint extension judgment is not invented. Exact faculty label rules, source versions and historical availability remain documented limitations. Collaboration is complete per the user's confirmation; submission through the course channel and the actual final defense are separate events not established by local files.

The primary file is blind_test_features.csv. The separate future_blind_test_features.csv is documented in Blind_Input_Plan.json and is not used for selection in this revision. No extra instructor designation is inferred.

## Preserved material

PROJECT_PLAYBOOK.md, read-only/, Account_CS_data/, original milestone notebooks, original fitted models and previous frozen predictions are preserved. No research-grade claim or new teammate participation is invented. The posted audit's grade estimate and causal claims about weak features are not adopted as established results.
