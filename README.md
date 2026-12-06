# Financial reporting risk screening

This project compares a four-feature logistic regression and a random forest for ranking firm-years for review. The two models share company-grouped validation folds. The saved configuration records the features, preprocessing, seed, model selection and threshold policies. The original and capacity releases have separate snapshot locks.

| Model | Validation average precision | Public blind average precision |
| --- | ---: | ---: |
| Logistic regression | 0.3840 | 0.3063 |
| Random forest | 0.4555 | 0.3025 |

The public service scored a 302-row subset. Its 0.50 classification cutoff differs from the original project cutoffs of 0.19 and 0.17. Model scores support review prioritization. See [public aggregate results](results/public_aggregate.json) for the reported metrics and derived confusion counts.

## Run the public checks

Use Python 3.9 and the pinned dependencies. No API credentials or course files are required for these checks.

```sh
python3.9 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-continuation.txt
python -B reproducibility/check_environment.py --strict
python -B -m unittest test_risk_workflow
python -B -m unittest discover -s reproducibility -p test_evaluate_preserved_blind.py
```

The unit tests use synthetic inputs. The saved search grids and aggregate metrics are included under `artifacts/m5_development/`, and the freeze manifests identify the exact serialized models and input hashes.

## Reproduce the original evidence with authorized inputs

Exact course-result reproduction requires the original course bundle, including the supplied data, frozen models, saved scores, and supporting artifacts. Obtain those files through the approved course channel. Keep them outside the Git checkout. The input inventory under `results/local_input_hashes.json` records the relative paths and SHA-256 fingerprints of the omitted files from the source and support manifests.

1. Extract the authorized source and supporting archives together into a separate local directory. Keep the original path layout and use the current Milestone 5 and 6 notebooks where available.
2. Use the pinned environment above. Open the overview at `write_up/milestone_all.ipynb` or run the saved-score verifier from the extracted directory.
3. Use the following command to verify saved validation results, preserved predictions, release locks, and other supplied evidence without refitting.

```sh
python -B reproducibility/verify_saved_work.py --skip-packages
```

Aggregate public results can be inspected without account access. Recalculating the service's blind metrics independently requires the matching outcome labels. The integrated report and presentation are maintained in the course handoff.
