# CS330 ML Competition — example submission

A complete, working baseline you can submit as-is and then improve.

| File | Purpose |
|---|---|
| `train.py` | Trains a gradient-boosted tree model on `train.csv`, reports validation AUPRC, refits on train + validation and saves `model.joblib`. |
| `predict.py` | The required prediction script (standard interface below). |
| `model.joblib` | The trained baseline model (scikit-learn 1.7.2). |
| `check_submission.py` | Checks a predictions file with the same format rules the server uses. |
| `evaluate.py` | Scores a predictions file against labelled rows (AUPRC, exactly as the server computes it). |
| `requirements.txt` | The exact package versions on the evaluation server. |
| `sample_train.csv`, `sample_validation.csv` | A small sample (300 + 100 rows) of the training data, so `train.py` runs even before you set up `student_data`. Not enough for a real model. |
| `sample_input.csv` | The first 20 rows of `blind_test_features.csv` (input format). |
| `sample_predictions.csv` | What `predict.py` writes for `sample_input.csv` (output format). |

## 1. Set up the same environment as the server

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Use Python 3.12 and these exact versions. A model pickled with a different
scikit-learn / XGBoost / LightGBM version may fail to load on the server.

## 2. Train

Give `train.py` the training file, the validation file and where to save
the model. Use the full files from your `student_data` folder, or any labelled
files you make yourself (your own split, extra features, ...):

```bash
python train.py --train /path/to/student_data/train.csv \
                --validation /path/to/student_data/validation.csv \
                --output model.joblib
```

Run `python train.py` with no arguments to try the pipeline on the small
bundled `sample_train.csv` / `sample_validation.csv`. That model is only for
checking that everything runs, and it **overwrites `model.joblib`**: retrain
on the full data (or save the sample model elsewhere with
`--output sample_model.joblib`) before you submit.

In the commands below, replace `/path/to/student_data` with your folder.

## 3. Predict (the exact command the server runs)

```bash
python predict.py --input sample_input.csv --model model.joblib --output predictions.csv
python predict.py --input /path/to/student_data/blind_test_features.csv --model model.joblib --output predictions.csv
python check_submission.py predictions.csv /path/to/student_data/blind_test_features.csv
```

On the server the paths are `--input /data/test_features.csv`,
`--model /submission/model.joblib` and `--output /output/predictions.csv`, and
the working directory is your submission folder, so `predict.py` can import
helper modules you include next to it.

The server's input combines **both** blind-test files (unseen companies and
future years). Your script must not assume a particular row count or order.

## 4. Output format

```
observation_id,predicted_probability
BT0001,0.183400
```

One row per input row; every `observation_id` exactly once; probabilities
finite and in [0, 1]. An optional `predicted_class` column is ignored.

## 5. Package and submit

```bash
zip -r my_submission.zip predict.py model.joblib      # plus any helper .py files
```

Upload the ZIP on the **Submit** page. `predict.py` must be at the top level
of the ZIP (or inside one wrapping folder). Limits: 100 MB compressed, 300 MB
extracted; no symlinks, hidden files or compiled extensions.

## Evaluation environment

* Python 3.12 with only the packages in `requirements.txt`
* 2 CPU cores, 4 GB RAM, 120 seconds, no GPU
* **No network access**; nothing can be installed
* `/submission` (your files) and `/data` are read-only; write only to `--output` (and `/tmp`)

## Ideas for improving the baseline

* Engineer features from the raw EDGAR variables (see `data_dictionary.csv`), e.g. alternative accrual measures or industry-relative ratios.
* Tune hyper-parameters with cross-validation grouped by company (`CIK`) so the same firm is never in both folds.
* Try XGBoost or LightGBM (both available on the server), or calibrated ensembles.
* Watch for overfitting to the public leaderboard: final rankings use a separate private subset.

## Measuring AUPRC yourself

The competition is ranked by AUPRC: scikit-learn's `average_precision_score`
on predicted probabilities. A model with no skill scores the positive rate
(about 0.25), not 0.5.

```python
from sklearn.metrics import average_precision_score
p = model.predict_proba(X_val)[:, 1]      # probabilities, not model.predict()
print(average_precision_score(y_val, p))
```

To score a predictions file written by `predict.py`:

```bash
python evaluate.py val_predictions.csv /path/to/student_data/validation.csv
```

Only score rows the model was not trained on. The shipped `model.joblib` is
refit on train + validation, so its validation score is meaningless. For a
reliable estimate use cross-validation grouped by company (`GroupKFold` on
`CIK`); the website's "How to submit" page has the full code.
