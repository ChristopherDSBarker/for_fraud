# Reading the project diagrams

The three JPEGs are conceptual maps of the handout, not completion certificates. The preserved images have been visually inspected: labels and arrows are readable when opened at full size. Diagram 2 is very wide; zoom or use the text sequence below rather than shrinking it onto a report page.

- diagram1.jpeg: milestone sequence. M1 research -> M2 label -> M3 features -> M4 data/time -> M5 freeze -> M6A predictions -> M6B reveal/evaluation -> M7 defense. M6A/M6B are two parts of M6. There is no numbered M8 in the handout.
- diagram2.jpeg: artifacts and dependencies. Literature and faculty data inform labels and selected features; preprocessing and two models produce a frozen package. Blind inputs go through that package to preserved predictions. Genuine outcomes join those predictions only at evaluation. Contributions and evaluation feed one report package and one slide deck.
- diagram3.jpeg: cross-disciplinary responsibilities. Accounting meaning and CS implementation inform joint design; both models use common observation/feature/fold/metric rules, followed by prediction, reveal and interpretation.

In diagrams 1 and 3, the boxes AAER/restatement describe possible label concepts. Our actual target is the supplied AAER_related field; we did not add a restatement outcome. Lags/trends are design possibilities and a sensitivity study, not universal inputs to the retained four-feature snapshot model. Approved describes the intended joint process, not new approval evidence.

Current boundary: predictions are preserved locally. M6B adds label-based evaluation after outcome release. A capacity-threshold revision followed earlier blind scores and is disclosed separately from the original release. Neither an ideal arrow nor a saved lock resolves that chronology. No arrow returns revealed outcomes to feature selection, thresholding or model fitting.

## Actual processing pipeline in plain text

Development train rows -> select accounts_receivable, asset_growth, roa, accruals -> learn clipping bounds -> learn median fills and missing flags -> learn scaling -> fit logistic regression OR random forest inside the same company-grouped folds -> choose settings and training-derived cutoffs -> save complete pipelines.

Saved pipeline + held-out validation rows -> saved scores -> fixed cutoff -> flags -> compare with known validation Y.

Saved frozen pipeline + blind X -> preserved scores/flags -> wait for genuine Y -> align complete observation IDs -> verify hashes/cutoffs -> calculate metrics/errors without fitting.

All arrows show the order of data use, not additional models to implement. See the existing walkthrough notebook for file locations, measured results and reproducible checks.
