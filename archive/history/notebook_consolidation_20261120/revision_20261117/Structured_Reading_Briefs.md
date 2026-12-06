# Structured research brief coverage

The integrated report now presents the six core questions for each accounting paper and eight questions for the selected methodology reference. The original Bao notebook retains its eight-question CS brief.

## Beneish earnings manipulation

1 Prediction task. Detect earnings manipulation using accounting information.

2 Data and outcome. Compare identified manipulators, found through SEC actions or media, with Compustat controls around reporting violations.

3 Features. The 1999 model uses eight accounting ratios spanning receivables, margins, asset quality, growth and accrual measures.

4 Accounting rationale. Distorted balances and business pressures can accompany manipulation, while ordinary credit policy or investment may explain the same warning.

5 Project lesson. Financial statements can support screening, but a warning does not establish intent or wrongdoing. Published coefficients and cutoffs require the published definitions.

6 Transfer ideas. Compare receivables with sales activity, examine earnings quality, and review margin pressure. Our raw receivables amount is not DSRI; asset growth is not the asset-quality index. These are conceptual connections rather than a claimed M-score replication. [1]

## Dechow material accounting misstatements

1 Prediction task. Predict material accounting misstatements.

2 Data and outcome. The study links AAER-related misstatements with financial data; enforcement selection and undiscovered cases limit interpretation.

3 Features. Financial-statement Model 1 includes RSST accruals, receivables and inventory changes, soft assets, cash-sales change, ROA change and issuance.

4 Accounting rationale. Accrual quality, asset composition and financial performance may signal reporting-risk incentives or distortions.

5 Project lesson. The F-score scales an estimated probability relative to unconditional misstatement frequency. It is distinct from classification F1, and a threshold involves error and investigation-cost tradeoffs.

6 Transfer ideas. Audit accrual construction, examine receivables/inventory changes, and distinguish profitability levels from changes. Supplied accruals and ROA are not certified replicas of RSST accruals or ROA change. [2]

## Bao machine learning design

1 Prediction task. Predict enforcement-linked accounting fraud at the firm-year level.

2 Data and outcome. The study uses financial-statement information and enforcement-derived fraud labels. Observed nonfraud does not prove the absence of misconduct.

3 Features and models. It compares 28 raw financial inputs with ratio-based approaches. RUSBoost combines randomized undersampling and boosted trees; it is different from our forest.

4 Accounting rationale. Financial magnitudes and their conditional patterns may preserve information that a restricted ratio list omits. This motivates testing representations, not assuming that either raw levels or ratios must win.

5 Project lesson. The study separates historical training, validation and testing and evaluates overall ranking and top-list ordering. Its correction shows why implementation and serial-firm handling can change conclusions.

6 Transfer ideas. Keep an interpretable baseline, compare flexible modeling with common evaluation rules, and audit repeated firms plus information availability. The existing M1 notebook separately answers the eight CS reading questions. [3]

## Selected methodology reference

1 Task and unit. Breiman studies general supervised classification and regression, rather than a financial-reporting-specific outcome.

2 Inputs and labels. Predictors and outcomes depend on the experimental dataset; the paper does not define our AAER-related target.

3 Models and rationale. Randomized tree ensembles aggregate predictions. Tree strength and dependence affect generalization, giving a meaningful flexible comparison with logistic regression.

4 Data separation. Bootstrap samples support out-of-bag error estimation, alongside empirical prediction-error comparisons.

5 Imbalance and leakage. The general method does not resolve our enforcement-label selection, repeated-company leakage or rare-positive review tradeoff. Our implementation uses grouped validation and training-only class-weight searches.

6 Metrics. The paper examines generalization/prediction error and importance. Our project additionally needs precision, recall, F1 and AUROC under the handout.

7 Limitations. A general forest result cannot establish our historical feature availability, label validity or population transfer.

8 Adopt or reject. Adopt a forest as the alternative model; retain company-separated validation and the common blind test rather than replace them with ordinary out-of-bag error. [5]

## Shared extension boundary

Extension_Claim_Verification.csv and Extension_Reading_Worksheet.md contain the verified abstract claims and unverified metric/benchmark items. A proposed judgment is not recorded as an actual joint decision.
