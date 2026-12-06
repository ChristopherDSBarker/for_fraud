# Joint defense preparation — actual project evidence

Prepared answers for Christopher Barker, Lydia Brannan and Sam Tracy. Every member can use every answer; these are preparation materials, not evidence that a defense or knowledge check occurred. Collaboration completion is accepted from the user.

## 1. What are we predicting?

We estimate the supplied AAER_related firm-year label from four financial fields. The positive class is linked to an affected AAER reporting period under the supplied team description; the negative class is a supplied control. Enforcement, intentional fraud, a restatement and an accounting error are different concepts. A score supports review and cannot establish fraud.

Common mistake: treating 0 as proof of no misconduct or 1 as a complete legal finding.

## 2. What is one observation?

One company in one fiscal year. Training has 1,309 rows from 848 firms; validation has 277 rows from 180 firms. Both cover 2009–2018. Companies do not overlap across the development splits. Blind company identifiers are withheld, so observation-ID checks do not establish company separation for that set.

Common mistake: claiming the validation is a future-year forecast because the firms are separate.

## 3. Why these four predictors?

The workshop retained accounts_receivable, asset_growth, roa and accruals. Receivables can prompt recognition/collection questions; rapid growth can accompany financing or reporting pressure; weak profitability may increase pressure; income-increasing accruals may prompt earnings-quality review. Credit policy, acquisitions, ordinary losses and working-capital timing are legitimate alternatives. Directions are conditional hypotheses. Supplied ROA and accrual definitions do not consistently match the proposed reconstructions, so we preserve source values and disclose uncertainty.

Common mistake: calling raw receivables DSRI, or calling our accrual field RSST accruals without checking definitions.

## 4. How do the models differ?

Logistic regression combines the processed inputs additively on a log-odds scale. Its coefficients describe fitted conditional associations, affected by scaling and correlated fields. Random forest averages predictions from trees with conditional splits and interactions. Flexibility can capture patterns the baseline misses, but does not guarantee better performance or causal explanations.

Common mistake: interpreting importance or a coefficient as proof that changing a financial balance causes fraud.

## 5. How did we prevent computational leakage?

Named input selection keeps IDs and the outcome outside X. Five grouped folds keep a company's development observations together. Clipping, imputation, missing indicators and scaling are fitted inside the training pipeline. Both model searches share folds and average-precision scoring. Blind labels are absent. These safeguards do not establish which historical filing version was available at a real decision date.

Common mistake: equating leakage-safe fitting with independently verified point-in-time source availability.

## 6. What did tuning select?

The retained logistic uses C = 0.01 and no class weighting. The retained 200-tree forest uses maximum depth 6, minimum leaf size 10, sqrt feature sampling and no class weighting. The original search tested 10 logistic settings and 12 forest settings using development data. Read the locked manifest for the exact serialized configuration. A separate ratio experiment used a different search and was not promoted.

Common mistake: confusing the rejected 120-tree ratio experiment with the retained forest.

## 7. Which model performs better?

On the supplied validation sample, the original forest ranks better: AP 0.4555 and AUROC 0.6400, versus logistic AP 0.3840 and AUROC 0.5810. At the original thresholds, forest precision is 0.2706 and recall 0.9079. Logistic flags every validation row, yielding precision 0.2744 and recall 1.0. Ranking improvement does not mean good alert quality or established population usefulness. Genuine blind performance remains unknown.

Common mistake: choosing a single favorable metric and ignoring workload, prevalence and missed positives.

## 8. What is the capacity scenario?

With the same fitted models, fixed cutoffs derived from the 90th percentile of training OOF scores reduce alerts. Logistic flags 26 validation rows: TP 10, FP 16, FN 66, TN 185. Forest flags 23: TP 14, FP 9, FN 62, TN 192. Forest precision becomes 60.9% but recall falls to 18.4%. This is a declared training-budget scenario, not a business-cost optimum and not a guarantee of a future 10% alert rate. Earlier blind scores existed before this separate revision; that history is disclosed.

Common mistake: calling the revision a pristine first freeze, or reporting the capacity precision with the original threshold's recall.

## 9. What do TP, FP, FN and TN mean?

Relative to the supplied outcome and fixed cutoff: TP flags a supplied positive; FP flags a supplied negative; FN misses a supplied positive; TN leaves a supplied negative unflagged. FP may consume investigation capacity; FN may leave risk unreviewed. Neither error category establishes what caused the score or whether the supplied outcome completely describes reality.

Common mistake: claiming a TN proves honest reporting.

## 10. Explain an actual development error.

Under the original forest cutoff 0.17, OBS000266 (2011) is a false negative: supplied Y = 1 and score 0.1488. Receivables are missing and supplied ROA is −2.2197. The low score explains why the fixed rule misses it. Missing information, field-definition differences and model limitations are hypotheses to investigate; ordinary losses are a legitimate financial explanation for negative profitability. The actual accounting cause is not established. This is a validation case, not a blind case.

Common mistake: presenting this observation under the later capacity cutoff without specifying the policy, or inventing its company history.

## 11. Why not use the reconstructed ratios?

They did not improve validation ranking: ratio logistic AP 0.3102/AUROC 0.4808; ratio forest AP 0.3839/AUROC 0.5804. Their thresholds and feature representations both changed, so the comparison does not isolate the causal effect of ratios. We retain the original models and document the failed experiment rather than erase it.

Common mistake: assuming a theoretically attractive transformation must improve measured performance.

## 12. What would narrative text add?

MD&A can describe business conditions and management explanations absent from a numeric snapshot. A language model supplies text representations rather than our four numeric inputs. Temporal text needs historical versions, fixed representations and leakage controls. The assigned extension's abstract reports average improvement over broad method families; its exact benchmark/metric comparison remains unverified in available source access. The proposed recommendation is to consider narrative analysis as future work; a retained team adoption of that wording is not claimed.

Common mistake: borrowing results from a similarly titled paper or saying the handout requires building an LLM.

## 13. What remains before final project completion?

Actual course submission of the intended frozen prediction release, genuine label reveal, frozen evaluation, Accounting review of available TP/TN/FP/FN cases, integration of those results in the single report and joint deck, and the actual defense. The missing extension comparison and retained joint judgment also remain explicit. Detailed source/label uncertainties must remain visible in conclusions. The scripts prepare and support these activities; they do not certify that human events happened.
