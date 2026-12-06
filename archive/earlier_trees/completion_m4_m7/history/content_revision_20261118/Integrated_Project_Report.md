# Financial reporting risk screening

Christopher Barker, Lydia Brannan and Sam Tracy
CSCI 330 and Accounting joint project
November 17, 2026

We study whether faculty-provided financial information can help screen firm-years for the supplied AAER-related outcome. The existing forest ranks validation observations better than the logistic baseline, but the original thresholds generate an excessive review workload. A training-derived threshold revision reduces alerts while missing more positives. A separate experiment with reconstructed ratios does not improve ranking, so we retain the original four-feature models rather than replace them without evidence. Blind predictions are preserved locally; genuine blind outcomes have not been supplied. This report therefore presents development evidence and the pre-reveal workflow, with final blind evaluation explicitly outstanding.

## 1 Research and literature synthesis

The research connects accounting constructs to a measurable screening task, rather than assuming that any unusual balance proves misconduct. We distinguish a paper’s exact variable from a related field in our dataset. The literature motivates the design; our supplied labels and validation results determine what we can report about this project.

### Beneish earnings manipulation

1 Prediction task. Detect earnings manipulation using accounting information.

2 Data and outcome. Compare identified manipulators, found through SEC actions or media, with Compustat controls around reporting violations.

3 Features. The 1999 model uses eight accounting ratios spanning receivables, margins, asset quality, growth and accrual measures.

4 Accounting rationale. Distorted balances and business pressures can accompany manipulation, while ordinary credit policy or investment may explain the same warning.

5 Project lesson. Financial statements can support screening, but a warning does not establish intent or wrongdoing. Published coefficients and cutoffs require the published definitions.

6 Transfer ideas. Compare receivables with sales activity, examine earnings quality, and review margin pressure. Our raw receivables amount is not DSRI; asset growth is not the asset-quality index. These are conceptual connections rather than a claimed M-score replication. [1]

### Dechow material accounting misstatements

1 Prediction task. Predict material accounting misstatements.

2 Data and outcome. The study links AAER-related misstatements with financial data; enforcement selection and undiscovered cases limit interpretation.

3 Features. Financial-statement Model 1 includes RSST accruals, receivables and inventory changes, soft assets, cash-sales change, ROA change and issuance.

4 Accounting rationale. Accrual quality, asset composition and financial performance may signal reporting-risk incentives or distortions.

5 Project lesson. The F-score scales an estimated probability relative to unconditional misstatement frequency. It is distinct from classification F1, and a threshold involves error and investigation-cost tradeoffs.

6 Transfer ideas. Audit accrual construction, examine receivables/inventory changes, and distinguish profitability levels from changes. Supplied accruals and ROA are not certified replicas of RSST accruals or ROA change. [2]

### Bao machine learning design

1 Prediction task. Predict enforcement-linked accounting fraud at the firm-year level.

2 Data and outcome. The study uses financial-statement information and enforcement-derived fraud labels. Observed nonfraud does not prove the absence of misconduct.

3 Features and models. It compares 28 raw financial inputs with ratio-based approaches. RUSBoost combines randomized undersampling and boosted trees; it is different from our forest.

4 Accounting rationale. Financial magnitudes and their conditional patterns may preserve information that a restricted ratio list omits. This motivates testing representations, not assuming that either raw levels or ratios must win.

5 Project lesson. The study separates historical training, validation and testing and evaluates overall ranking and top-list ordering. Its correction shows why implementation and serial-firm handling can change conclusions.

6 Transfer ideas. Keep an interpretable baseline, compare flexible modeling with common evaluation rules, and audit repeated firms plus information availability. The existing M1 notebook separately answers the eight CS reading questions. [3]

The 2022 erratum corrects a serial-fraud recoding error. For 2003–2008, RUSBoost AUC is 0.7228 and NDCG is 0.0237, while ratio-logit NDCG is 0.0273. All eight AUC/NDCG entries in our earlier comparison match the corrected table. Better overall ranking therefore does not establish better ordering at the narrow investigation cutoff. We use the corrected comparison rather than repeat the original broad superiority claim. [4]

### Selected methodology reference

1 Task and unit. Breiman studies general supervised classification and regression, rather than a financial-reporting-specific outcome.

2 Inputs and labels. Predictors and outcomes depend on the experimental dataset; the paper does not define our AAER-related target.

3 Models and rationale. Randomized tree ensembles aggregate predictions. Tree strength and dependence affect generalization, giving a meaningful flexible comparison with logistic regression.

4 Data separation. Bootstrap samples support out-of-bag error estimation, alongside empirical prediction-error comparisons.

5 Imbalance and leakage. The general method does not resolve our enforcement-label selection, repeated-company leakage or rare-positive review tradeoff. Our implementation uses grouped validation and training-only class-weight searches.

6 Metrics. The paper examines generalization/prediction error and importance. Our project additionally needs precision, recall, F1 and AUROC under the handout.

7 Limitations. A general forest result cannot establish our historical feature availability, label validity or population transfer.

8 Adopt or reject. Adopt a forest as the alternative model; retain company-separated validation and the common blind test rather than replace them with ordinary out-of-bag error. [5]

### Shared language model extension

The accessible Ergun–Sefer publisher abstract describes DeepFraud using temporal MD&A paragraph embeddings, an LSTM, word-frequency trajectories and financial ratios. It reports average improvement against competing approaches, but the accessible preview does not establish the detailed benchmark/metric tables. A metric-specific comparison remains unverified in the accessible source. [6]

Our proposed extension would add disclosure context beyond structured balances. Narrative explanations may help interpret reporting risk, while templated language or unsupported text generation could mislead. Technical costs include text-version control, historical alignment and a more complex model. We recommend retaining the structured-data workflow for this project and considering narrative analysis later. This recommendation is a draft: the detailed source check and recorded joint extension judgment remain incomplete. An LLM implementation is not required by the handout.

| Literature construct | Project application | Important distinction |
| --- | --- | --- |
| Receivables and activity | Retain team receivables candidate; test a transparent receivables/revenue ratio | Raw amount and DSRI are different |
| Accrual quality | Retain supplied accruals; separately test a rebuilt earnings/cash gap | Rebuilt gap does not reproduce RSST |
| Profitability | Inspect supplied ROA and a separately named ending-assets ratio | ROA level differs from ROA change |
| Flexible modeling | Compare logistic regression with a forest | Forest differs from Bao RUSBoost |

## 2 Outcome and label design

The observation is one company in one fiscal year. The training file has unique observation IDs and unique CIK/fiscal-year pairs. The supplied target is AAER_related. The team’s dictionary describes 1 as a firm-year linked to an AAER affected reporting period and 0 as a matched-control firm-year. Missing or invalid labels are unknown and must not become zeros. We preserve faculty-supplied labels instead of reconstructing years from company identity or filing dates. [7]

An accounting error is unintentional; a material misstatement is consequential to users; a restatement revises previously reported statements; fraud involves intent; enforcement is regulatory action. These categories overlap but are not interchangeable. A positive prediction supports further review, not a legal or accounting verdict. A supplied zero cannot establish the absence of misconduct.

The 24.75% training positive rate reflects the supplied case/control sample composition. It is not an estimate of population fraud prevalence. Even if sensitivity and false-positive rate transferred unchanged, precision would vary with prevalence: precision equals sensitivity × prevalence divided by sensitivity × prevalence plus false-positive rate × (1 − prevalence). The matching mechanism is not fully documented, so we cannot infer that matching removes all size-related predictive information or guarantees probability calibration. Validation precision applies to this validation sample, not automatically to an issuer population.

The team homework explicitly leaves several rules open: multi-year violation boundaries, exact control matching, non-accounting AAER inclusion, control contamination and original-versus-restated filing versions. We document those gaps rather than invent exclusions. No financial-sector, utility or reveal-year exclusion was introduced. Delayed enforcement, selective investigation and undiscovered cases can affect both learning and measured errors. [7]

Our current working rule is to retain the faculty-provided firm-year population and labels exactly as supplied. We do not extend positive labels to other years, infer control matching from financial similarity, invent an industry exclusion or treat an amended filing as an original filing. This is an explicit analysis convention pending authoritative details, not a claim that missing faculty facts have been verified. The prepared decision request states proposed defaults and records no response or approval from silence.

## 3 Feature design and accounting rationale

The November 5 workshop records the preliminary KEEP set accounts_receivable, asset_growth, roa and accruals. It also records dropping total_assets, gross_margin and inventory from that preliminary model discussion. Only the assets row contains the explicit reason “overall company size”; other blank reason fields remain blank in our transcription. The complete 31-field decision matrix separates recorded team choices, technical interpretation and new proposals. A later experiment with a dropped field is documented as an alternative, not attributed to the workshop. [7]

| Selected field | Direction hypothesis | Our analytical rationale | Legitimate alternative or scope |
| --- | --- | --- | --- |
| Accounts receivable | + conditional | Higher receivables intensity may merit recognition/collection review | Credit terms and company size; no universal raw-level sign |
| Asset growth | + | Rapid expansion may add financing or recognition concerns | Acquisition, investment or small prior denominator |
| ROA | − pressure hypothesis | Lower profitability may increase pressure; high reported earnings can suggest a competing mechanism | Industry, asset mix and unresolved formula |
| Accruals | + conditional | Higher income-increasing accruals may merit earnings-quality review | Working-capital timing; sign/scaling definition unresolved |

Signs are interpretation hypotheses, not fitted coefficients, measured causal effects or monotonic model constraints. The 31-field matrix now has a signed hypothesis, its scope and a separate analytical accounting rationale for every field. Recorded workshop reasons are preserved in their own column; new explanations are not attributed to an unrecorded team discussion. Observed training correlations are separate descriptive evidence, not a feature-selection rule.

Training profiles cover missingness, zeros, signs, quantiles, extremes and correlated pairs. Pearson and Spearman comparisons can differ markedly, so correlation flags prompt review rather than automatic deletion. We retain meaningful negatives, leave missing values missing and fit later preprocessing within training folds. Identifiers and the target stay outside the named feature allowlist.

Direct formula checks found ending-assets ROA agreement on 10.86% of 1,252 testable rows, unscaled net-income-minus-operating-cash-flow agreement with supplied accruals on 0.24% of 1,248 rows, and asset-growth agreement on all 360 testable consecutive-year pairs. These checks expose definition/source differences; they do not prove extraction errors or justify overwriting the supplied columns.

The new six-feature experiment explicitly constructs receivables/revenue, an earnings-cash gap/ending-assets ratio, gross-profit/revenue, inventory/revenue and net-income/ending-assets, while retaining supplied asset growth. Ratios require positive finite denominators; undefined values remain missing. Training-fitted clipping limits the influence of very small positive denominators. These are transparent project constructs, not a claimed M-score or F-score replication.

## 4 Data timing and model development

| Split | Observations | Firms | Positives | Years |
| --- | --- | --- | --- | --- |
| Train | 1,309 | 848 | 324 (24.75%) | 2009–2018 |
| Validation | 277 | 180 | 76 (27.44%) | 2009–2018 |

Training and validation contain no overlapping companies and no duplicate firm-years. Because calendar years overlap, validation measures transfer to different companies in the same broad period; it is not a future-year test. The selected snapshot task estimates association with the supplied label. Actual historical feature availability and label-discovery dates remain unverified. We cannot claim a live prediction system from this retrospective design.

Exact-prior-year sensitivity uses the same company and immediately preceding fiscal year, not the previous available row. It retains 363 training and 68 validation observations after missing-history and relative-reference-date checks. Validation prevalence rises to 47.06%, so its metrics cannot be compared with the full sample as a controlled effect of lagging. One training source-reference date occurs after its target reference. A fiscal lag alone does not prove public availability before a prediction cutoff.

The original models use the same four named features and five company-grouped folds. The pipeline selects fields, converts nonfinite values to missing, fits 1st/99th-percentile clipping, median imputation with missing indicators, and scaling inside fitting folds. Logistic regression supplies the interpretable additive baseline; the 200-tree forest expresses conditional splits. Both searches use average precision. Logistic tests 10 settings; forest tests 12 sampled settings. The original training-OOF maximum-F1 rule chose thresholds 0.19 and 0.17.

The new ratio experiment uses five outer company-grouped folds and three inner company-grouped folds. Inner searches test eight settings per model. Logistic varies C and class weighting; the 120-tree forest varies depth, minimum leaf size and class weighting. Both models share observations, feature construction, folds and metric definitions. Numeric thresholds come from the 90th percentile of nested training-OOF scores under a declared 10% training alert-budget scenario. That is an engineering scenario, not an established cost optimum or a guarantee of future alert volume.

| Validation model | Average precision | AUROC | Precision | Recall |
| --- | --- | --- | --- | --- |
| Original four-feature logistic | 0.3840 | 0.5810 | 0.2744 | 1.0000 |
| Original four-feature forest | 0.4555 | 0.6400 | 0.2706 | 0.9079 |
| New six-feature logistic | 0.3102 | 0.4808 | 0.6667 | 0.0526 |
| New six-feature forest | 0.3839 | 0.5804 | 0.0000 | 0.0000 |

The ratio experiment does not improve validation ranking. Its logistic model finds only four of 76 positives; its forest flags no validation row at its training-derived threshold. High logistic precision comes from only six alerts and must not hide low recall. We therefore preserve the original models. The experiment changed both feature representation and threshold protocol, so it does not isolate a causal feature effect.

The supplied X values describe the same fiscal year as the affected-period label. With held-out validation firms, this is out-of-sample contemporaneous classification, not in-sample fitting and not an established early-warning forecast. A prospective claim requires a declared cutoff and evidence that each input version was available before it. Prior-year features are one possible design; a t−1 lag alone does not prove public availability. We therefore retain the retrospective task and make the forecasting limitation explicit.

### Review workload and threshold revision

The original logistic flags every validation row, and the original forest flags 255 of 277. An always-positive baseline has the same F1 as the original logistic. To examine a more limited workload, we also keep the original fitted models and derive scalar thresholds from the 90th percentile of training OOF scores with their existing training-selected settings. This threshold sensitivity is development evidence; its OOF scores reuse previously selected parameters and are not an unbiased nested estimate.

| Original model | Policy | Flags | Precision | Recall | TP FP FN TN |
| --- | --- | --- | --- | --- | --- |
| Logistic | Original max F1 | 277 | 27.4% | 100.0% | 76 201 0 0 |
| Forest | Original max F1 | 255 | 27.1% | 90.8% | 69 186 7 15 |
| Logistic | Training 90th percentile | 26 | 38.5% | 13.2% | 10 16 66 185 |
| Forest | Training 90th percentile | 23 | 60.9% | 18.4% | 14 9 62 192 |

The forest’s limited-alert scenario reduces false alerts from 186 to nine but misses 62 positives. That is a workload/coverage tradeoff, not an overall success claim. A separate top-10% ranked validation queue reviews exactly 28 rows and finds 17 positives, but a ranked worklist is not the same decision rule as a fixed probability threshold. We keep those results separate.

## 5 Blind predictions and error analysis

The original snapshot release and its 339-row prediction file remain unchanged. A separately named pre-reveal capacity revision retains the same fitted models and features, with training-derived thresholds of 0.3594106015 and 0.3325773186. Both revision thresholds were fixed before its new prediction run. The revision records that earlier blind scores already existed; no outcome labels or external submission had been recorded. It is therefore a disclosed pre-reveal revision, not a claim that this was the first untouched model specification.

The revised release preserves its own 339-row blind prediction file, timestamp, input hash, model hashes and configuration hash. Neither model is refitted during scoring. The supplied blind schema omits CIK, so observation IDs support alignment but company-level blind checks cannot be claimed. The separate future_blind_test_features.csv is documented and held outside model selection; no instructor-specific use for that file is inferred from its presence alone.

We have not supplied genuine blind metrics because the dataset archive contains no revealed outcome labels. Local prediction preservation does not establish submission through the course channel. After actual submission and genuine reveal, the reusable evaluator aligns observation IDs, verifies hashes and calculates precision, recall, F1, AUROC, average precision and confusion counts without refitting. Actual TP/TN/FP/FN case interpretation must use those outcomes and authorized accounting evidence.

Development examples illustrate the interpretation task only. Under the original forest threshold, OBS000266 is a false negative, OBS000581 a false positive, OBS000632 a true negative and OBS000023 a true positive. A low score explains a classification relative to a threshold; it does not establish the accounting cause. Missing receivables, distress or ordinary business variation are questions for case review, not conclusions generated from the error type. These examples are not blind results.

Company identity is withheld in the blind file. After genuine reveal, case explanations will rest on each observation’s supplied financial patterns rather than independently verified company case facts. The reveal adapter attaches those values only after checking the original input hash, lists possible mechanisms and legitimate alternatives as hypotheses, and leaves the actual Accounting review incomplete. If a frozen model has no case of a given type, we will report that absence rather than fabricate an example.

## 6 Collaboration and individual contributions

The November 5 worksheet records a joint feature discussion. The team compared technical screening with accounting meaning, retained four preliminary candidates and considered disputed alternatives. Lydia Brannan and Sam Tracy supplied the November 12 Accounting homework on outcome distinctions, labeling limits and feature reasoning. Christopher Barker’s CS notebooks supply the research brief, structural checks and technical profiles. The retained workshop and homework records support these attributed contributions. [7]

The final presentation links the target and accounting rationale to the modeling evidence. Every member’s substantive speaking role and ability to explain the target, major features, model logic and an error are requirements of the final defense. The contribution record supports the work already documented; the presentation event itself is not established by a completed template.

The dated contribution log below records activities within two retained team artifacts. Repeated dates describe the same workshop or homework, not invented additional meetings. Collaboration completion is accepted from the user’s confirmation; the log attributes only work supported by the records.

| Date and event | Recorded work | Attribution and evidence |
| --- | --- | --- |
| Nov 5 workshop | Compared CS and Accounting candidate lists | Named team worksheet; unnamed.webp |
| Nov 5 same workshop | Recorded KEEP 10 25 32 39 | Team decision sheet; unnamed-2.webp |
| Nov 5 same workshop | Recorded need to check how variables work together | Exit ticket; unnamed-2.webp |
| Nov 12 homework | Prepared outcome distinctions and label limitations | Lydia Brannan and Sam Tracy; Part A |
| Nov 12 same homework | Prepared feature recommendations and methodological checks | Lydia Brannan and Sam Tracy; Parts B and C |

The proposed speaking plan gives Christopher Barker the labels and feature rationale, Lydia Brannan the pipeline/model and workload comparison, and Sam Tracy the timing, blind workflow, errors and conclusions. These are proposed substantive roles rather than a claim that a rehearsal or defense occurred. The per-person checklist asks every member to explain Y, major X fields, model logic and one actual error; it does not presume that only one discipline needs that preparation.

## 7 Integrated conclusions and limitations

The current evidence supports a reproducible retrospective comparison, not a fraud verdict or verified historical forecast. The forest ranks this validation sample better than the logistic baseline, while both original thresholds create too much work for a limited review process. Reconstructed ratios do not automatically improve performance. A stricter training-derived threshold substantially reduces workload but misses many supplied positives. We retain that tradeoff explicitly.

The case/control sample limits population interpretation. Uncertain source versions, mismatched formulas, missingness, repeated firms and unverified historical label availability also limit conclusions. Final blind performance and representative blind errors remain unavailable until genuine outcomes are revealed. The complete final submission requires those results in this integrated report and joint slide deck, followed by the actual course defense.

## Reproducibility appendix

Run from the project root with the pinned requirements. Existing source data, read-only team materials, original notebooks, frozen models and prior predictions remain preserved. Reproduction code rejects existing output directories rather than silently overwriting evidence. Source hashes, model hashes, selected parameters, OOF thresholds and saved outer-fold assignments accompany the revision.

Tests: python3 -m unittest -v test_risk_workflow
Revision tests: python3 -m unittest discover -s revision_20261117 -p test_business_models.py -v
New development run: python3 revision_20261117/business_models.py --project . --out artifacts/NEW_ratio_run
Workload scenarios: python3 revision_20261117/capacity_analysis.py --project . --out artifacts/NEW_capacity_run

After genuine reveal, use the evaluator copied inside the chosen release. For the capacity revision: python3 revision_20261117/capacity_release/snapshot_blind_workflow.py reveal --project . --release revision_20261117/capacity_release --submission revision_20261117/capacity_blind_submission --input PATH_TO_GENUINE_LABELS.csv --out revision_20261117/blind_reveal. Do not replace genuine labels with examples, guessed values or training outcomes.

Supporting materials: Feature_Decision_Matrix.csv, Workshop_Decisions_Transcribed.csv, development/validation_metrics.csv, development/outer_fold_assignments.csv, capacity_evidence/review_policy_comparison.csv, Blind_Input_Plan.json, the release manifests and prediction receipts. Requirements are in the faculty handout. Course slides and demo1 supply examples, not additional project requirements or outcome labels.

Source-code repository: Code_Repository.bundle contains the committed local source snapshot. Repository_Manifest.json records the commit, and Code_Repository_README.md explains clone/verify steps. The supplied source archive is an alternative for readers without Git. No hosted URL or remote publication is claimed. Supporting faculty data remain the original course inputs; the frozen release and preserved predictions accompany the report package.

## References

[1] Beneish, M. D. (1999). The Detection of Earnings Manipulation. Financial Analysts Journal, 55(5), 24–36. https://doi.org/10.2469/faj.v55.n5.2296

[2] Dechow, P. M., Ge, W., Larson, C. R., and Sloan, R. G. (2011). Predicting Material Accounting Misstatements. Contemporary Accounting Research, 28, 17–82. https://doi.org/10.1111/j.1911-3846.2010.01041.x

[3] Bao, Y., Ke, B., Li, B., Yu, Y. J., and Zhang, J. (2020). Detecting Accounting Fraud in Publicly Traded U.S. Firms Using a Machine Learning Approach. Journal of Accounting Research, 58, 199–235. https://doi.org/10.1111/1475-679X.12292

[4] Erratum (2022). Journal of Accounting Research, 60, 1635–1646. Table 1 Panel B. https://doi.org/10.1111/1475-679X.12454

[5] Breiman, L. (2001). Random Forests. Machine Learning, 45, 5–32. https://doi.org/10.1023/A:1010933404324

[6] Ergun, Z. E., and Sefer, E. (2025). Financial Statement Fraud Detection via Large Language Models. Intelligent Systems in Accounting, Finance and Management, 32(4), e70021. Publisher abstract/preview only. https://doi.org/10.1002/isaf.70021

[7] Faculty project handout; Team 5 November 5 workshop photographs; Lydia Brannan and Sam Tracy, Accounting M2/M3 Homework, November 12, 2026; team Pre-Thursday Discussion matrix. Original files retained in read-only/.
