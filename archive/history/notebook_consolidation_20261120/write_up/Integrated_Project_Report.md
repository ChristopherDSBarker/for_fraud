# Financial reporting risk screening

Christopher Barker, Lydia Brannan and Sam Tracy
CSCI 330 and Accounting joint project
November 18, 2026
Readability and diagnostic update: November 20, 2026

We study whether faculty-provided financial information can help screen firm-years for the supplied AAER-related outcome. The existing forest ranks validation observations better than the logistic baseline, but the original thresholds generate an excessive review workload. A training-derived threshold revision reduces alerts while missing more positives. A separate experiment with reconstructed ratios does not improve ranking, so we retain the original four-feature models rather than replace them without evidence. Blind predictions are preserved locally; genuine blind outcomes have not been supplied. This report therefore presents development evidence and the pre-reveal workflow, with final blind evaluation explicitly outstanding.

### Key findings

• Forest ranks validation better: AP 0.4555 versus logistic 0.3840.
• Original cutoffs flag 277/277 logistic and 255/277 forest rows.
• Capacity cutoffs reduce alerts to 26 and 23, but miss 66 and 62 positives.
• Rebuilt ratios do not improve validation ranking.
• Blind scores are preserved; genuine outcome performance is unknown.

> **Scope of claims.** Evidenced by supplied records: the November 5 workshop, the November 12 Accounting homework, the supplied dataset, and the outputs reproduced in this repository. Not claimed: that team members personally reviewed this report after November 18, that the team adopted the extension recommendation, or that a rehearsal or defense occurred. Not measurable: blind performance, because outcomes were not released; the frozen artifacts and the evaluation protocol for that measurement are preserved in §5.

### Reading the study

This report follows one screening study from research to preserved predictions. X means the four financial inputs; Y means the supplied AAER_related outcome. A firm-year is one company in one fiscal year. An AAER is an SEC Accounting and Auditing Enforcement Release; an associated period is not itself a fraud verdict. A score ranks concern, while a threshold converts a score into a review flag. Validation has known labels and different companies from training; blind labels are still withheld.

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

The accessible Ergun–Sefer publisher abstract reports average improvement over machine-learning methods, deep time-series models and conventional word-frequency approaches. It provides no metric, magnitude or per-benchmark results table. Our source-verification finding is therefore qualitative: improvement is reported, while the metric-specific comparison cannot be verified from the accessible text. We make no numerical superiority claim. Narrative inputs may add context to financial balances; historical version alignment, representation stability and computational dependencies add technical risks. [6]

Narrative text could add operating context, but cannot repair incomplete AAER labels. Historical text alignment and fixed representation dependencies add cost and reproducibility risks. We recommend retaining the structured-data project and treating text as future work. A prediction from language or financial data is a screening signal, not proof of fraud: it does not establish intent and can reflect legitimate business conditions. This is the written recommendation; an adopted team judgment is not recorded in the supplied workshop/homework. An LLM implementation is not required.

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

Our operational rule is to preserve all supplied firm-years and their labels, apply no additional industry or case-year exclusions, and never convert an unknown label to zero. The supplied 1 marks association with an AAER-affected reporting period, not an enforcement announcement date; 0 marks a supplied matched control. Contemporaneous features make this retrospective classification; company-disjoint validation remains out of sample. A prospective version would need a declared decision cutoff and verified input availability. Exact-prior-year sensitivity retains 363 training rows (131 positives, 36.09%) and 68 validation rows (32 positives, 47.06%), versus full-training prevalence 24.75%. The change in population limits comparison; a fiscal lag alone does not prove historical availability.

## 3 Feature design and accounting rationale

Our analytical rationale links receivables to collection and recognition questions, asset growth to expansion pressure, ROA to profitability pressure, and accruals to earnings quality; each has legitimate business alternatives and measurement limits. The November 5 workshop supplies the preliminary KEEP set accounts_receivable, asset_growth, roa and accruals. Its photographs record dropping total_assets, gross_margin and inventory, with blank reasons preserved in the photo transcription. The separate Accounting_M3_Feature_Decision_Matrix.pdf supplies additional written reasons: inventory was set aside to explore another feature, total_assets in favor of asset growth, and gross_margin in favor of other variables. These are different source records, not evidence that the later written reasons were spoken at the workshop. [7]

| Selected field | Direction hypothesis | Our analytical rationale | Legitimate alternative or scope |
| --- | --- | --- | --- |
| Accounts receivable | + conditional | Higher receivables intensity may merit recognition/collection review | Credit terms and company size; no universal raw-level sign |
| Asset growth | + | Rapid expansion may add financing or recognition concerns | Acquisition, investment or small prior denominator |
| ROA | − pressure hypothesis | Lower profitability may increase pressure; high reported earnings can suggest a competing mechanism | Industry, asset mix and unresolved formula |
| Accruals | + conditional | Higher income-increasing accruals may merit earnings-quality review | Working-capital timing; sign/scaling definition unresolved |

Signs are interpretation hypotheses, not fitted coefficients, measured causal effects or monotonic model constraints. The 31-field matrix now has a signed hypothesis, its scope and a separate analytical accounting rationale for every field. Recorded workshop reasons are preserved in their own column; new explanations are not attributed to an unrecorded team discussion. Observed training correlations are separate descriptive evidence, not a feature-selection rule. The new paper columns distinguish exact named items, formula components, related constructs and no direct counterpart. Source definitions are Beneish Table 2, Dechow Table 3 and Bao Table 2 with its ratio discussion; no code asserts that a supplied column reproduces a paper formula. The retained asset-growth field is our business-pressure measure, not AQI or SGI. Dechow uses asset growth inside abnormal employee growth, not as the same standalone predictor. Current-ratio fields have no direct counterpart in these reviewed definitions and are not retained. [1–3]

Training profiles cover missingness, zeros, signs, quantiles, extremes and correlated pairs. Pearson and Spearman comparisons can differ markedly, so correlation flags prompt review rather than automatic deletion. We retain meaningful negatives, leave missing values missing and fit later preprocessing within training folds. Identifiers and the target stay outside the named feature allowlist.

Direct formula checks found ending-assets ROA agreement on 10.86% of 1,252 testable rows, unscaled net-income-minus-operating-cash-flow agreement with supplied accruals on 0.24% of 1,248 rows, and asset-growth agreement on all 360 testable consecutive-year pairs. These checks expose definition/source differences; they do not prove extraction errors or justify overwriting the supplied columns.

The new six-feature experiment explicitly constructs receivables/revenue, an earnings-cash gap/ending-assets ratio, gross-profit/revenue, inventory/revenue and net-income/ending-assets, while retaining supplied asset growth. Ratios require positive finite denominators; undefined values remain missing. Training-fitted clipping limits the influence of very small positive denominators. These are transparent project constructs, not a claimed M-score or F-score replication.

The Accounting matrix also marks revenue, receivables_to_revenue, inventory_to_sales and leverage Keep, beyond the four retained model inputs. Keep in a candidate matrix does not automatically mean inclusion in a fitted pipeline. We preserve the broader recommendations and the narrower frozen implementation separately; no new feature enters the saved models. The team matrix marks revenue and receivables as B,D,Bao. Our technical mapping distinguishes an exact named input from a formula component or a related construct. The source record is preserved rather than silently replaced; the refined mapping does not certify that supplied values reproduce the published formulas.

## 4 Data timing and model development

The saved pipeline makes the comparison reproducible. It selects four fields by name, limits extreme values using training-derived bounds, fills missing values with training medians while retaining missingness indicators, and rescales inputs before either classifier. These learned steps are fitted inside each training fold, so held-out rows cannot set their own preprocessing rules. This connects the accounting feature decision to a controlled comparison; it does not establish historical availability of the source filings.

| Split | Observations | Firms | Positives | Years |
| --- | --- | --- | --- | --- |
| Train | 1,309 | 848 | 324 (24.75%) | 2009–2018 |
| Validation | 277 | 180 | 76 (27.44%) | 2009–2018 |

Training and validation contain no overlapping companies and no duplicate firm-years. Because calendar years overlap, validation measures transfer to different companies in the same broad period; it is not a future-year test. The selected snapshot task estimates association with the supplied label. Actual historical feature availability and label-discovery dates remain unverified. We cannot claim a live prediction system from this retrospective design.

Exact-prior-year sensitivity uses the same company and immediately preceding fiscal year, not the previous available row. It retains 363 training and 68 validation observations after missing-history and relative-reference-date checks. Validation prevalence rises to 47.06%, so its metrics cannot be compared with the full sample as a controlled effect of lagging. One training source-reference date occurs after its target reference. A fiscal lag alone does not prove public availability before a prediction cutoff.

The original models use the same four named features and five company-grouped folds. The pipeline selects fields, converts nonfinite values to missing, fits 1st/99th-percentile clipping, median imputation with missing indicators, and scaling inside fitting folds. Logistic regression supplies the interpretable additive baseline; the 200-tree forest expresses conditional splits. Both searches use average precision. Logistic tests 10 settings; forest tests 12 sampled settings. The original training-OOF maximum-F1 rule chose thresholds 0.19 and 0.17.

The new ratio experiment uses five outer company-grouped folds and three inner company-grouped folds. Inner searches test eight settings per model. Logistic varies C and class weighting; the 120-tree forest varies depth, minimum leaf size and class weighting. Both models share observations, feature construction, folds and metric definitions. Numeric thresholds come from the 90th percentile of nested training-OOF scores under a declared 10% training alert-budget scenario. That is an engineering scenario, not an established cost optimum or a guarantee of future alert volume.

| Validation model | Average precision | AUROC | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Original four-feature logistic | 0.3840 | 0.5810 | 0.2744 | 1.0000 | 0.4306 |
| Original four-feature forest | 0.4555 | 0.6400 | 0.2706 | 0.9079 | 0.4169 |
| New six-feature logistic | 0.3102 | 0.4808 | 0.6667 | 0.0526 | 0.0976 |
| New six-feature forest | 0.3839 | 0.5804 | 0.0000 | 0.0000 | 0.0000 |

The ratio experiment does not improve validation ranking. Its logistic model finds only four of 76 positives; its forest flags no validation row at its training-derived threshold. High logistic precision comes from only six alerts and must not hide low recall. We therefore preserve the original models. The experiment changed both feature representation and threshold protocol, so it does not isolate a causal feature effect. The Accounting homework questions whether raw magnitudes merely encode company size, while the CS experiment tests an alternative ratio representation. Combining these contributions, the rebuilt forest’s validation AP of 0.3839 versus 0.4555 for the original forest supports retaining the original representation in this study, rather than assuming that more interpretable ratios predict better. This is an integration of documented Accounting reasoning and measured CS evidence, not evidence of a later joint review.

The supplied X values describe the same fiscal year as the affected-period label. With held-out validation firms, this is out-of-sample contemporaneous classification, not in-sample fitting and not an established early-warning forecast. A prospective claim requires a declared cutoff and evidence that each input version was available before it. Prior-year features are one possible design; a t−1 lag alone does not prove public availability. We therefore retain the retrospective task and make the forecasting limitation explicit.

Metric reading guide: precision is the share of alerts that have the supplied positive label; recall is the share of supplied positives found. F1 balances those two rates. AUROC summarizes ranking across cutoffs; average precision (AP) summarizes precision across recall levels and depends on the sampled class mix. TP and TN are correct positive and negative classifications; FP is a control flagged for review and FN is a supplied positive missed. These terms describe the project labels, not independently verified misconduct.

### Review workload and threshold revision

The original logistic flags every validation row, and the original forest flags 255 of 277. An always-positive baseline has the same F1 as the original logistic. To examine a more limited workload, we also keep the original fitted models and derive scalar thresholds from the 90th percentile of training OOF scores with their existing training-selected settings. This threshold sensitivity is development evidence; its OOF scores reuse previously selected parameters and are not an unbiased nested estimate.

| Original model | Policy | Flags | Precision | Recall | F1 | TP FP FN TN |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic | Original max F1 | 277 | 27.4% | 100.0% | 0.4306 | 76 201 0 0 |
| Forest | Original max F1 | 255 | 27.1% | 90.8% | 0.4169 | 69 186 7 15 |
| Logistic | Training 90th percentile | 26 | 38.5% | 13.2% | 0.1961 | 10 16 66 185 |
| Forest | Training 90th percentile | 23 | 60.9% | 18.4% | 0.2828 | 14 9 62 192 |

The forest’s limited-alert scenario reduces false alerts from 186 to nine but misses 62 positives. That is a workload/coverage tradeoff, not an overall success claim. A separate top-10% ranked validation queue reviews exactly 28 rows and finds 17 positives, but a ranked worklist is not the same decision rule as a fixed probability threshold. We keep those results separate.

### Exploratory performance diagnosis

The new diagnostics examine the existing design without replacing the frozen models. Across all 31 candidate fields, gross_margin has the largest absolute training Spearman correlation with Y, -0.1143, but 40.95% of its values are missing. Asset growth has correlation +0.0904. These are pairwise associations on different available-row sets; weak monotonic correlations do not rule out interactions, establish an AUROC ceiling, or justify reversing an Accounting decision. No expected AUROC gain is assigned to an untested feature or algorithm.

Training-only diagnostic fits retain the original selected settings and five company-separated folds. Pooled training-OOF AP is 0.2852 for logistic and 0.3099 for forest; these are not the validation AP values 0.3840 and 0.4555. Twenty row-shuffle repetitions and twenty equal-size company-block label-sequence permutations were run for each model. The company-block null range is 0.2058-0.3172 for logistic and 0.2173-0.3092 for forest. Logistic lies within that range; forest is only slightly above its maximum. The row-shuffle bands are narrower. Dependence, exchangeability, selected settings and fixed folds affect these results; 20 repetitions are coarse and do not constitute a selection-adjusted significance test.

Whole-company learning curves use 20%, 40%, 60%, 80% and 100% of each fit-side company set, keeping held-out companies unchanged. At full size, mean fold AP is 0.3328 for logistic and 0.3403 for forest, versus mean held-out positive share 0.2467. Logistic fit and held-out AP converge near 0.332; forest retains a fit/held-out gap, 0.570 versus 0.340. This suggests limited generalization and remaining forest variance under these fixed settings. It does not show both curves converging at prevalence, prove that more data cannot help, or measure the effect of a new model. Mean fold AP differs from pooled OOF AP because cross-fold scores are combined differently.

Review-budget diagnostics use saved validation scores. Reviewing the forest top 25 finds 16 of 76 positives: precision 64%, recall 21.1%, and lift 2.33 relative to validation prevalence. At k=10, logistic finds six positives and forest five, so the preferred ranking depends on budget. A top-k queue differs from the fixed capacity cutoff that flags 23 forest rows. Calibration bins and Brier scores are diagnostic only; Brier is 0.1952 for logistic and 0.1899 for forest versus 0.1998 for a constant training-prevalence score. A fitted calibrator would change reported probabilities and potentially decisions; none was fitted. Cost curves compare only the existing original and capacity policies under explicit hypothetical FN:FP cost ratios, without selecting a new cutoff.

The practical recommendation is to preserve the submitted design and explain its review-budget tradeoff honestly. Future development should first resolve source definitions, missingness and historical availability, then test literature-aligned changes under a separate approved protocol. Complete Beneish/Dechow replications cannot be asserted from these fields: the dataset lacks dedicated depreciation, SG&A and property/plant/equipment inputs for several published constructs. Sample matching details remain unspecified, so we cannot conclude that matching removed all size or industry signal. The diagnostic run was performed after earlier blind scoring, reads no blind inputs/outcomes, and is exploratory development evidence rather than a new preregistered freeze.

## 5 Prediction evidence and worked error analysis

### 5.1 Preserved prediction artifact

The primary prediction input is blind_test_features.csv. We preserve the original release and a separately named capacity revision; we make no further model or threshold changes. The capacity revision contains 339 observations and was written at 2026-11-18T06:47:42.746974+00:00. Its prediction SHA-256 is 417cf288a9088236a0ce14933035f57996e66bc1413956fe9d7416b45c2fc3f1. The receipt links the input and frozen-lock hashes. Four named features, fitted preprocessing, model parameters and scalar thresholds are locked. Logistic uses 0.3594106014528673 and forest 0.3325773185966862. No model was refitted during this scoring run; no blind outcome feedback or post-reveal tuning is recorded. Earlier blind scores existed before this revision and remain disclosed. Local preservation is not an external submission receipt.

### 5.2 Model behavior without outcomes

The preserved capacity-revision scores have Pearson correlation 0.4081. Binary decisions agree on 306 of 339 rows (90.27%). Logistic flags 16 and forest flags 27. Five observations are flagged by both, 11 only by logistic, 22 only by forest, and 301 by neither. Thus 33 decisions differ. Forest produces more alerts, but its alert set is not a superset: it contains only five of the 16 logistic alerts. Score correlation and decision agreement answer different questions; agreement is dominated by 301 jointly unflagged rows. We cannot identify which disagreements are errors without outcomes. Different additive versus conditional model structure and the separately fixed cutoffs provide a methodological explanation for differences, not proof of an observation-specific accounting cause.

| Capacity decision | Forest alert | Forest no alert | Total |
| --- | --- | --- | --- |
| Logistic alert | 5 | 11 | 16 |
| Logistic no alert | 22 | 301 | 323 |
| Total | 27 | 312 | 339 |

### 5.3 Evaluation protocol fixed before outcome access

Upon genuine outcome release, align unique observation IDs to the entire preserved prediction set, verify artifact hashes and use the saved binary cutoffs. Report precision, recall, F1, AUROC, average precision and TN/FP/FN/TP for both models on identical rows. Compare ranking, workload, missed positives and model disagreements. The existing reveal adapter and results builder implement this sequence without fitting. We do not call this an external preregistration: the protocol is recorded locally before outcome access. Outcome absence is a scope limitation, not a reason to leave available development evidence unanalyzed.

### 5.4 Worked error analysis on labeled validation observations

Blind outcomes were not released; the following analysis uses the firm-disjoint validation sample, whose labels are supplied, and is not presented as a blind result. All four cases use the original forest cutoff of 0.17, not the later capacity cutoff. Values are the supplied dataset values, not independently authenticated original filings. To explain fitted behavior, we decompose each tree path into parent-to-child changes in positive-class probability and average across trees. The root baseline plus eight processed-feature contributions reconstructs each score within 1e−12. This additive path decomposition is not SHAP, is not a causal explanation and can depend on tree structure and correlated inputs. Missingness-indicator contributions are kept separate from imputed numeric-feature contributions.

### False negative OBS000266

The supplied positive receives 0.1488, below 0.17, and is missed. Receivables and revenue are missing; supplied ROA is −2.2197, asset growth −0.281875 and accruals 0. Net income and operating cash flow are both −15,255. This combination suggests loss-making contraction with no earnings–cash gap under that simple arithmetic, which can reduce an accrual-oriented warning despite the positive label. Ordinary operating losses are a legitimate alternative to reporting manipulation; the affected-period label does not identify its cause. In the fitted path decomposition, the accrual numeric feature contributes −0.0376 and the receivables-missing indicator −0.0256 relative to the forest root baseline. The model therefore underweights this positive profile. Unverified field definitions, missing balances and enforcement selection prevent a definitive accounting diagnosis.

### False positive OBS000581

The supplied control receives 0.1715, just 0.0015 above 0.17. Receivables are missing; supplied ROA is 0.0544, asset growth 0.02936 and accruals 0.00580. Net income is 893.585 million and operating cash flow 798.334 million: earnings exceed cash flow by 95.251 million. That gap can motivate accrual-quality review, while normal working-capital or other noncash timing can also explain it; it is not the supplied accrual field’s verified definition. The fitted ROA numeric feature adds 0.0258 relative to the forest baseline, while the accrual feature and missing-receivables indicator reduce the score. Its marginal crossing therefore cannot be attributed to accruals alone. This is a profitable control with positive cash flow, contradicting a blanket distress explanation. Control-label uncertainty and unverified reporting details remain.

### True negative OBS000632

The supplied control receives 0.1543, below 0.17. Revenue is zero, receivables and asset growth are missing, supplied ROA is −0.04516 and accruals −0.00378. Net income is −831,486 and operating cash flow −761,834. A loss-making business without reported revenue may reflect an early operating or investment stage rather than misstatement. Negative earnings relative to assets are therefore insufficient to establish a reporting-risk positive. The fitted ROA numeric feature contributes −0.0237 and accruals −0.0379 relative to the forest baseline; the asset-growth-missing indicator adds 0.0134, partially offsetting them. This combination remains below the cutoff and agrees with the control label. Agreement does not establish verified clean reporting, and missing measurements limit our ability to distinguish ordinary development-stage economics from undiscovered reporting problems.

### True positive OBS000023

The supplied positive receives 0.1837, above 0.17. Receivables are 178.519 million against revenue of 958.202 million, approximately 18.63%. Asset growth is −0.04346; supplied ROA, accruals and net income are missing. Operating cash flow is positive at 105.103 million. Receivables expose credit collection and revenue-recognition questions, but ordinary sales on credit and contractual payment terms are legitimate explanations. In the fitted path decomposition, the receivables numeric feature adds 0.0066, while ROA and accrual missingness indicators subtract 0.0274 and 0.0290 relative to the baseline. The final score is still above the cutoff. This is correct classification under the supplied label, not a demonstrated manipulation mechanism. Missing earnings/accrual evidence and absent case documentation prevent validating intent or the accounting issue.

### 5.5 Error patterns limitations and professional judgment

These four cases illustrate heterogeneous error mechanisms rather than a proven dominant cause. The false positive is profitable with positive operating cash flow; the false negative has losses and zero supplied accruals. Missingness, field conventions, conditional splits and a low original threshold all matter to interpretation. Leverage and operating cash flow provide contextual discussion but are not inputs to the retained four-feature model and must not be described as direct model drivers. Validation labels permit actual TP/TN/FP/FN explanations; this does not replace the handout’s requested blind-test evaluation once outcomes are available. Enforcement selection, sampled controls, unknown filing versions and historical availability limit generalization. Prediction supports a review decision; it is not proof of fraud or a substitute for professional judgment.

Four labeled validation cases connect fitted behavior with accounting interpretations and legitimate alternatives. The blind overlap table documents score correlation 0.4081, decision agreement 306/339 (90.27%), 16 logistic alerts, 27 forest alerts and five shared alerts. Precision, recall and confusion counts await the released outcomes.

## 6 Collaboration and individual contributions

The November 5 worksheet records a joint feature discussion. The team compared technical screening with accounting meaning, retained four preliminary candidates and considered disputed alternatives. Lydia Brannan and Sam Tracy supplied the November 12 Accounting homework on outcome distinctions, labeling limits and feature reasoning. Christopher Barker’s CS notebooks supply the research brief, structural checks and technical profiles. The retained workshop and homework records support these attributed contributions. [7]

The final presentation links the target and accounting rationale to the modeling evidence. Every member’s substantive speaking role and ability to explain the target, major features, model logic and an error are requirements of the final defense. The contribution record supports the work already documented; the presentation event itself is not established by a completed template.

Team records extend through November 12, 2026. Work after that date is the author's own, and no later joint review or rehearsal is claimed. Christopher’s author-confirmed decisions on the capacity policy, four-case selection and report/deck content are recorded for November 17–18, with computational assistance separately attributed. The dated boundary describes the retained team records; it does not erase earlier contributions or assert unassisted authorship.

| Date and event | Recorded work | Attribution and evidence |
| --- | --- | --- |
| Nov 5 workshop | Compared CS and Accounting candidate lists | Named team worksheet; unnamed.webp |
| Nov 5 same workshop | Recorded KEEP 10 25 32 39 | Team decision sheet; unnamed-2.webp |
| Nov 5 same workshop | Recorded need to check how variables work together | Exit ticket; unnamed-2.webp |
| Nov 12 homework | Prepared outcome distinctions and label limitations | Lydia Brannan and Sam Tracy; Part A |
| Nov 12 same homework | Prepared feature recommendations and methodological checks | Lydia Brannan and Sam Tracy; Parts B and C |
| Nov 17 author | Confirmed capacity-policy decision | Christopher; author confirmation and preserved release |
| Nov 18 author | Selected four validation cases | Christopher; author confirmation and case evidence |
| Nov 18 author | Accepted/refined report and deck | Christopher; author report; assistance separate |

The prepared speaker assignments give Christopher Barker the labels and feature rationale, Lydia Brannan the pipeline/model and workload comparison, and Sam Tracy the timing, blind workflow, errors and conclusions. No rehearsal is claimed. These assignments document preparation, not demonstrated speaking performance or acceptance by the assigned members. Each person should explain Y, major features, model logic and one actual error.

## 7 Integrated conclusions and limitations

The current evidence supports a reproducible retrospective comparison, not a fraud verdict or verified historical forecast. The forest ranks this validation sample better than the logistic baseline, while both original thresholds create too much work for a limited review process. Reconstructed ratios do not automatically improve performance. A stricter training-derived threshold substantially reduces workload but misses many supplied positives. We retain that tradeoff explicitly.

The case/control sample limits population interpretation. Uncertain source versions, mismatched formulas, missingness, repeated firms and unverified historical label availability limit conclusions. We have analyzed preserved blind prediction behavior without outcomes and worked through four labeled validation cases with accounting mechanisms and legitimate alternatives. Actual blind performance remains unavailable until genuine outcomes are supplied. The limitation is explicit; no retrospective filing version is assumed to be original and no unproved upper bound is claimed.

## Reproducibility appendix

Start with revision_20261117/Revision_Evidence_Walkthrough.ipynb. Its numbered sections explain what was done, why, the saved evidence, and the meaning for the next step. The notebook opens development data and preserved results, checks fingerprints, recalculates validation metrics from saved scores, and displays the implementation without fitting a model or opening blind features/outcomes. Run python3 reproducibility/verify_saved_work.py from the project root for the same engineering checks. Reproduce the test suite with python3 -m unittest discover -s reproducibility -p test_*.py -v; the existing core and revision test commands remain below. Verification of a saved result is different from a new training experiment.

Run from the project root with the pinned requirements. Existing source data, read-only team materials, original notebooks, frozen models and prior predictions remain preserved. Reproduction code rejects existing output directories rather than silently overwriting evidence. Source hashes, model hashes, selected parameters, OOF thresholds and saved outer-fold assignments accompany the revision.

Tests: python3 -m unittest -v test_risk_workflow
Revision tests: python3 -m unittest discover -s revision_20261117 -p test_business_models.py -v
New development run: python3 revision_20261117/business_models.py --project . --out artifacts/NEW_ratio_run
Workload scenarios: python3 revision_20261117/capacity_analysis.py --project . --out artifacts/NEW_capacity_run

After genuine reveal, use the evaluator copied inside the chosen release. For the capacity revision: `python3 revision_20261117/capacity_release/snapshot_blind_workflow.py reveal --project . --release revision_20261117/capacity_release --submission revision_20261117/capacity_blind_submission --input "<your-labels.csv>" --out revision_20261117/blind_reveal`. Do not replace genuine labels with examples, guessed values or training outcomes. [Instructor-supplied file; replace `<your-labels.csv>`, including its angle brackets, with the actual CSV path before running.]

Supporting materials: Feature_Decision_Matrix.csv, Workshop_Decisions_Transcribed.csv, development/validation_metrics.csv, development/outer_fold_assignments.csv, capacity_evidence/review_policy_comparison.csv, Blind_Input_Plan.json, the release manifests and prediction receipts. Requirements are in the faculty handout. Course slides and demo1 supply examples, not additional project requirements or outcome labels. Additional learning material: write_up/Fraud_and_Feature_Guide.md explains indicators, predictors and the accounting equation. It is a companion learning note, not a separate final deliverable or an addition to the frozen model specification.

Supporting code is distributed as Source_Code.zip in this report package. Extract it to inspect the commented source files, configurations and notebooks. The upload package contains the integrated report and joint presentation, with supporting code/configurations included as report materials. Faculty data and preserved fitted artifacts remain separately identified. No version-control setup is required.

## References

[1] Beneish, M. D. (1999). The Detection of Earnings Manipulation. Financial Analysts Journal, 55(5), 24–36. https://doi.org/10.2469/faj.v55.n5.2296

[2] Dechow, P. M., Ge, W., Larson, C. R., and Sloan, R. G. (2011). Predicting Material Accounting Misstatements. Contemporary Accounting Research, 28, 17–82. https://doi.org/10.1111/j.1911-3846.2010.01041.x

[3] Bao, Y., Ke, B., Li, B., Yu, Y. J., and Zhang, J. (2020). Detecting Accounting Fraud in Publicly Traded U.S. Firms Using a Machine Learning Approach. Journal of Accounting Research, 58, 199–235. https://doi.org/10.1111/1475-679X.12292

[4] Erratum (2022). Journal of Accounting Research, 60, 1635–1646. Table 1 Panel B. https://doi.org/10.1111/1475-679X.12454

[5] Breiman, L. (2001). Random Forests. Machine Learning, 45, 5–32. https://doi.org/10.1023/A:1010933404324

[6] Ergun, Z. E., and Sefer, E. (2025). Financial Statement Fraud Detection via Large Language Models. Intelligent Systems in Accounting, Finance and Management, 32(4), e70021. Publisher abstract/preview only. https://doi.org/10.1002/isaf.70021

[7] Faculty project handout; Team 5 November 5 workshop photographs; Lydia Brannan and Sam Tracy, Accounting M2/M3 Homework, November 12, 2026; team Pre-Thursday Discussion matrix; Accounting_M3_Feature_Decision_Matrix.pdf (separate written candidate decisions). Original files retained in read-only/.
