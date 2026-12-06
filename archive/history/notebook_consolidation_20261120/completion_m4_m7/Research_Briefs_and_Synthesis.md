# Research additions for the integrated report

**Status: source-backed written drafts, not evidence of a new team reading or decision.** The existing Bao notebook is preserved. The methodology paper below is an assistant-proposed selection; it is not labeled team-selected. The LLM source available here is the publisher abstract, so that activity remains partial. These distinctions prevent written additions from becoming unsupported completion checkmarks.

## Beneish (1999): six required questions

1. **Task:** identify companies manipulating reported earnings.
2. **Data/label:** known manipulators identified through SEC actions or media, compared with Compustat controls; observations connect reporting-violation-year information with prior-year values.
3. **Inputs:** eight accounting ratios, including receivables, margins, asset quality, sales growth and accrual measures.
4. **Rationale:** distorted balances or deteriorating business conditions may accompany manipulation; they also have legitimate explanations.
5. **Lesson:** financial statements can support screening, with detection/error tradeoffs rather than proof of misconduct.
6. **Transfer ideas:** examine receivables relative to activity, margin deterioration and accrual quality; verify definitions and consecutive-year availability first.

We discuss the 1999 model, not an interchangeable later variant. We do not apply its coefficients or cutoff to the supplied fields. A raw receivables amount is not DSRI; asset growth is not its asset-quality index.

Source: [Beneish author paper, Financial Analysts Journal 55(5), 24–36](https://www.researchgate.net/publication/252059255_The_Detection_of_Earnings_Manipulation), variable descriptions and model/evaluation discussion; [publication DOI](https://doi.org/10.2469/faj.v55.n5.2296). The hosting page's upload metadata is not the publication year.

## Dechow et al. (2011): six required questions

1. **Task:** predict material accounting misstatements.
2. **Data/label:** AAER-based alleged misstatement observations and financial statement data; enforcement selection limits generalization.
3. **Inputs:** Model 1 includes RSST accruals, receivables/inventory changes, soft assets, cash-sales change, ROA change and issuance. Later models add information.
4. **Rationale:** accrual quality, asset composition and performance may signal reporting risk.
5. **Lesson:** the F-score scales a model probability by unconditional misstatement prevalence; it is not classification F1. Error rates and investigation costs affect its interpretation.
6. **Transfer ideas:** audit accrual definitions, examine receivables/inventory changes and distinguish profitability level from change.

Our supplied `accruals` and `roa` are not established replicas of RSST accruals or ROA change. We use the paper for construct/design reasoning, not a claimed F-score replication.

Source: [Dechow et al., published paper](https://www.thecaq.org/wp-content/uploads/2018/03/Dechow-et-al-2011-Contemporary_Accounting_Research.pdf), introduction, Table 7 and F-score derivation. [Publication DOI](https://doi.org/10.1111/j.1911-3846.2010.01041.x).

## Breiman (2001): proposed methodology paper, eight required questions

1. **Task/unit:** general supervised classification and regression, not an accounting-specific target.
2. **Features/labels:** dataset-specific predictors/outcomes across experiments.
3. **Model:** randomized tree ensembles aggregate predictions; tree strength and dependence affect generalization.
4. **Separation:** bootstrap samples permit out-of-bag error estimation; empirical experiments also examine prediction error.
5. **Risks:** adding trees has a limiting error; this does not establish immunity to leakage, distribution shifts or unsuitable labels in our project. Rare enforcement is not this paper's target.
6. **Metrics:** prediction/generalization error and variable importance; these do not alone answer our positive-class precision/recall question.
7. **Limitations:** the general method does not establish financial timing or our label validity.
8. **Our proposed decision:** adopt a forest as a flexible comparison, while retaining company-separated validation and the handout's blind test rather than substituting ordinary out-of-bag error.

This proposed paper directly relates to the implemented forest, but actual team selection remains unrecorded.

Source: [Breiman author manuscript](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf), abstract, §§1–4 and importance discussion; [Machine Learning 45, 5–32 publication](https://doi.org/10.1023/A:1010933404324).

## Shared Ergun–Sefer extension: partial source review

The publisher abstract describes DeepFraud using temporal MD&A paragraph embeddings with an LSTM, supplemented by word frequencies and financial ratios. It reports average improvements over competing ML/time-series and word-frequency approaches. The accessible abstract does not provide the metric-specific result tables or all benchmark details needed by the handout, so no numerical improvement is asserted here.

**Accounting interpretation, proposed:** narrative explanations may add context beyond balances, while polished language can still conceal problems.

**CS interpretation, proposed:** text changes the inputs from numeric fields to learned representations. Versioned text, temporal alignment and model complexity add work and leakage risks.

**Draft recommendation:** retain the structured-data project and treat narrative analysis as a future extension. This is an assistant draft, not an invented joint team judgment. Complete the metric/benchmark check from the full paper before checking off the shared reading.

Source: [Ergun and Sefer (2025), publisher abstract](https://onlinelibrary.wiley.com/doi/abs/10.1002/isaf.70021). The handout requires the extension discussion, not an LLM implementation.

## Cross-paper synthesis and project interpretation

The table distinguishes literature concepts from our proposed project applications. It does not establish that supplied variables reproduce any paper's formulas.

| Construct/design | Paper connection | Project field or proposal | Expected relationship / legitimate alternative | Definition or timing limit |
| --- | --- | --- | --- | --- |
| Receivables and recognition | Beneish's receivables/sales index | Supplied accounts_receivable; potential activity-adjusted diagnostic | Disproportionate receivables may merit review; ordinary credit sales and firm size also explain levels | Raw balance is not an index; consecutive-year values and source definitions matter |
| Accrual quality | Beneish accrual measures; Dechow RSST | Supplied accruals | Earnings/cash differences may merit review; working-capital timing can be legitimate | Supplied definition conflicts remain; no RSST replica claimed |
| Profitability | Dechow profitability change | Supplied ROA; separate possible change diagnostic | Deterioration may create pressure; industry and investment cycles also affect returns | ROA level and change differ; supplied formula still needs interpretation |
| Raw financial inputs and fair comparison | Existing Bao brief | Four team candidates and common validation | Compare flexibility with a simple baseline; size effects can be legitimate | Preserve Bao erratum caveat and avoid equating a forest with RUSBoost |
| Tree flexibility | Breiman | Existing random forest versus logistic | Conditional patterns may help; additional complexity must show useful validation behavior | Importance is descriptive, not causal |
| Narrative context | Ergun–Sefer | Future MD&A extension only | Language may add context; templated disclosure may reduce information | No text model implemented; metric-specific review pending |

## AI prompts, answers and common mistakes

**Introduction:** None of the four supplied fields is certified here as an exact published-variable replica. The table explains conceptual connections and remaining formula checks. Existing numerical audits support an asset-growth formula on testable history, not a general literature equivalence.

**Common mistake:** treat similarly named variables as identical, confuse F-score with F1, or turn an assistant-proposed paper/recommendation into a recorded team decision.

**What this addition completes:** missing written brief drafts and a readable synthesis starting point. **What remains unchecked:** independent audit of all existing Bao numerical claims, actual methodology-paper selection evidence, metric/benchmark review of the full extension paper and its actual joint judgment.


## Bao erratum table check completed in this review

All eight AUC/NDCG entries in the existing M1 comparison match the official 2022 erratum, Table 1 Panel B (2003–2008). The corrected RUSBoost AUC is 0.7228 and NDCG is 0.0237; ratio-logit NDCG is 0.0273. Consequently, the existing distinction between overall ranking and top-list ordering is supported. The erratum also supports the approximate 10% serial-fraud recoding-error description. This check does not certify every claim about the original paper's training windows or current repository settings.

Source: [official Bao erratum, Table 1 Panel B and correction explanation](https://doi.org/10.1111/1475-679X.12454). See Bao_Erratum_Table_Verification.csv for the eight checked values.
