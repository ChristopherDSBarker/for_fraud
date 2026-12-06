
## M4–M7 implementation supplement — November 17, 2026

### Requirement interpretation
The handout is the assessment source; this supplement records implementation choices. The handout permits defensible lags, averages or trends rather than imposing a universal t−1 design. The earlier workflow's t−1-only release block reflects its existing implementation constraint, not a universal handout requirement. Do not bypass it by editing a manifest. Select and implement a supported timing design before release. Existing evidence/approval files are local safeguards, not additional faculty submissions. The handout requires two final deliverables, not seven separate final submissions. Suggested dates remain provisional.

### §4 addition: M4 data and time design
The supplied development data contain 1,309 training rows (848 firms, 324 positives) and 277 validation rows (180 firms, 76 positives). Both cover 2009–2018, with no firm overlap. The experiment therefore evaluates transfer to different companies in overlapping years. It does not demonstrate future-period performance. The explicit four-field allowlist excludes IDs and the target. Training-fitted clipping, median imputation, missing indicators and scaling remain inside each CV pipeline. Missingness is retained as uncertainty; source values are not overwritten.

The new exact-prior-year sensitivity experiment uses only same-company consecutive-year inputs. Each target keeps its original label; features come from its source year. It retains 363 training and 68 validation rows after excluding missing history and one training source-reference date later than the target-reference date. Training prevalence changes from 24.75% to 36.09%; validation prevalence changes from 27.44% to 47.06%. Every excluded observation and reason is saved in the eligibility files. This change in population prevents interpreting a cross-sample metric difference as the causal benefit of lagging.

Reference-date order is only a diagnostic. Actual prediction dates, per-field source versions, historical label discovery dates and exact formulas remain unverified. Quarterly/amended filings require interpretation. No scraping or student data collection was added. The full original audit is preserved.

**Introduction:** The code now exposes exact history and relative reference dates, but available evidence cannot establish full point-in-time validity. Faculty/source definitions must close that gap.
**Common mistake:** Calling a grouped split chronological, or calling a lagged fiscal year proof that information was public.

### §4 addition: M5 controlled development and interpretation
Both original model artifacts were hash-checked and reproduced their saved validation metrics. The original logistic regression and forest are unchanged. Constant-score always-negative and always-positive baselines use the same validation observations. Their AUROC is 0.5 and AP equals the validation positive rate. All-positive F1 equals the original logistic F1, making its threshold weakness explicit.

| model | average_precision | auroc | precision | recall | f1 | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| model1 | 0.3840 | 0.5810 | 0.2744 | 1.0000 | 0.4306 | 0 | 201 | 0 | 76 |
| model2 | 0.4555 | 0.6400 | 0.2706 | 0.9079 | 0.4169 | 15 | 186 | 7 | 69 |
| always_negative | 0.2744 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 201 | 0 | 76 | 0 |
| always_positive | 0.2744 | 0.5000 | 0.2744 | 1.0000 | 0.4306 | 0 | 201 | 0 | 76 |

The alternative forest improves ranking metrics in this sample, but it still produces 186 false alerts and misses 7 positives at its existing threshold. This is a descriptive result; no statistical superiority claim is established. The 201 logistic false positives mean its current threshold flags every row. High recall alone does not demonstrate usable screening. A workload/cost policy remains a team decision.

Saved interpretations include scaled logistic coefficients, with missing indicators distinguished from source fields, and ten-repeat permutation AP changes. These describe model dependence rather than causal accounting effects. Correlated fields and the small validation sample limit interpretation. Training-only OOF threshold sensitivity is available for discussion; parameters were already tuned on the same training set, so these OOF summaries are development evidence, not unbiased final performance. They do not authorize choosing a new threshold using blind outcomes.

The new lag experiment uses the same eligible observations, four features, three saved company-separated folds and AP objective for both models. Logistic tunes C over 0.01, 0.1, 1 and 10 and class weighting over none/balanced (8 configurations). Forest tunes depth 3/6, minimum leaf 5/10 and weighting none/balanced_subsample (8 configurations), with 200 trees. Seed 42 controls reproducibility. The same training-OOF maximum-F1 rule selects each threshold. All preprocessing is fitted in folds.

| model | n | base_rate | average_precision | auroc | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| model1 | 68 | 0.4706 | 0.5983 | 0.5373 | 0.4706 | 1.0000 | 0.6400 |
| model2 | 68 | 0.4706 | 0.6350 | 0.6493 | 0.4706 | 1.0000 | 0.6400 |

Both lag models flag all 68 validation rows at their training-selected thresholds. Thus the lag sensitivity does not solve the alert problem. Do not replace the original model with this candidate because its AP is higher on a different, much more positive sample. These candidates remain development artifacts.

**Introduction:** The additional evidence includes search tables, folds, model files, hashes, observed errors and interpretation tables. Final feature/timing/threshold selection and freeze remain pending.
**Common mistake:** Treating AP, AUROC and accuracy as interchangeable, or selecting a threshold after blind reveal.

### §5 addition: M6 blind-test execution and case analysis
The existing guarded prediction/reveal commands and their isolated synthetic lifecycle test remain available. This run did not read either real blind feature file or any blind label file. No freeze, pre-reveal submission or reveal result is invented. A label-free blind prediction run can proceed only after a valid final freeze; after submission, preserve predictions and receipt evidence before receiving outcomes. The reveal command matches observation IDs, checks prediction hashes and computes both models' metrics without fitting. A local timestamp is not submission evidence.

The new validation case-review files support rehearsal only. Deterministic representative cases include forest FN OBS000266 (label 1, score 0.1488 below threshold 0.17), FP OBS000581 (label 0, score 0.1715 above threshold), TN OBS000632 (label 0, score 0.1543), and TP OBS000023 (label 1, score 0.1837). Missing feature values and observed supplied features are retained in the table. These are classification observations, not verified causes or actual blind cases. Accounting teammates should examine authorized evidence and supply legitimate alternative explanations; no explanation is inferred from the label alone. The logistic model has no TN or FN at its threshold; do not fabricate one to fill a case grid.

**Introduction:** Runnable commands and case-review structure exist; the real blind milestone remains pending final freeze, submission and genuine label reveal.
**Common mistake:** Using a development validation error as a blind outcome or treating a supplied positive as a fraud verdict.

### §6 addition: actual contributions and knowledge exchange
This assistant implementation session added development diagnostics, a prior-year sensitivity experiment, notebooks, report material and a defense deck at the user's request. It is not evidence of a student's independent authorship or new teammate participation. Existing attributed contributions remain preserved. The contribution template records no fictitious meetings. Actual members must supply dated decisions, substantive contributions, concept-check answers and speaking assignments.

### §7 addition: integrated conclusion and defense
The evidence supports a reproducible retrospective screening comparison and a clearly limited prior-year experiment. It does not support operational fraud judgments, verified historical forecasting, final blind performance or a completed team defense. The two required final deliverables are an integrated report package and a joint slide deck. The added presentation uses real development results and explicitly states which blind conclusions remain unavailable. Replace the pending blind section only after the required workflow occurs; do not present the draft as a completed final defense.

**Introduction:** Speaker prompts, concept checks, a contribution template and a rubric map are included. Actual joint learning and rehearsal cannot be generated as completed events.
**Common mistake:** Assigning speaking credit or claiming a rehearsal without participation.

### Reproducibility addition
Run `python3 -m unittest -v test_risk_workflow` from the original project root. Fifteen existing tests passed during this implementation, including the synthetic lifecycle. Reproduce this supplement with `python3 completion_m4_m7/complete_milestones.py --project . --out artifacts/NEW_completion_run` after installation. Use a new directory; the script refuses to overwrite prior outputs. It reads train/validation and filing references only. The candidate manifest records package versions, source hashes and model hashes. Existing frozen artifacts, models, notebooks, course references and raw datasets remain preserved.
