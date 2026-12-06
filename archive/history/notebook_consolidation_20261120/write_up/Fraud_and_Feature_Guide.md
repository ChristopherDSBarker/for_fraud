# Fraud indicators and project predictors

This is a learning companion, not a second project report or a new model specification. It answers the author's questions using MEAL: main point, evidence/example, analysis, and a link back to this project. The frozen inputs remain accounts_receivable, asset_growth, roa and accruals. No new variable is adopted here.

## What is fraud?

**Main point.** Fraud involves intentional deception; a financial-reporting-risk flag does not establish that intent. For this project, the outcome is the supplied AAER-related affected-period/control label, not a direct observation of every fraud.

**Evidence.** PCAOB AS 2401 distinguishes intentional financial-reporting misstatements and asset misappropriation relevant to the financial statements. It describes pressure, opportunity and rationalization, including the risk of management overriding controls. [PCAOB AS 2401](https://pcaobus.org/oversight/standards/auditing-standards/details/AS2401).

**Analysis.** Financial pressure can arise in an honest company, and weak controls create opportunity without proving misconduct. An error can be accidental; a restatement can correct an error; enforcement can concern conduct other than a proven intentional misstatement.

**Project link.** A model estimates association with the supplied label. Review the flagged financial pattern and its legitimate alternatives before making a decision.

## Indicator versus predictor

An **indicator** is a pattern that gives a reason to investigate. A **predictor** is a measured input used by a model. A **useful predictor** must show incremental value under controlled development evaluation. A feature can be a plausible indicator and still be a poor predictor, particularly if its definition is unreliable or it mostly measures size.

Example: receivables rising faster than sales may prompt a recognition or collection review. Longer payment terms or a different customer mix can produce the same pattern. It becomes a model input only after a precise formula, timing rule and missing-value treatment are defined. The existing matrix documents these distinctions; the published formula is not assumed to match every supplied field.

## Your examples: what we have and what we do not

| Idea | Possible interpretation | Available here? What limits the claim? |
| --- | --- | --- |
| Gambling or personal financial difficulty | Possible personal pressure; not a fraud finding | Not in this firm-year dataset. Do not infer it from losses or a high score. |
| Financial status | Company liquidity, profitability or debt pressure | Partly represented by cash flow, ROA, liquidity and debt fields; ordinary business distress is an alternative. |
| Whole assets | Scale, resource composition and growth | Total assets are present; a larger balance alone does not establish higher reporting risk. |
| Ledger timing | Unusual entries, late adjustments or period-end recognition | Journal-entry timestamps are absent. Fiscal year is not a substitute for entry time or filing availability. |
| Life changes and behavior | Possible contextual warning signs | Not measured here. A personal event is not evidence of wrongdoing; occupational-fraud patterns do not automatically transfer to AAER firm-years. |
| Year factor | Business-cycle, reporting-rule or detection-period changes | Fiscal year exists as context but is not a frozen predictor. A year effect can capture sample design rather than fraud. |
| New CEO | Management transition or incentive/control changes | No CEO-change field is supplied. A leadership change can be entirely legitimate. |
| Governance | Oversight, controls and management override | No direct board/audit-control measures are supplied; debt or poor ROA is not a valid replacement for governance evidence. |
| Sales growth | Expansion pressure or changes in recognition | revenue_growth is supplied. Ordinary expansion, inflation or acquisition can explain it. |

ACFE discusses behavioral warning signs but expressly cautions that their presence does not imply fraud. This project does not measure those personal behaviors. [ACFE behavioral red flags](https://www.acfe.com/acfe-insights-blog/blog-detail?s=behavioral-red-flags-of-fraud).

## Lydia and Sam: the feature numbers you supplied

These preferences and the 18/23 consensus are **user-reported in this chat on November 18, 2026**. Their original meeting date and individual authorship are not established by the November 5/12 retained records. They are separate from the earlier recorded workshop list and do not revise the freeze.

| Source | Number | Field | Why it merits discussion | Main caution |
| --- | --- | --- | --- | --- |
| Lydia | 10 | accounts_receivable | Collection and revenue-recognition exposure | Raw scale, payment terms and missingness |
| Lydia | 16 | equity | Capital buffer and accumulated performance | Accounting definition and overlap with assets/liabilities |
| Lydia | 21 | cash | Liquidity and ability to fund obligations | A year-end snapshot can miss intra-year conditions |
| Lydia | 33 | leverage | Debt burden and financing pressure | Supplied denominator and debt definition must be verified |
| Sam | 12 | total_assets | Scale and denominator for comparisons | Size alone is weak evidence of manipulation |
| Sam | 13 | current_assets | Liquidity and working-capital composition | Mix of cash, receivables and inventory matters |
| Sam | 23 | total_debt | Financing obligations | Not the same as all liabilities |
| Sam | 19 | gross_profit | Margin and cost-recognition questions | Levels mostly measure business size; sales and costs provide context |
| User-reported consensus | 18 | operating_cash_flow | Cash support for earnings and financing capacity | Legitimate growth can consume cash; sign alone does not prove manipulation |
| User-reported consensus | 23 | total_debt | Debt pressure relative to resources/cash flow | A stock of debt and a year's cash flow have different time dimensions |

The two consensus fields address cash generation and financing pressure. They are reasonable hypotheses to discuss, not demonstrated replacements for the existing four inputs. Raw cash flow plus raw debt can mostly separate company sizes. Ratios or changes might improve comparability, but zero/negative denominators and timing need explicit rules. Do not retune the frozen project to test this discussion after outcome reveal.

## Which of features 9–39 are good indicators?

The following is an **accounting review guide**, not an empirical ranking of feature importance. “Review” means plausible financial-reporting relevance; it does not mean fraud is established or predictive performance is proven. Check the detailed Feature_Decision_Matrix.csv for paper relationships, signs, legitimate alternatives and data-quality evidence.

| # | Field | Review question | Interpretation or limitation |
| --- | --- | --- | --- |
| 9 | revenue | Does sales recognition fit the operating activity? | Raw size needs context; growth or cash support can be more informative. |
| 10 | accounts_receivable | Are collections keeping pace with recorded sales? | Useful recognition/collection hypothesis; normal credit terms are an alternative. Retained input. |
| 11 | inventory | Are goods valued and costs recognized plausibly? | Obsolescence and production cycles matter; level alone mostly measures scale. |
| 12 | total_assets | Are asset composition and growth supported? | Core denominator/scale control; not a fraud verdict. |
| 13 | current_assets | Is working-capital composition changing? | Compare cash, receivables and inventory rather than only the total. |
| 14 | current_liabilities | Is short-term funding pressure increasing? | Ordinary payment schedules and business seasonality can explain changes. |
| 15 | total_liabilities | Do recognized obligations fit resources? | Broad obligations, including items outside interest-bearing debt. |
| 16 | equity | Is the capital buffer weakening? | Losses, dividends, repurchases and capital raising can all change equity. |
| 17 | net_income | Are profits supported by operations and cash? | Profit or loss alone does not separate honest and misleading reporting. |
| 18 | operating_cash_flow | Is earnings performance cash-supported? | Review earnings–cash divergence; investment in working capital can be legitimate. |
| 19 | gross_profit | Are sales and recognized costs consistent? | Use margins/changes with business context; a raw profit level is scale-sensitive. |
| 20 | cost_of_revenue | Are production/service costs recognized in the right period? | Input prices, product mix and acquisitions are alternatives. |
| 21 | cash | Is liquidity consistent with obligations and claimed operations? | Balance confirmation and restrictions are not observed by the supplied number. |
| 22 | long_term_debt | Could financing pressure affect reporting incentives? | Maturity structure and covenants are not fully captured by the balance. |
| 23 | total_debt | Is borrowing supportable by assets/cash generation? | Different from total liabilities; industry and financing strategy matter. |
| 24 | revenue_growth | Does rapid expansion increase recognition pressure? | Expansion can be legitimate; growth is not inherently suspicious. |
| 25 | asset_growth | What caused the change in resources? | Expansion/financing-pressure hypothesis, not Beneish AQI or SGI. Retained input. |
| 26 | receivables_growth | Are customer balances growing faster than sales? | Comparing growth rates is more informative than the receivables rate alone. |
| 27 | inventory_growth | Are inventory and sales moving together? | Stock-building, supply disruption or weak demand may be legitimate. |
| 28 | receivables_to_revenue | What share of sales remains uncollected? | Useful intensity measure; not the full two-period DSRI index. |
| 29 | inventory_to_sales | Is inventory intensity changing? | Supplied name and team denominator description differ; verify before interpretation. |
| 30 | cfo_to_net_income | How much cash supports reported earnings? | Near-zero/negative earnings can make this ratio misleading or unstable. |
| 31 | gross_margin | Are price, cost and mix explanations plausible? | Compare against history/industry; a margin level is not the full GMI. |
| 32 | roa | Is profitability consistent with the asset base? | Industry/asset mix matter; supplied formula is unresolved. Retained input. |
| 33 | leverage | Is financing pressure increasing? | Debt/assets versus other definitions must not be conflated. |
| 34 | current_ratio | Can current resources cover current obligations? | Liquidity indicator, not a direct manipulation measure; denominator matters. |
| 35 | gross_margin_change | What explains margin deterioration or improvement? | Compare recognition concerns with input costs and product mix. |
| 36 | roa_change | Is profitability deteriorating or reversing? | Ordinary cycles and asset changes can explain it; verify scaling. |
| 37 | leverage_change | What explains a change in financing structure? | Refinancing, acquisitions or denominator changes may be legitimate. |
| 38 | current_ratio_change | Has short-term liquidity changed materially? | Working-capital timing can drive changes without misstatement. |
| 39 | accruals | How far do earnings depart from cash-linked activity? | Definition and scaling are unresolved; do not call it RSST/TATA without validation. Retained input. |

For an accounting discussion, prioritize connected patterns: receivables **with** revenue, earnings **with** cash flow, margins **with** sales/costs, inventory **with** operating activity, and debt **with** resources. For this project's final predictor choice, retain the already frozen four features. The failed ratio experiment demonstrates why a plausible accounting story does not guarantee better predictive performance.

## Why the accounting equation matters

**Main point.** Assets = liabilities + stockholders' equity describes how resources are financed. It is an accounting identity, not a test of honesty.

**Example.** Suppose assets are 1,000, liabilities 600 and equity 400. In a hypothetical deliberate fictitious credit sale of 100 with no offsetting expense, the entry debits receivables and credits revenue. Receivables/assets rise to 1,100; profit raises equity to 500; liabilities stay 600. The equation still holds: 1,100 = 600 + 500. Balancing does not prove that the sale happened, belongs in that period or is collectible.

**Analysis.** The identity checks internal consistency. Fraud risk also concerns existence, completeness, valuation, recognition timing and disclosure. Three balances that satisfy an exact identity add redundant linear information if all are used without a purpose. Ratios, composition, cash support and changes may ask more useful questions. That is a modeling hypothesis, not permission to change the frozen inputs.

**Project link.** As a training-only data-quality check, 979 of 1,309 rows have finite supplied total_assets, total_liabilities and equity. Of those, 625 satisfy the identity within max(1 currency unit, 0.000001 × absolute assets); 354 do not. The remaining 330 rows lack a complete triple. Median absolute gap among complete triples is zero. These are mechanical checks on supplied values—not evidence of 354 fraud cases. Consolidation scope, equity definitions, units, source versions and extraction/mapping differences are possible explanations. No residual feature is added to the model.

The same caution applies to total_debt: it is not a replacement for total_liabilities in the accounting equation. Receivables, cash and current assets are parts of assets, so adding them to total assets would double-count them.

## Key concepts and interpretation

| Concept question | Explanation | Interpretation caution |
| --- | --- | --- |
| What exactly does our label establish? | A supplied affected-period/control association, with enforcement-selection limits. | Claim it proves intent or identifies every fraud. |
| Why might this field signal risk? | State a mechanism and a legitimate competing explanation. | Treat the warning sign as the conclusion. |
| Is this a good predictor? | Require controlled development evidence beyond its accounting plausibility. | Rank predictors from intuition or raw correlation alone. |
| Does a balanced equation prove clean statements? | No; the fictitious-sale example remains balanced. | Confuse consistency with truth. |
| Should the 18/23 consensus replace the frozen set? | No; record the new discussion separately and preserve the existing release. | Silently refreeze or use blind outcomes to choose inputs. |
