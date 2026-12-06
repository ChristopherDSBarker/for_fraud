# Audit implementation update

The integrated report is the single canonical manuscript in write_up/. This update adds structured briefs, signed feature hypotheses, separate analytical rationales, source-backed dated records, a proposed speaking plan and a checked reveal adapter. It preserves the frozen models and both prediction releases.

## How to → do it for me

1. Ask AI: “Match each handout requirement to actual evidence.” Answer: use Handout_72_Criterion_Evidence.csv; a prepared document is not proof of a presentation or revealed results. Avoid checking off unsupported work.
2. Ask AI: “Explain selected features and competing business explanations.” Answer: Feature_Decision_Matrix.csv preserves team reasons and adds explicitly attributed analytical hypotheses. Avoid calling hypotheses causal findings.
3. Ask AI: “Evaluate the preserved predictions after genuine labels arrive.” Answer: run the command below. Avoid invented labels, mismatched IDs, threshold changes or refitting.
4. Ask AI: “Prepare the defense.” Answer: use Speaker_Rehearsal_Plan.md and the joint deck. Proposed roles do not establish actual rehearsal or individual mastery.

## Genuine reveal command

From the project root, with the pinned requirements installed:

```sh
python3 revision_20261117/complete_reveal.py --release revision_20261117/capacity_release --submission revision_20261117/capacity_blind_submission --labels PATH_TO_GENUINE_LABELS.csv --label-column AAER_related --out artifacts/genuine_reveal
```

If the faculty labels are named y, explicitly pass `--label-column y`. Never guess the column. Optionally pass `--features` with the original prediction-input file; its hash must match the receipt. Keep the output directory new. Original labels remain unchanged. The copied frozen evaluator computes actual metrics; generated case interpretations are hypotheses requiring Accounting review. No genuine reveal has been run in this update.

## Verification

Ten reveal tests passed, including a synthetic-ID end-to-end evaluator test. Synthetic test outputs are temporary and are not project blind results. The report was rendered to nine pages; changed slides were visually inspected. Faculty_Decision_Request_Draft.md is unsent. Extension benchmark/metric details remain unverified without full-text evidence. The contribution log preserves actual records and identifies same-event entries. Collaboration completion is accepted as the user's statement; no meetings or individual demonstrations are invented.
