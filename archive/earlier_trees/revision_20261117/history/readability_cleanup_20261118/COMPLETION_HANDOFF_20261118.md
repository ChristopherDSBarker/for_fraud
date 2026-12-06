# Completion handoff — November 18, 2026

## What was implemented

`finish_results.py` closes the gap between the existing frozen evaluator and report preparation. It verifies frozen hashes and evaluation provenance, recomputes required metrics from the saved predictions/labels to check the metric file, writes correctly oriented confusion matrices, compares same-row disagreements, and produces a report appendix plus editable slide-content JSON. It does not fit, score, change thresholds, certify genuine labels or invent case causes. `Defense_Questions_and_Answers.md` supplies project-specific answers and common mistakes for all team members.

The three supplied diagrams describe the intended workflow. They are references, not outcome labels or proof that the depicted activities happened. The PDF remains the source of requirements. Existing read-only sources, original notebooks, models and predictions remain unchanged.

## How to → do it for me

1. Ask AI: “Use the already preserved release; do not retrain after reveal.” Answer: the commands below operate on preserved predictions. Mistake: silently choosing another threshold after seeing results.
2. Ask AI: “Turn genuine revealed outcomes into final report evidence.” Answer: run the reveal adapter, then the report builder. Mistake: substituting training labels, inferred labels or example-template values.
3. Ask AI: “Help every member defend the design.” Answer: use the prepared questions and answers. Mistake: recording preparation as an actual oral defense.

## Run only after actual submission and genuine reveal

From the project root, with pinned dependencies installed:

```sh
python3 revision_20261117/complete_reveal.py --release revision_20261117/capacity_release --submission revision_20261117/capacity_blind_submission --labels PATH_TO_GENUINE_LABELS.csv --label-column AAER_related --features Account_CS_data/blind_test_features.csv --out artifacts/genuine_reveal
python3 revision_20261117/finish_results.py --release revision_20261117/capacity_release --submission revision_20261117/capacity_blind_submission --evaluation artifacts/genuine_reveal --out artifacts/genuine_results_appendix
```

If the revealed outcome is named `y`, explicitly use `--label-column y`. The commands show the existing capacity revision; they do not establish instructor acceptance of that release. Its earlier-blind-score history is disclosed. Keep the original release and predictions, too. Do not execute both as competing test-tuning experiments.

Insert verified results from the generated appendix in the canonical report's §5, review actual case interpretations, and use the generated slide content to update the existing joint deck. This helper intentionally does not overwrite the manuscript or deck with unreviewed interpretations. The commands have not been run with genuine blind labels because none are supplied.

## What cannot be manufactured

The supplied archive has features but no genuine blind outcomes. The publisher's current accessible extension page provides the abstract, not the required metric comparison. No actual faculty submission, label release, team adoption of a specific extension judgment or defense is inferred. These are explicit remaining dependencies, not extra requirements invented by a checklist.

Source checked: https://onlinelibrary.wiley.com/doi/abs/10.1002/isaf.70021 . The abstract reports general improvement; exact results from a different paper must not be substituted.
