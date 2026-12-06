

## Current implementation and return guide — November 17, 2026

Collaboration is complete per the user’s explicit confirmation; previous pending-collaboration wording is historical, not a demand for another meeting. The original team materials remain unchanged. The slides and demo1 are example templates, not extra assignment requirements or sources of actual outcomes.

The existing retrospective snapshot experiment is now locked in completion_m4_m7/snapshot_release_v2. It preserves both original models, the four workshop features, fitted preprocessing, parameters, and thresholds of 0.19 and 0.17. This separate artifact lock does not modify the original forecast workflow or certify historical availability. It uses the supplied snapshot for retrospective classification; timing/source uncertainties and the existing formula discrepancies remain explicit limitations. No blind-driven fitting or threshold change occurred.

Both locked models generated predictions for all 339 rows in the supplied blind_test_features.csv. The first header-only attempt found CIK absent and stopped; the corrected version accepts the actual schema and preserves observation_id/fiscal_year. Version 2 predictions and their timestamp/hashes are in completion_m4_m7/blind_submission. They are LOCAL preserved predictions, not a claim of instructor submission or measured performance. No genuine reveal-label file is present in the supplied data archive. The handout explicitly withholds labels until after predictions are submitted; teaching-template labels cannot replace them.

The reusable reveal function validates IDs and frozen hashes, then calculates AP, AUROC, precision, recall, F1 and confusion counts for both models without refitting. Actual blind TP/TN/FP/FN classifications and accounting explanations require genuine outcomes. The report and deck must receive those genuine findings before a final blind-performance conclusion is possible.

For collaborators returning later, START_HERE.md provides the reading order, file map, commands, assumptions, AI prompts/answers and common mistakes. Code functions document inputs, outputs and side effects. The team audit is importable without command-line side effects; the development extension explicitly loads the selected project; the demo locates its project from folder markers rather than a personal username. project_status.py verifies saved evidence read-only and distinguishes pending real events from software errors.
