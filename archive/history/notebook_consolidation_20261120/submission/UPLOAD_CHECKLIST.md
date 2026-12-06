# Upload checklist

Prepared November 18, 2026. This package is prepared locally; no upload or submission receipt is claimed.

The handout names two final deliverables. Supporting code belongs with the report package. Use the course turn-in channel; it is not an additional project requirement.

1. Integrated report: `Integrated_Project_Report.pdf` (editable source: `Integrated_Project_Report.docx`). Include `Source_Code.zip` as supporting report material where the course channel permits attachments. `Supporting_Artifacts.zip` contains frozen artifacts, preserved predictions and supporting evidence.
2. Joint presentation: `Final_Presentation.pptx`.

The report clearly identifies validation cases and outcome-free blind behavior. No blind outcome metric is invented. If genuine outcomes later arrive, use the preserved release and existing evaluator, insert the actual metrics and reviewed cases, and export the same report and deck again. Do not retune.

The frozen handoff includes fitted pipelines, feature specifications, model parameters, thresholds, source code and pinned requirements in `Supporting_Artifacts.zip`; it is not only a predictions CSV. The original and revised releases are separately identified. Follow the actual assignment instructions for which release is to be executed; do not infer that detail from lecture examples.

Prediction artifact for the existing capacity revision: `Supporting_Artifacts.zip` → `revision_20261117/capacity_blind_submission/predictions.csv`. The original snapshot is also retained separately. Do not present both as competing post-outcome experiments. Primary input is `Account_CS_data/blind_test_features.csv`; no special use of the future input is inferred.

After actual upload, retain the real confirmation and exact timestamp. Do not create a receipt from this checklist.

## Current evidence and reader access

The current package includes the expanded existing reader notebook, read-only engineering verifier, diagram captions, and a separate exploratory diagnostic run. Repository_Manifest.json fingerprints the shipped files and archive members; it is not an upload receipt. Re-run `python3 reproducibility/verify_saved_work.py` after a package refresh.

Use reproducibility/ARTIFACT_MAP.csv for one canonical entry per requirement. Preserve the original and capacity release identities. Diagnostic plots, shuffled-label fits and learning curves are development evidence, never replacements for frozen blind predictions. Full reading/joint-judgment and defense evidence must still be actual work, not generated confirmations.

The working tree is canonical; the source ZIP is a generated snapshot. This is the only current upload checklist. History folders and superseded report/audit copies are excluded from both archives.
