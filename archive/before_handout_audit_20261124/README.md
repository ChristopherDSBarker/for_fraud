# AIS and AI ML financial reporting risk project

The forest ranks the supplied validation observations better than logistic regression (AP 0.455 versus 0.384), but its original cutoff creates many false alerts. Four worked validation cases explain how financial patterns, missing values and legitimate business mechanisms can lead to correct and incorrect flags. Predictions for 339 blind observations are preserved; outcome-based evaluation is M6B after release.

Read the seven milestone notebooks below in order. Each opens with its own finding, includes saved outputs, and explains what the evidence supports. M7 contains the shared glossary and integrated narrative. The faculty PDF at `reference/CS_Accounting_Project_Handoutv2.pdf` is the requirements authority.

Start with [milestone_all.ipynb](write_up/milestone_all.ipynb) for the self-contained summary, three feature layers, inline results and cases, T-chart and saved-data graphs. It is supporting navigation, not an additional milestone or final deliverable.

| Milestone | Canonical notebook |
| --- | --- |
| M1: research briefs and synthesis | [Milestone_1.ipynb](write_up/Milestone_1.ipynb) |
| M2: labels and uncertainty | [Milestone_2_Outcome_Label_Design.ipynb](write_up/Milestone_2_Outcome_Label_Design.ipynb) |
| M3: team features and individual inquiries | [Milestone_3_Feature_Design_Profiling.ipynb](write_up/Milestone_3_Feature_Design_Profiling.ipynb) |
| M4: time design and preprocessing | [Milestone_4_Data_Time_Audit.ipynb](write_up/Milestone_4_Data_Time_Audit.ipynb) |
| M5: model comparison and preserved freezes | [Milestone_5_Model_Development.ipynb](write_up/Milestone_5_Model_Development.ipynb) |
| M6: predictions, behavior and M6B evaluation | [Milestone_6_Blind_Test_and_Reveal.ipynb](write_up/Milestone_6_Blind_Test_and_Reveal.ipynb) |
| M7: integrated report, contribution evidence and defense | [Milestone_7_Integrated_Defense.ipynb](write_up/Milestone_7_Integrated_Defense.ipynb) |

The notebooks are the working analysis. The report PDF/Word and slide deck are final deliverable exports required by the handout. M6B adds genuine outcome-based evaluation after release.

Account_CS_data/, read-only/, fitted models, release locks and predictions are preserved supporting inputs/evidence. Python utilities and pinned requirements support execution and serialization; they do not add assignment requirements. Run python3 reproducibility/verify_saved_work.py to verify saved artifacts and the handoff. Tests use isolated fixtures rather than project blind labels.

Superseded Markdown guides and duplicate walkthroughs are preserved under archive/history/notebook_consolidation_20261120/ and excluded from submission. The source ZIP is a generated snapshot of the working tree.

## Two feature sets, two purposes

The team-selected model inputs are `accounts_receivable`, `asset_growth`, `roa`, and `accruals`, supported by the team records in `read-only/` and preserved pipeline locks. The extended candidate list in Milestone 3 supports further profiling, individual research questions, transformations, and documented experiments. It is not a replacement model specification. A Keep recommendation in the extended analysis does not add a field to a frozen pipeline. The faculty handout governs requirements; team records establish choices and release locks establish fitted inputs.

## Canonical locations and handoff

The seven notebooks in `write_up/` are the milestone analysis; `submission/` contains the report, deck and generated packages. `revision_20261117/` and the retained evidence/release subfolders of `completion_m4_m7/` support those notebooks. `archive/` preserves superseded material and is excluded from the submission; neither release is called officially accepted without external evidence.

- Report: `submission/Integrated_Project_Report.pdf` (exported from the report-marked cells in M7).
- Presentation: `submission/Final_Presentation.pptx`.
- Verify the handoff from the project root: `python3 reproducibility/verify_saved_work.py`.
- `Source_Code.zip`: seven notebooks, executable helpers, tests and dependency/configuration files.
- `Supporting_Artifacts.zip`: faculty reference/data, team records, figures, saved metrics, fitted releases, predictions and receipts. Extract both ZIPs into the same folder, preserving paths.

The manifest fingerprints these generated snapshots. It is an integrity record, not assignment authority. The faculty PDF defines requirements; original team records document choices; frozen release locks preserve fitted configurations. M6B requires released outcomes. Other evidence limits are listed in M7's faculty requirement completion audit.

## Faculty rubric coverage

`reproducibility/ARTIFACT_MAP.csv` maps the seven milestones to handout pages. Its `rubric_evidence` column links to `reproducibility/Handout_72_Criterion_Evidence.csv`, the current criterion-level record, also displayed in M7. This is a derived coverage record, not a self-assessment or grade prediction. Read status together with evidence scope and remaining limits: validation substitutions do not satisfy blind-result requirements, and “not claimed” does not waive an assigned requirement. The previous record is archived as superseded.

The Accounting rubric contains a printed allocation inconsistency: its six detailed feature rows sum to 23, although the section heading says 25; all detailed Accounting rows sum to 98 while the overview says 100. The record preserves the printed row values and does not invent the missing two-point allocation. No earned points or percentages are calculated.
