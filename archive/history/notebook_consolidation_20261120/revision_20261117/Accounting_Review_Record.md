# Accounting evidence and questions for joint review

This record connects the existing Accounting work to the implemented study. It separates source-backed answers, technical/editorial work, and proposed answers for Accounting review. It records no new meeting, message, approval or contribution. The integrated report remains the final narrative; this is supporting evidence.

## 1. Assign each issue to the right owner

| Issue | Owner | Work and evidence |
| --- | --- | --- |
| File paths and the label-file placeholder | CS/editorial | README paths qualified; report uses quoted `<your-labels.csv>` with an instructor-supplied-file note |
| Canonical code versus archive | CS | Working-tree reproducibility/ is canonical; submission/Source_Code.zip is its generated snapshot; fingerprints detect drift |
| Duplicate checklist and stale audit navigation | CS/editorial | One current checklist at submission/UPLOAD_CHECKLIST.md; obsolete copy deleted; earlier audit preserved under explicitly superseded history |
| Current milestone wording | Joint interpretation; CS maintains files | Specific evidence and limits replace old blanket engineering statuses; only M6B awaits outcome release |
| Blind-behavior wording | CS supplies counts; Accounting interprets implications | Slides 18/20 and report Section 5 lead with measured work; agreement is not accuracy |
| Feature meaning, business alternatives and error costs | Accounting-led, jointly discussed | Existing answers and review questions are below |
| Team adoption and rehearsal statements | Actual participants | Retain truthful scope statements until an actual response or event is recorded |

These editorial fixes do not require Accounting sign-off. Accounting judgment cannot be inferred from a clean file path or successful test. Historical/frozen technical state values are preserved for provenance rather than rewritten as current milestone conclusions.

## 2. Existing Accounting answers and proposed refinements

### A. What does the outcome mean?

**Introduction.** This section reconciles the team’s outcome descriptions at the firm-year level and states what the supplied label can establish.

**Recorded answer:** The November 12 homework, pages 2–3, defines AAER_related = 1 as a supplied firm-year associated with an affected reporting period, and 0 as a matched control. It recognizes enforcement selection, undetected cases and uncertain source versions. The later feature matrix, page 1, uses the same firm-year definition.

**Analysis:** Homework page 1 initially describes membership at the company level. The later firm-year explanation is more precise for this dataset. The model must preserve supplied row labels, not label every year of an AAER company positive or treat an absent label as zero. Detailed affected-year/control-selection rules remain documented limitations; no new labeling rule is implemented.

**Draft for Accounting review:** “Our target is the supplied affected-period/control label at the firm-year level. A positive prediction supports investigation; it does not establish intentional fraud. A control label does not certify that misconduct never occurred.”

**Common mistake:** Turning company-level enforcement membership into a new year-labeling algorithm.

### B. Why were inventory, total assets and gross margin dropped?

**Introduction.** This section documents the recorded reasons for excluding three candidate fields and distinguishes written decisions from the workshop photographs.

**Recorded answer:** The feature matrix, page 1, records exploring another feature instead of inventory and considering asset growth instead of total assets. Page 2 records considering other variables instead of gross margin. The photo transcription preserves blank photo reasons independently.

**Analysis:** These are real selection rationales, but they do not demonstrate that a dropped feature has no predictive value. The later gross-margin correlation is exploratory evidence, not authority to reverse the frozen feature decision.

**Draft for Accounting review:** “We selected a compact set to explore complementary accounting signals. The dropped fields remain in the original data. Their exclusion is a modeling choice, not a finding that they cannot be informative.”

**Common mistake:** Attributing later written explanations to an earlier undocumented conversation.

### C. Why does the written matrix keep more than four predictors?

**Introduction.** This section distinguishes actual team milestone choices, the implemented model specification and individual research interests.

**Recorded answer:** The matrix keeps revenue, receivables_to_revenue, inventory_to_sales and leverage in addition to accounts_receivable, asset_growth, roa and accruals. The workshop transcription identifies the latter four; the frozen locks retain those four.

**Analysis:** The user has clarified that the read-only milestones record actual team choices. The broad matrix and four-field workshop record retain their respective scopes; the release locks document which fields entered the fitted models. Individual shortlists and questions express personal investigations, not missing team approval.

**Reconciled explanation:** “The read-only milestones record our team decisions. The implemented snapshot comparison uses four fields. Individual shortlists and additional questions document personal research interests alongside the group work; they do not change the preserved pipelines.”

**Individual research direction:** Investigate how alternative representations or feature interactions explain the observed behavior, using a separate development study if pursued. This is an additional research perspective, not a prerequisite for recognizing the existing team choice.

**Common mistake:** Treating an individual research question as an unresolved team decision, or merging every personal proposal into the frozen inputs.

### D. Which accounting formulas are intended?

**Introduction.** This section compares the intended accounting formulas across team records with the numerical checks on supplied values.

**Recorded answer:** The Pre-Thursday Discussion, page 3, lists inventory relative to COGS and unscaled earnings minus operating cash flow. The later matrix, pages 1–2, defines inventory_to_sales as inventory/revenue and accruals scaled by average assets. It describes ROA using average assets with an ending-assets fallback. Existing CS formula checks document source/value differences.

**Analysis:** The later written definitions clarify intended constructs, but cannot authenticate the supplied extraction or explain every numerical disagreement. A/R skimming in the matrix is a possible internal-control concern; its connection to this firm-year financial-reporting target requires explanation rather than an assumption of equivalence.

**Draft for Accounting review:** “Use the later matrix to explain intended accounting meaning, while identifying supplied fields as supplied measures. Do not silently recalculate ROA/accruals or call them exact published formulas.”

**Accounting questions:** Is the intended inventory denominator revenue or COGS? Is average-assets scaling intended for accruals and ROA? How should receivables relate specifically to issuer financial-reporting risk, alongside legitimate credit terms and growth?

**Common mistake:** Treating a descriptive formula as proof of the actual data-generation process.

### E. Do the paper tags establish exact replication?

**Introduction.** This section distinguishes exact paper inputs, formula ingredients and related accounting concepts.

**Recorded answer:** The Accounting matrix supplies broad B/D/Bao tags. The CS feature matrix separately records exact named items, formula components, related constructs and source locations.

**Analysis:** Both records are preserved. A raw receivables amount is not an implemented DSRI. The methodological refinement does not establish that the team adopted new tags or that supplied values reproduce a paper's formulas.

**Draft for joint review:** “The original tags show the team's literature connections; the technical mapping states the type of connection. Formula equivalence requires the exact definition and data construction.”

**Common mistake:** Treating conceptual similarity as a validated paper replication.

### F. Is the review workload acceptable?

**Introduction.** This section interprets the measured review workload and identifies the business judgments needed to assess its consequences.

**Recorded evidence:** The saved validation capacity scenario for forest flags 23 rows: 14 supplied positives and nine controls, while missing 62 positives. Separately, its top-25 queue finds 16 of 76 positives: 64% precision and 21.1% recall. These are different decision rules.

**Analysis:** The tradeoff is measured. A team-approved investigation budget or FP:FN cost ratio is not established by these tables. No numeric cost optimum is claimed.

**Draft for Accounting review:** “A smaller review queue concentrates positives but misses many affected-period observations. We would interpret it as a prioritization aid alongside other controls, not a clean-reporting certificate for unflagged rows.”

**Accounting questions:** What review capacity is realistic for the stated use case? Which missed-positive and false-alert consequences should be discussed? Give qualitative reasoning if costs are unknown; do not invent dollar costs or select a new frozen cutoff.

**Common mistake:** Calling higher precision an overall improvement while omitting missed positives.

### G. Have Accounting teammates reviewed the four cases?

**Introduction.** This section separates the report’s case interpretations from evidence of actual Accounting review.

**Recorded evidence:** The report and case CSV contain validation FN OBS000266, FP OBS000581, TN OBS000632 and TP OBS000023. The retained Accounting PDFs precede this case analysis; they do not document review of those specific explanations.

**Proposed interpretations to review:** The FN combines losses, contraction and missing receivables; the FP is profitable and cash-positive, so distress is not a sufficient explanation. The TN's losses and zero revenue may have a legitimate operating-stage explanation. The TP's receivables justify recognition/collection questions but do not reveal the violation. These are hypotheses using supplied values, not authenticated case histories.

**Accounting question:** For each case, which explanation is plausible, what alternative is missing, and what evidence would distinguish them? Preserve the original case values and model contributions.

**Common mistake:** Calling an AI-assisted explanation a teammate's conclusion or a proven accounting cause.

### H. Was the narrative-text recommendation adopted, and was there a rehearsal?

**Introduction.** This section identifies the evidence needed to describe a joint recommendation or rehearsal as an actual team event.

**Recorded evidence:** The extension worksheet contains a proposed recommendation. The rehearsal document is preparation. The supplied Accounting PDFs do not establish later adoption of that wording or a rehearsal event.

**Draft for joint review:** “Narrative disclosures could add context to structured financial signals. Historical version alignment, representation dependencies and label limitations make this future work; we retain the current structured-data models.” This remains a proposal until an actual response is recorded.

**Accounting question:** Agree or amend the narrative-text rationale based on your reading. Speaking assignments and rehearsal participation must be recorded by the actual participants after they occur.

**Common mistake:** Converting proposed wording, silence or an assigned speaking role into completed collaboration evidence.

## 3. How to obtain and record the remaining answers

1. Read the recorded answer and its source page first; do not ask teammates to repeat work already documented.
2. Use C as an individual research direction. Discuss the remaining interpretive questions in D, F, G and H with Accounting teammates when useful; these are not conditions for recognizing the existing milestone choices. No message has been sent by this implementation.
3. Record the actual respondent, date, exact answer or clearly labeled paraphrase, and any supporting document. Leave absent answers absent.
4. Update the integrated report only where a real response supports a change. Do not change frozen predictors, probabilities, thresholds or preserved predictions through this review.

A concise reply can follow: “Question [C/D/F/G/H]; respondent; date; agree/amend; explanation; supporting page/file.” There is no generated sign-off or assumed response.

Only M6B is awaiting outcome release. The questions above are team interpretation tasks or documented limitations, not additional faculty holds.

## Sources and verification

- read-only/Accounting_M2_M3_Homework.pdf, pages 1–4: named authors Lydia Brannan and Sam Tracy; dated November 12, 2026.
- read-only/Accounting_M3_Feature_Decision_Matrix.pdf, pages 1–2: separate written candidate decisions and intended formulas; no additional authorship/date inferred.
- read-only/Group 5_M2_3 Pre-Thursday Discussion.pdf, pages 1–6: earlier dictionary and preliminary recommendations; no unrecorded final decision inferred.
- revision_20261117/Workshop_Decisions_Transcribed.csv and Team_Matrix_Reconciliation.csv: separate photo and written-matrix evidence.
- write_up/Integrated_Project_Report.md, Sections 4–6; revision_20261117/capacity_evidence/review_policy_comparison.csv; development_diagnostics/diagnosis_20261120/precision_at_k.csv; revision_20261117/content_revision_20261118/Validation_Case_Evidence.csv: implementation, measured tradeoffs and case evidence.

The technical verifier checks saved results and frozen artifacts. It cannot establish a student's judgment, a meeting, or an Accounting response. This record is a source-backed synthesis and a prepared review aid, not a claim that those responses have occurred.

Reconciliation basis: the user clarified in this project chat that read-only milestones are actual team choices and other individual investigations express personal research interests. This clarification does not establish a new meeting, a new model freeze, extension adoption or rehearsal.
