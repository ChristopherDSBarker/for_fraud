"""Training-only team-source audit. Importing this module performs no I/O.

Use run(project, out) from another script, or pass --project and --out at the CLI.
The output must be new; original team files and training values stay untouched.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd


def run(project, out):
    """Compare proposed formulas with supplied training values; write evidence.

    A mismatch is a documented definition question, not permission to change X.
    No validation/blind file is read. Returns the created output directory.
    """
    ROOT, OUT = Path(project).resolve(), Path(out).resolve()
    if OUT.exists():
        raise ValueError('Use a new output directory')
    if any(OUT == ROOT / name or ROOT / name in OUT.parents for name in ['Account_CS_data','read-only']):
        raise ValueError('Protected source folder')
    (OUT/'development_evidence').mkdir(parents=True)
    d = pd.read_csv(ROOT / 'Account_CS_data/train.csv', dtype={'CIK': 'string'})
    rows = []
    for name, numerator, denominator in [('roa', 'net_income', 'total_assets')]:
        mask = d[[name, numerator, denominator]].notna().all(axis=1) & d[denominator].ne(0)
        expected = d.loc[mask, numerator] / d.loc[mask, denominator]
        rows.append(dict(feature=name, proposed_formula='net_income / total_assets', n_testable=int(mask.sum()),
            agreement_pct=float(100*np.isclose(d.loc[mask,name],expected,rtol=1e-5,atol=1e-8).mean()),
            action='Preserve supplied field; source definition/value discrepancy requires interpretation'))
    mask = d[['accruals','net_income','operating_cash_flow']].notna().all(axis=1)
    for label, expected in [('net_income - operating_cash_flow', d.net_income-d.operating_cash_flow),
                           ('(net_income - operating_cash_flow) / total_assets', (d.net_income-d.operating_cash_flow)/d.total_assets.replace(0,np.nan))]:
        m = mask & expected.notna() & np.isfinite(expected)
        rows.append(dict(feature='accruals',proposed_formula=label,n_testable=int(m.sum()),
            agreement_pct=float(100*np.isclose(d.loc[m,'accruals'],expected[m],rtol=1e-5,atol=1e-8).mean()),
            action='Team PDF gives conflicting unscaled/scaled descriptions; do not overwrite data'))
    ordered = d.sort_values(['CIK','fiscal_year']).copy()
    prior = ordered.groupby('CIK').total_assets.shift()
    year = ordered.groupby('CIK').fiscal_year.shift()
    mask = ordered.fiscal_year.sub(year).eq(1)&prior.ne(0)&prior.notna()&ordered[['asset_growth','total_assets']].notna().all(axis=1)
    expected = ordered.total_assets/prior-1
    rows.append(dict(feature='asset_growth',proposed_formula='total_assets_t / total_assets_t-1 - 1; within supplied train',n_testable=int(mask.sum()),
        agreement_pct=float(100*np.isclose(ordered.loc[mask,'asset_growth'],expected[mask],rtol=1e-5,atol=1e-8).mean()),
        action='Sparse supplied history limits this check; preserve existing growth field'))
    pd.DataFrame(rows).to_csv(OUT/'development_evidence/team_formula_checks.csv',index=False)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'read-only').iterdir() if p.is_file()}
    (OUT/'development_evidence/team_source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    text='''# Team evidence incorporated into the project
    
    All five files in read-only were inspected: both complete PDFs and all three workshop photographs. They remain unchanged. Their text is team-provided evidence; it is not an instruction to fabricate outcomes or treat every statement as verified.
    
    ## What the team sources establish
    
    - Accounting_M2_M3_Homework.pdf names Lydia Brannan and Sam Tracy, Team 5, dated November 12, 2026. It supplies substantive outcome distinctions, reporting-risk limitations, preliminary feature recommendations and cross-disciplinary checks. This is real contribution evidence.
    - Group 5_M2_3 Pre-Thursday Discussion.pdf documents AAER_related = 1 for a firm-year linked to an AAER affected period and 0 for a matched control, with labels withheld from blind inputs. It supplies a team dictionary and proposed formulas. Thus a team-level definition/dictionary exists; earlier wording that all definitions are absent is too broad.
    - unnamed.webp records a November 5, 2026 workshop listing Christopher Barker, Lydia Brannan and Sam Tracy. CS initial picks are #12/#31/#32/#39; Accounting picks are #10/#11/#39/#25/#18/#29. The sheet initially agrees on #32/#39 and records negotiation of others.
    - unnamed-2.webp records dropping #12 total_assets, #31 gross_margin and #11 inventory, and retaining #10 accounts_receivable and #25 asset_growth. The preliminary KEEP list is #10/#25/#32/#39. It records that both disciplines changed choices within groups to find better options and planned to check how the variables work together. Those notes support an actual workshop, not a completed later freeze or rehearsal.
    - unnamed-3.webp supplies the numbered field mapping. Numbers are field references rather than rankings. Identifiers/context and AAER_related are not ordinary financial predictors.
    
    ## Supported project decisions
    
    Use the workshop four-feature set as the team-supported starting point. Preserve earlier individual profiling as technical evidence and an alternative, rather than replacing the team's choices. Use the team operational label definition while preserving faculty-supplied labels. Cite both the team's definition and its limitations. Incorporate the actual workshop and Accounting homework in report §6; do not require another meeting merely to establish that this workshop occurred.
    
    ## Conflicts and limits actually stated in the sources
    
    The homework itself leaves multi-year boundaries, non-accounting AAER inclusion, control matching, control contamination and source filing versions open. These are documented uncertainties rather than reasons to pretend no label definition exists. The matrix proposes ROA = net_income / total_assets, yet the existing numerical audit finds low agreement. The matrix describes accruals as net_income minus operating_cash_flow, while the homework also describes scaling by average assets. The matrix's inventory ratio description uses average inventory/COGS while the supplied inventory_to_sales values previously matched inventory/revenue. Preserve source values and retain these conflicts in the report. Team literature mappings are proposed links; they do not replace verifying exact paper variables.
    
    The folder does not contain the required full reading briefs, the shared extension judgment, a final model-freeze decision, actual blind predictions/labels, submission evidence or a completed defense. Its own workshop explicitly says preliminary selection, not freeze. The available materials support continued implementation and meaningful collaboration credit evidence; they do not establish all seven milestones as complete.
    '''
    (OUT/'Team_Evidence_Integration.md').write_text(text)
    print(pd.DataFrame(rows).to_string(index=False))
    return OUT


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    run(args.project, args.out)
