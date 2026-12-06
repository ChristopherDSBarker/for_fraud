"""Diagnose saved models without changing their frozen submission.

Fresh fits here are isolated training-only diagnostics, not replacement models.
Use --out with a NEW folder; original artifacts are never overwritten.
No blind input, blind prediction or blind outcome file is opened.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/cs330_diagnostic_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import risk_workflow as workflow


def out_of_fold(model, frame, y, folds):
    """Each training row gets a score from a model fitted on other companies."""
    scores = np.full(len(frame), np.nan)
    for fit, hold in folds:
        fitted = clone(model).fit(frame.iloc[fit], y[fit])
        scores[hold] = fitted.predict_proba(frame.iloc[hold])[:, 1]
    if not np.isfinite(scores).all():
        raise ValueError('OOF scores do not cover the complete training sample')
    return scores


def shuffle_company_blocks(frame, y, rng):
    """Swap label sequences between companies with the same sampled row count.

    Sorting within each company by fiscal year preserves label sequence order.
    This respects more within-company dependence than row shuffling, but does
    not establish exchangeability across companies, industries or calendar years.
    """
    sizes = {}
    for _, group in frame.groupby('CIK', sort=True):
        positions = group.sort_values('fiscal_year').index.to_numpy()
        sizes.setdefault(len(positions), []).append(positions)
    shuffled = y.copy()
    for blocks in sizes.values():
        order = rng.permutation(len(blocks))
        for target, source in zip(blocks, order):
            shuffled[target] = y[blocks[source]]
    return shuffled


def main(out, permutations=20):
    out = Path(out).resolve()
    allowed = PROJECT / 'development_diagnostics'
    if allowed != out and allowed not in out.parents:
        raise ValueError('Keep exploratory outputs inside development_diagnostics/')
    if out.exists():
        raise ValueError('Output exists; choose a new folder to preserve prior evidence')
    out.mkdir(parents=True)
    # Named development sources only: do not scan the data folder for other CSVs.
    train, validation = workflow.load_development()
    manifest = json.loads((PROJECT / 'artifacts/m5_development/development_manifest.json').read_text())
    candidates = pd.read_csv(PROJECT / 'revision_20261117/Feature_Decision_Matrix.csv').feature.tolist()
    rows = []
    for field in candidates:
        values = train[field]
        paired = pd.DataFrame({'X': values, 'Y': train.AAER_related}).dropna()
        rows.append(dict(feature=field, n_pairs=len(paired), missing_pct=100 * values.isna().mean(),
                         spearman_rho=paired.X.corr(paired.Y, method='spearman'),
                         frozen_input=field in workflow.FEATURES))
    signal = pd.DataFrame(rows)
    signal['absolute_rho'] = signal.spearman_rho.abs()
    signal.sort_values('absolute_rho', ascending=False).to_csv(out / 'univariate_signal.csv', index=False)
    y = train.AAER_related.to_numpy()
    folds = workflow.materialize_folds(train)
    # Fixed original folds/settings: this conditions on earlier model selection.
    # It does not repeat feature or hyperparameter selection inside each shuffle.
    null_rows, observed_rows, learning_rows = [], [], []
    for kind in ['model1', 'model2']:
        model = workflow.build_pipeline(kind).set_params(**manifest['models'][kind]['best_params'])
        actual = out_of_fold(model, train, y, folds)
        actual_ap = average_precision_score(y, actual)
        observed_rows.append(dict(model=kind, pooled_training_oof_ap=actual_ap,
                                  training_positive_share=float(y.mean())))
        print(kind, 'training OOF AP', round(actual_ap, 4), flush=True)
        for method in ['row_shuffle', 'company_block_shuffle']:
            rng = np.random.default_rng(20261120)
            for repeat in range(permutations):
                shuffled = (rng.permutation(y) if method == 'row_shuffle'
                            else shuffle_company_blocks(train, y, rng))
                scores = out_of_fold(model, train, shuffled, folds)
                null_rows.append(dict(model=kind, null_method=method, repeat=repeat + 1,
                                      pooled_training_oof_ap=average_precision_score(shuffled, scores)))
            print(kind, method, permutations, 'completed', flush=True)
        # Sample whole fit-side companies; each held-out fold stays identical.
        for fold_number, (fit, hold) in enumerate(folds):
            groups = train.iloc[fit].CIK.unique().to_numpy(dtype=object).copy()
            np.random.default_rng(330 + fold_number).shuffle(groups)
            for fraction in [0.2, 0.4, 0.6, 0.8, 1.0]:
                selected = set(groups[:max(2, int(np.ceil(len(groups) * fraction)))])
                subset = fit[train.iloc[fit].CIK.isin(selected).to_numpy()]
                if len(np.unique(y[subset])) != 2:
                    raise ValueError('A learning-curve subset lacks a class')
                fitted = clone(model).fit(train.iloc[subset], y[subset])
                learning_rows.append(dict(model=kind, fold=fold_number, fraction=fraction,
                    fit_rows=len(subset), fit_firms=len(selected),
                    train_ap=average_precision_score(y[subset], fitted.predict_proba(train.iloc[subset])[:, 1]),
                    heldout_ap=average_precision_score(y[hold], fitted.predict_proba(train.iloc[hold])[:, 1]),
                    heldout_base_rate=float(y[hold].mean())))
    null = pd.DataFrame(null_rows); null.to_csv(out / 'shuffle_null.csv', index=False)
    observed = pd.DataFrame(observed_rows); observed.to_csv(out / 'training_oof.csv', index=False)
    learning = pd.DataFrame(learning_rows); learning.to_csv(out / 'learning_curve.csv', index=False)
    null_summary = []
    for (model, method), part in null.groupby(['model', 'null_method']):
        actual_ap = float(observed.set_index('model').loc[model, 'pooled_training_oof_ap'])
        null_summary.append(dict(model=model, null_method=method, observed_training_oof_ap=actual_ap,
             null_min=part.pooled_training_oof_ap.min(), null_max=part.pooled_training_oof_ap.max(),
             null_q025=part.pooled_training_oof_ap.quantile(.025),
             null_q975=part.pooled_training_oof_ap.quantile(.975),
             exceedances=int((part.pooled_training_oof_ap >= actual_ap).sum()),
             repeats=permutations))
    pd.DataFrame(null_summary).to_csv(out / 'shuffle_summary.csv', index=False)
    # Validation diagnostics reuse preserved scores, without a new fit or cutoff choice.
    saved = pd.read_csv(PROJECT / 'artifacts/m5_development/validation_predictions.csv')
    capacity = json.loads((PROJECT / 'revision_20261117/capacity_release/snapshot_lock.json').read_text())
    precision_rows, calibration_rows, cost_rows, brier_rows = [], [], [], []
    for model in ['model1', 'model2']:
        scores = saved[f'{model}_score']
        target = saved.AAER_related.to_numpy()
        ranked = saved.sort_values([f'{model}_score', 'observation_id'], ascending=[False, True])
        for k in [10, 25, 50]:
            found = int(ranked.head(k).AAER_related.sum())
            precision_rows.append(dict(model=model, k=k, positives_found=found, precision=found/k,
                recall=found/int(target.sum()), lift=(found/k)/target.mean(),
                scope='Validation only; deterministic observation_id order breaks score ties'))
        bins = pd.qcut(scores, q=10, duplicates='drop')
        for interval, part in saved.assign(score_bin=bins).groupby('score_bin', observed=True):
            calibration_rows.append(dict(model=model, score_bin=str(interval), n=len(part),
                mean_score=part[f'{model}_score'].mean(), observed_positive_rate=part.AAER_related.mean()))
        brier_rows.append(dict(model=model, brier=brier_score_loss(target, scores),
            training_prevalence_constant_brier=brier_score_loss(target, np.repeat(y.mean(), len(target)))))
        # Costs are declared scenarios, not empirical audit costs or new policies.
        policies = {'original': manifest['models'][model]['threshold'],
                    'capacity_revision': capacity['models'][model]['threshold']}
        for policy, threshold in policies.items():
            flags = scores >= threshold
            fp = int(((target == 0) & flags).sum())
            fn = int(((target == 1) & ~flags).sum())
            for fn_cost in [1, 2, 5, 10, 25, 50, 100]:
                cost_rows.append(dict(model=model, policy=policy, cost_fp=1, cost_fn=fn_cost,
                    fp=fp, fn=fn, total_cost_units=fp + fn_cost * fn,
                    cost_per_validation_row=(fp + fn_cost * fn)/len(target)))
    for filename, records in [('precision_at_k.csv', precision_rows), ('calibration_bins.csv', calibration_rows),
                              ('brier_scores.csv', brier_rows), ('cost_scenarios.csv', cost_rows)]:
        pd.DataFrame(records).to_csv(out / filename, index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, model in zip(axes, ['model1', 'model2']):
        means = learning[learning.model == model].groupby('fraction')[['train_ap', 'heldout_ap']].mean()
        ax.plot(means.index, means.train_ap, 'o-', label='Fit-side AP')
        ax.plot(means.index, means.heldout_ap, 'o-', label='Held-out companies AP')
        ax.axhline(y.mean(), color='gray', linestyle='--', label='Training positive share')
        ax.set(title=model, xlabel='Fraction of fit-side companies', ylabel='Average precision', ylim=(0, 1))
        ax.legend(fontsize=8)
    fig.savefig(out / 'learning_curve.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for model in ['model1', 'model2']:
        part = pd.DataFrame(precision_rows);part = part[part.model == model]
        axes[0].plot(part.k, part.precision, 'o-', label=model)
        part = pd.DataFrame(calibration_rows);part = part[part.model == model]
        axes[1].plot(part.mean_score, part.observed_positive_rate, 'o-', label=model)
    axes[0].axhline(saved.AAER_related.mean(), color='gray', linestyle='--')
    axes[0].set(title='Validation review budgets', xlabel='Rows reviewed k', ylabel='Precision@k', ylim=(0, 1))
    axes[1].plot([0, 1], [0, 1], '--', color='gray')
    axes[1].set(title='Validation calibration diagnostic', xlabel='Mean saved score', ylabel='Observed positive share', xlim=(0, 1), ylim=(0, 1))
    costs = pd.DataFrame(cost_rows)
    for (model, policy), part in costs.groupby(['model', 'policy']):
        axes[2].plot(part.cost_fn, part.cost_per_validation_row, label=model + ' ' + policy)
    axes[2].set(title='Fixed-policy cost scenarios', xlabel='FN cost / FP cost', ylabel='Cost units per validation row', xscale='log')
    for ax in axes:ax.legend(fontsize=7)
    fig.savefig(out / 'review_diagnostics.png', dpi=160); plt.close(fig)
    provenance = {'created_utc': datetime.now(timezone.utc).isoformat(), 'seed': 20261120,
        'permutations_per_model_per_null': permutations,
        'source_hashes': {name: workflow.sha(PROJECT/'Account_CS_data'/name)
                          for name in ['train.csv', 'validation.csv']},
        'fitted_pipeline_parameters': {m: manifest['models'][m]['best_params'] for m in manifest['models']},
        'blind_data_or_outcomes_opened': False, 'frozen_files_changed': False,
        'scope': 'Exploratory diagnostics after earlier blind scoring; not a new freeze or unbiased selection-adjusted test',
        'null_limitations': '20 repeats give coarse bands. Row shuffle breaks firm dependence. Equal-size firm-block shuffle preserves label sequences but needs exchangeability assumptions. Fixed folds/parameters were selected earlier; no formal confirmatory p-value is claimed.',
        'learning_curve_limitations': 'Fixed original settings; company subsets, not a new tuning search. Higher-sample behavior cannot be extrapolated as a proven ceiling.',
        'operational_limitations': 'Validation case/control prevalence; no cost optimum, calibrated replacement, blind performance, or promised AUROC improvement.'}
    (out/'run_manifest.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(json.dumps(null_summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--permutations', type=int, default=20)
    args = parser.parse_args()
    if args.permutations < 20:
        parser.error('Use at least 20 permutations for this declared diagnostic')
    with threadpool_limits(limits=1):
        main(args.out, args.permutations)
