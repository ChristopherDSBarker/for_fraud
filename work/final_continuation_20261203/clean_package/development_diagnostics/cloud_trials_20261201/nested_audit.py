"""Train-only nested audit of the existing 60 candidates; never deploy or upload.

This evaluates a fixed, previously explored menu. It cannot undo historical
feature discovery or turn the reused training sample into new external data.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import run_trials as existing

HERE = Path(__file__).resolve().parent


def reference_percentiles(reference, scores):
    """Midrank empirical CDF using fitting scores only; independent of test batch."""
    reference = np.sort(np.asarray(reference, dtype=float))
    if not len(reference) or not np.isfinite(reference).all():
        raise ValueError('Invalid fitting-score reference')
    return (np.searchsorted(reference, scores, side='left') +
            np.searchsorted(reference, scores, side='right')) / (2 * len(reference))


def candidates():
    return {f'{batch}{i:02}': spec
            for batch, specs in existing.specifications().items()
            for i, spec in enumerate(specs, 1)}


def evaluate(y, score):
    tn, fp, fn, tp = confusion_matrix(y, score >= .5, labels=[0, 1]).ravel()
    return {'AP': average_precision_score(y, score),
            'AUROC': roc_auc_score(y, score),
            'precision_at_0_5': tp / (tp + fp) if tp + fp else np.nan,
            'recall_at_0_5': tp / (tp + fn),
            'F1_at_0_5': 2 * tp / (2 * tp + fp + fn),
            'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp)}


def main(data, out, dry=False):
    source = Path(data).resolve()
    assert source.name == 'train.csv'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == existing.SHA
    df = pd.read_csv(source, dtype={'CIK': str, 'observation_id': str})
    assert len(df) == 1309 and df.AAER_related.sum() == 324
    assert df.observation_id.is_unique
    specs = candidates()
    assert len(specs) == 60
    # Fix the menu from the completed VM protocol, without reading its metrics.
    old_protocol = json.loads((HERE / 'evidence/protocol.json').read_text())
    assert old_protocol['batches'] == existing.specifications()
    records = df.to_dict('records')
    matrices = {b: pd.DataFrame(existing.predict.input_matrix(records, fields), columns=fields)
                for b, fields in existing.BLOCKS.items()}
    assert all(not set(x.columns) & {'CIK', 'AAER_related', 'observation_id'}
               for x in matrices.values())
    outer = list(StratifiedGroupKFold(5, shuffle=True, random_state=1337)
                 .split(df, df.AAER_related, df.CIK))
    split_rows = []
    inner_splits = []
    for fold, (a, b) in enumerate(outer, 1):
        assert not set(df.CIK.iloc[a]) & set(df.CIK.iloc[b])
        inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=9000 + fold)
                     .split(df.iloc[a], df.AAER_related.iloc[a], df.CIK.iloc[a]))
        for inner_fold, (u, v) in enumerate(inner, 1):
            assert not set(df.CIK.iloc[a[u]]) & set(df.CIK.iloc[a[v]])
            assert len(np.unique(df.AAER_related.iloc[a[u]])) == 2
            assert len(np.unique(df.AAER_related.iloc[a[v]])) == 2
            split_rows.append({'outer_fold': fold, 'inner_fold': inner_fold,
                               'inner_fit_rows': len(u), 'inner_score_rows': len(v),
                               'outer_score_rows': len(b), 'company_overlap': 0})
        inner_splits.append(inner)
    # A point's percentile must not change when another test point is appended.
    np.testing.assert_allclose(reference_percentiles([0, .5, 1], [.5]),
                               reference_percentiles([0, .5, 1], [.5, .9])[:1])
    if dry:
        print('DRY PASS: official train hash, fixed 60-menu, all nested groups, reference ranks')
        return
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError('Use a new output directory; preserve earlier research')
    if any(p in out.parts for p in ['read-only', 'Account_CS_data', 'snapshot_release_v2',
                                   'capacity_release', 'blind_submission']):
        raise ValueError('Protected output directory')
    out.mkdir(parents=True)
    protocol = {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'candidate_ids': list(specs),
        'training_sha256': existing.SHA, 'outer': {'folds': 5, 'seed': 1337, 'groups': 'CIK'},
        'inner': {'folds': 3, 'seed': '9000 + outer fold', 'groups': 'CIK'},
        'selection': 'Highest inner mean-fold AP; ties fewer fields then trial ID',
        'ensemble': 'Best inner candidate per family; top three families; equal weight. Each score is converted using its outer-fitting score reference, never the held-out score distribution.',
        'scope': 'Local exploratory nested evaluation of the fixed, previously explored 60-menu. Not pristine external validation; public result was already observed but is never read or used by this program.',
        'no_validation_or_blind_reads': True, 'no_final_refit_or_submission': True,
        'versions': {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                     'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__},
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'base_runner_sha256': hashlib.sha256((HERE / 'run_trials.py').read_bytes()).hexdigest(),
        'bootstrap': '500 company resamples of fixed pooled OOF scores; conditional interval, no refitting',
    }
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    pd.DataFrame(split_rows).to_csv(out / 'split_checks.csv', index=False)
    inner_rows = []; predictions = []; fold_rows = []; selections = []
    started = time.monotonic(); fit_count = 0
    for fold, ((a, b), inner) in enumerate(zip(outer, inner_splits), 1):
        ranking = []
        for trial, spec in specs.items():
            x = matrices[spec['block']]; ap = []
            for j, (u, v) in enumerate(inner, 1):
                pipe = existing.build(spec)
                with threadpool_limits(limits=2):
                    pipe.fit(x.iloc[a[u]], df.AAER_related.iloc[a[u]])
                    score = pipe.predict_proba(x.iloc[a[v]])[:, 1]
                fit_count += 1
                value = average_precision_score(df.AAER_related.iloc[a[v]], score)
                ap.append(value)
                inner_rows.append({'outer_fold': fold, 'trial': trial, 'inner_fold': j, 'AP': value})
            ranking.append({'trial': trial, 'kind': spec['kind'],
                            'fields': len(existing.BLOCKS[spec['block']]), 'inner_mean_AP': float(np.mean(ap))})
        ranking.sort(key=lambda r: (-r['inner_mean_AP'], r['fields'], r['trial']))
        winner = ranking[0]['trial']
        family_winners = []; seen = set()
        for row in ranking:
            if row['kind'] not in seen:
                family_winners.append(row); seen.add(row['kind'])
        members = [r['trial'] for r in family_winners[:3]]
        selections.append({'outer_fold': fold, 'winner': winner,
                           'ensemble_members': json.dumps(members),
                           'winner_inner_AP': ranking[0]['inner_mean_AP']})
        held = {}; percentile = {}
        for trial in dict.fromkeys(['A01', winner, *members]):
            spec = specs[trial]; x = matrices[spec['block']]
            pipe = existing.build(spec)
            with threadpool_limits(limits=2):
                pipe.fit(x.iloc[a], df.AAER_related.iloc[a]); fit_count += 1
                held[trial] = pipe.predict_proba(x.iloc[b])[:, 1]
                fit_score = pipe.predict_proba(x.iloc[a])[:, 1]
            percentile[trial] = reference_percentiles(fit_score, held[trial])
        arms = {'reference_forest': held['A01'], 'nested_winner': held[winner],
                'nested_rank_ensemble': np.mean([percentile[t] for t in members], axis=0)}
        for arm, score in arms.items():
            fold_rows.append({'outer_fold': fold, 'arm': arm, **evaluate(df.AAER_related.iloc[b], score)})
            predictions.extend({'outer_fold': fold, 'arm': arm, 'observation_id': df.observation_id.iloc[i],
                                'CIK': df.CIK.iloc[i], 'AAER_related': int(df.AAER_related.iloc[i]),
                                'score': float(s)} for i, s in zip(b, score))
        pd.DataFrame(inner_rows).to_csv(out / 'inner_metrics.csv', index=False)
        pd.DataFrame(fold_rows).to_csv(out / 'outer_metrics.csv', index=False)
        pd.DataFrame(predictions).to_csv(out / 'outer_predictions.csv', index=False)
        pd.DataFrame(selections).to_csv(out / 'selections.csv', index=False)
        print('OUTER_COMPLETE', fold, 'winner', winner, 'ensemble', members,
              'seconds', round(time.monotonic() - started, 2), flush=True)
    saved = pd.DataFrame(predictions); summary = []; queues = []
    for arm, q in saved.groupby('arm'):
        assert len(q) == len(df) and q.observation_id.is_unique
        ranked = q.sort_values(['score', 'observation_id'], ascending=[False, True])
        f = pd.DataFrame(fold_rows).query('arm == @arm')
        summary.append({'arm': arm, 'mean_outer_AP': f.AP.mean(), 'outer_AP_sd': f.AP.std(),
                        'pooled_AP': average_precision_score(q.AAER_related, q.score),
                        'pooled_P25': ranked.head(25).AAER_related.mean(),
                        'score_type': 'fitting-reference percentile average; not calibrated probability'
                        if arm == 'nested_rank_ensemble' else 'classifier probability'})
        for k in [5, 10, 25, 50]:
            queues.append({'arm': arm, 'k': k, 'precision': ranked.head(k).AAER_related.mean()})
    pd.DataFrame(summary).to_csv(out / 'summary.csv', index=False)
    pd.DataFrame(queues).to_csv(out / 'precision_at_k.csv', index=False)
    wide = saved.pivot(index=['observation_id', 'CIK', 'AAER_related'], columns='arm', values='score').reset_index()
    firms = np.unique(wide.CIK); index = {g: np.flatnonzero(wide.CIK.to_numpy() == g) for g in firms}
    rng = np.random.default_rng(42); differences = []
    for rep in range(500):
        take = np.concatenate([index[g] for g in rng.choice(firms, len(firms), replace=True)])
        y = wide.AAER_related.to_numpy()[take]
        if len(np.unique(y)) < 2: continue
        ap = {arm: average_precision_score(y, wide[arm].to_numpy()[take])
              for arm in ['reference_forest', 'nested_winner', 'nested_rank_ensemble']}
        for arm in ['nested_winner', 'nested_rank_ensemble']:
            differences.append({'replicate': rep, 'arm': arm, 'delta_pooled_AP': ap[arm] - ap['reference_forest']})
    boot = pd.DataFrame(differences); ci = []
    for arm, q in boot.groupby('arm'):
        low, high = np.quantile(q.delta_pooled_AP, [.025, .975])
        ci.append({'arm': arm, 'comparator': 'reference_forest', 'conditional_low': low,
                   'conditional_high': high, 'replicates': len(q)})
    boot.to_csv(out / 'bootstrap_differences.csv', index=False)
    pd.DataFrame(ci).to_csv(out / 'conditional_intervals.csv', index=False)
    receipt = {'completed_utc': datetime.now(timezone.utc).isoformat(), 'fit_count': fit_count,
               'inner_fits': 900, 'outer_folds': 5, 'seconds': time.monotonic() - started,
               'artifacts': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()},
               'frozen_models_changed': False, 'public_feedback_used_in_code': False}
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('NESTED_COMPLETE', json.dumps(receipt), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True); parser.add_argument('--out', required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(); main(args.data, args.out, args.dry_run)
