"""Additive M4-M7 development evidence. Never reads blind observations or labels.

Run: python3 complete_milestones.py --project /path/to/project --out NEW_DIRECTORY
The existing risk_workflow.py remains the source for pipeline components.
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import platform
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from threadpoolctl import threadpool_limits


def save_json(path, value):
    """Save finite JSON evidence; reject NaN so missing results cannot look valid."""
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + '\n')


def digest(path):
    """Identify exact bytes, rather than assuming a same-named file is unchanged."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(project, out):
    """Build additional development evidence in a NEW folder.

    Inputs: project root containing existing workflow, data and model manifests.
    Returns: output Path. Side effects: creates only the requested output tree.
    Never reads blind features or labels. Existing fitted models stay unchanged.
    """
    project, out = Path(project).resolve(), Path(out).resolve()
    if out.exists():
        raise ValueError('Use a new output directory; prior evidence must be preserved')
    if any(out == project / name or (project / name) in out.parents for name in ['Account_CS_data', 'read-only']):
        raise ValueError('Source data are protected')
    # Load this selected project explicitly: reusable across different checkouts
    # in the same Python process, without accidentally reusing a cached module.
    spec = importlib.util.spec_from_file_location('risk_workflow', project/'risk_workflow.py')
    w = importlib.util.module_from_spec(spec)
    sys.modules['risk_workflow'] = w
    spec.loader.exec_module(w)
    if w.ROOT != project:
        raise ValueError('Selected workflow belongs to a different project')
    train, validation = w.load_development()
    original = project / 'artifacts/m5_development'
    manifest = json.loads((original / 'development_manifest.json').read_text())
    for filename, expected in manifest['source_hashes'].items():
        if digest(project / 'Account_CS_data' / filename) != expected:
            raise ValueError('Development source changed: ' + filename)
    out.mkdir(parents=True)
    records, thresholds, cases, interpretation, checks = [], [], [], [], []
    # Fixed thread count makes classroom machines predictable and reproducible.
    with threadpool_limits(limits=1):
        for kind in ['model1', 'model2']:
            model_path = original / (kind + '.joblib')
            assert digest(model_path) == manifest['models'][kind]['model_sha256']
            model = joblib.load(model_path)
            score = model.predict_proba(validation)[:, 1]
            threshold = manifest['models'][kind]['threshold']
            row = w.metrics(validation[w.LABEL], score, threshold)
            records.append(dict(experiment='existing_snapshot', model=kind, **row))
            expected = next(r for r in manifest['validation_metrics'] if r['model'] == kind)
            for key in ['average_precision', 'auroc', 'f1', 'tn', 'fp', 'fn', 'tp']:
                np.testing.assert_allclose(row[key], expected[key], atol=1e-12)
            # Fold-fitted scores for development sensitivity, never a blind estimate.
            # Each held-out fold is scored by a newly cloned/fitted pipeline.
            # These OOF scores still reuse previously tuned hyperparameters.
            oof = cross_val_predict(model, train, train[w.LABEL], cv=w.materialize_folds(train),
                                     method='predict_proba', n_jobs=1)[:, 1]
            for t in [.1, .2, .3, .4, .5, .6, .7, .8, .9]:
                m = w.metrics(train[w.LABEL], oof, t)
                thresholds.append(dict(model=kind, source='training OOF; parameters previously tuned on this training set',
                    alert_share=float((oof >= t).mean()), **m))
            pred = (score >= threshold).astype(int)
            kind_cases = validation[['observation_id', 'CIK', 'fiscal_year', w.LABEL] + w.FEATURES].copy()
            kind_cases['model'], kind_cases['score'], kind_cases['prediction'] = kind, score, pred
            kind_cases['case_type'] = np.select([
                (pred == 1) & validation[w.LABEL].eq(1), (pred == 0) & validation[w.LABEL].eq(0),
                (pred == 1) & validation[w.LABEL].eq(0)], ['TP', 'TN', 'FP'], default='FN')
            kind_cases['evidence_scope'] = 'development validation; NOT blind results'
            kind_cases['accounting_cause'] = 'Pending actual source/case review; not inferred from classification'
            cases.append(kind_cases)
            imp = permutation_importance(model, validation, validation[w.LABEL], scoring='average_precision',
                                         n_repeats=10, random_state=42, n_jobs=1)
            for f in w.FEATURES:
                i = validation.columns.get_loc(f)
                interpretation.append(dict(model=kind, feature=f, method='validation permutation AP decrease',
                    effect=float(imp.importances_mean[i]), variability=float(imp.importances_std[i]),
                    limitation='Descriptive and correlation-sensitive; not causal or a selection rule'))
            if kind == 'model1':
                names = model.named_steps['impute'].get_feature_names_out(w.FEATURES)
                for f, coefficient in zip(names, model.named_steps['model'].coef_[0]):
                    interpretation.append(dict(model=kind, feature=f, method='coefficient per scaled input unit',
                        effect=float(coefficient), variability=None,
                        limitation='Conditional association after clipping/imputation/scaling; not a raw-unit effect'))
            checks.append(dict(check=kind + ' reproduces saved validation metrics', result='PASS'))
    # Decision baselines share the same validation observations.
    for name, prediction in [('always_negative', np.zeros(len(validation))), ('always_positive', np.ones(len(validation)))]:
        scores = np.full(len(validation), float(train[w.LABEL].mean()))
        records.append(dict(experiment='snapshot_baseline', model=name,
                            **w.metrics(validation[w.LABEL], scores, 1. if name == 'always_negative' else 0.)))
    pd.DataFrame(records).to_csv(out / 'snapshot_comparison.csv', index=False)
    pd.DataFrame(thresholds).to_csv(out / 'training_threshold_sensitivity.csv', index=False)
    all_cases = pd.concat(cases, ignore_index=True)
    all_cases.to_csv(out / 'validation_case_review.csv', index=False)
    representatives = all_cases.sort_values(['model', 'case_type', 'observation_id']).groupby(['model', 'case_type']).head(1)
    representatives.to_csv(out / 'representative_validation_cases.csv', index=False)
    pd.DataFrame(interpretation).to_csv(out / 'model_interpretation.csv', index=False)
    # Additional timing experiment, preserving original models and feature strategy.
    reference = pd.read_csv(project / 'Account_CS_data/sec_filing_reference.csv', dtype={'CIK': 'string'})
    dates = reference[['observation_id', 'filing_date']].copy()
    dates['filing_date'] = pd.to_datetime(dates.filing_date, errors='raise')
    lag_frames, coverage = [], []
    for split, frame in [('train', train), ('validation', validation)]:
        lag = w.exact_lag1(frame).merge(dates.rename(columns={'filing_date': 'target_reference_date'}),
            on='observation_id', validate='one_to_one').merge(dates.rename(columns={
            'observation_id': 'source_observation_id', 'filing_date': 'source_reference_date'}),
            on='source_observation_id', how='left', validate='many_to_one')
        lag['eligibility_reason'] = np.select([lag.source_observation_id.isna(),
            lag.source_reference_date.isna() | lag.target_reference_date.isna(),
            lag.source_reference_date > lag.target_reference_date],
            ['no exact prior-year row in supplied split', 'missing reference date', 'source reference later than target reference'],
            default='eligible for relative-date sensitivity experiment only')
        eligible = lag.eligibility_reason.eq('eligible for relative-date sensitivity experiment only')
        lag['eligible'] = eligible
        lag.to_csv(out / (split + '_lag_eligibility.csv'), index=False)
        for reason, group in lag.groupby('eligibility_reason'):
            coverage.append(dict(split=split, reason=reason, n=len(group), positives=int(group[w.LABEL].sum()),
                                 prevalence=float(group[w.LABEL].mean())))
        lag_frames.append(lag.loc[eligible].reset_index(drop=True))
    pd.DataFrame(coverage).to_csv(out / 'lag_population_changes.csv', index=False)
    a, b = lag_frames
    cv = list(StratifiedGroupKFold(3, shuffle=True, random_state=42).split(a, a[w.LABEL], a.CIK))
    assignments = a[['observation_id', 'CIK', 'fiscal_year']].copy()
    assignments['fold'] = 0
    for number, (fit, hold) in enumerate(cv, 1):
        assert not set(a.iloc[fit].CIK) & set(a.iloc[hold].CIK)
        assert a.iloc[fit][w.LABEL].nunique() == a.iloc[hold][w.LABEL].nunique() == 2
        assignments.loc[hold, 'fold'] = number
    assignments.to_csv(out / 'lag_cv_folds.csv', index=False)
    # The lag experiment is an alternative; it never replaces original models.
    results, models = [], {}
    with threadpool_limits(limits=1):
        for kind in ['model1', 'model2']:
            grid = {'model__C': [.01, .1, 1, 10], 'model__class_weight': [None, 'balanced']} if kind == 'model1' else {
                'model__max_depth': [3, 6], 'model__min_samples_leaf': [5, 10], 'model__class_weight': [None, 'balanced_subsample']}
            search = GridSearchCV(w.build_pipeline(kind), grid, scoring='average_precision', cv=cv, n_jobs=1, error_score='raise')
            search.fit(a, a[w.LABEL])
            pd.DataFrame(search.cv_results_).to_csv(out / (kind + '_lag_search.csv'), index=False)
            oof = cross_val_predict(search.best_estimator_, a, a[w.LABEL], cv=cv, method='predict_proba', n_jobs=1)[:, 1]
            t = w.choose_threshold(a[w.LABEL], oof)
            s = search.predict_proba(b)[:, 1]
            results.append(dict(model=kind, **w.metrics(b[w.LABEL], s, t)))
            joblib.dump(search.best_estimator_, out / (kind + '_lag_development.joblib'))
            models[kind] = dict(parameters=search.best_params_, threshold=t, cv_ap=search.best_score_,
                pipeline_sha256=digest(out / (kind + '_lag_development.joblib')))
    pd.DataFrame(results).to_csv(out / 'lag_validation_metrics.csv', index=False)
    save_json(out / 'evidence_manifest.json', dict(status='DEVELOPMENT_ONLY_NOT_FROZEN',
        source_hashes=manifest['source_hashes'], workflow_sha256=digest(project / 'risk_workflow.py'),
        extension_sha256=digest(Path(__file__)), python=platform.python_version(),
        packages={name: importlib.import_module(name).__version__ for name in ['numpy', 'pandas', 'sklearn', 'joblib']},
        blind_data_read=False, prior_models_preserved=True, checks=checks,
        lag_models=models, lag_train_n=len(a), lag_validation_n=len(b),
        lag_limitations=['Relative reference dates are not verified feature availability dates.',
            'History restriction changes sample prevalence and population; do not compare aggregate scores as a controlled timing effect.',
            'Three grouped folds are shared by the two lag models; years overlap.',
            'OOF threshold uses parameters tuned on the same training data; this is development evidence.',
            'No final timing choice, model freeze, blind prediction or reveal is asserted.']))
    print('Added verified snapshot reproduction, baselines, interpretations, case review, training threshold diagnostics and prior-year sensitivity.', flush=True)
    print('Lag training / validation:', len(a), len(b), flush=True)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    run(args.project, args.out)
