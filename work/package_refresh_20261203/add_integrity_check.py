from pathlib import Path
p=Path('reproducibility/verify_saved_work.py');s=p.read_text();position=s.index('\ndef verify_requirement_map(')
new='''
def verify_challenger_search(project):
    """Recompute the December 3 rankings from saved arrays, without fitting.

    Hashes preserve raw provenance. The metric loop also catches a stale summary
    even when its text looks plausible. Bootstrap bounds remain conditional saved
    evidence; this check does not rerun the search or imply blind accuracy.
    """
    project = Path(project).resolve()
    root = project / 'development_diagnostics/cloud_trials_20261203'
    receipt = json.loads((root / 'verification_receipt.json').read_text())
    evidence = root / 'vm_evidence/cs330-challengers-20261203'
    for name, expected in receipt['source_files'].items():
        path = (evidence / name).resolve()
        require(evidence.resolve() in path.parents and path.is_file(),
                'Challenger evidence missing or outside its run folder: ' + name)
        require(sha(path) == expected, 'Challenger evidence fingerprint differs: ' + name)
    results = evidence / 'results'
    protocol = json.loads((results / 'protocol.json').read_text())
    require(sha(project / 'Account_CS_data/train.csv') == protocol['training_sha256'],
            'Challenger training source differs')
    y = pd.read_csv(project / 'Account_CS_data/train.csv').AAER_related.to_numpy()
    require(len(protocol['specifications']) == 150, 'Challenger protocol budget differs')
    def metrics(scores):
        require(scores.shape == (5, len(y)) and np.isfinite(scores).all(),
                'Challenger OOF population differs')
        return (float(np.mean([average_precision_score(y, row) for row in scores])),
                float(np.mean([roc_auc_score(y, row) for row in scores])))
    with np.load(results / 'baselines.npz') as arrays:
        baselines = {name: metrics(arrays[name]) for name in arrays.files}
    total = 0
    for batch in range(1, 6):
        folder = results / f'pass_{batch}'
        summary = pd.read_csv(folder / 'summary.csv')
        run_receipt = json.loads((folder / 'receipt.json').read_text())
        expected = {item['trial'] for item in protocol['specifications'] if item['batch'] == batch}
        require(len(summary) == 30 and set(summary.trial) == expected,
                'Challenger pass inventory differs')
        for row in summary.itertuples():
            with np.load(folder / (row.trial + '.npz')) as arrays:
                ap, auc = metrics(arrays['scores'])
            require(abs(ap-row.ap) < 1e-12 and abs(auc-row.auroc) < 1e-12,
                    'Challenger saved metrics differ: ' + row.trial)
            total += 1
        best = summary.sort_values(['ap', 'trial'], ascending=[False, False]).iloc[0]
        require(best.trial == run_receipt['best']['trial'] and
                abs(best.ap-run_receipt['best']['ap']) < 1e-12,
                'Challenger selected-trial receipt differs')
        for name, comparison in run_receipt['comparisons'].items():
            ap, auc = baselines[name]
            require(abs(ap-comparison['baseline_ap']) < 1e-12 and
                    abs(auc-comparison['baseline_auroc']) < 1e-12 and
                    abs(best.ap-ap-comparison['ap_gain']) < 1e-12,
                    'Challenger matched reference differs')
        eligible = all(item['adjusted_lower'] > 0 and item['gate'] and
                       best.auroc >= item['baseline_auroc']
                       for item in run_receipt['comparisons'].values())
        require(eligible == run_receipt['eligible_for_submission'] and not eligible,
                'Challenger promotion status differs')
    for name, expected in json.loads((root / 'protected_baseline.json').read_text()).items():
        require(sha(project / name) == expected, 'Protected evidence changed: ' + name)
    return {'trials_recomputed': total, 'reference_arms': len(baselines),
            'metric_tolerance': 1e-12, 'eligible_passes': 0,
            'models_fitted': False, 'blind_data_read': False,
            'scope': 'Saved OOF metrics and conditional promotion receipts, no independent bootstrap or hidden-public confirmation'}

'''
s=s[:position]+new+s[position:];s=s.replace("'parameter_tuning_C': verify_parameter_tuning(project),", "'parameter_tuning_C': verify_parameter_tuning(project),\n                'challenger_search_150': verify_challenger_search(project),")
p.write_text(s)
