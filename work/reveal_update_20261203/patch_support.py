from pathlib import Path
p=Path('reproducibility/verify_saved_work.py');s=p.read_text();i=s.index('\ndef run(project=PROJECT, packages=True):');new='''
def verify_aggregate_reveal(project):
    """Enumerate rounded-metric count solutions without inferring any row label."""
    path = Path(project) / 'competition_submission/top5_20261203/Aggregate_Reveal_Verification.json'
    record = json.loads(path.read_text())
    source = Path(project) / record['source']
    require(sha(source) == record['source_sha256'], 'Public receipt changed')
    receipt = json.loads(source.read_text())['candidates'][0]
    require(receipt['trial'] == 'P5_10' and receipt['public_metrics'] == record['reported_metrics'], 'Wrong aggregate source')
    n = record['public_rows']; m = record['reported_metrics']; pr = []; complete = []
    for tp in range(1, n + 1):
        for fp in range(n - tp + 1):
            if abs(tp / (tp + fp) - m['precision']) >= .00005:
                continue
            for fn in range(n - tp - fp + 1):
                if abs(tp / (tp + fn) - m['recall']) >= .00005:
                    continue
                tn = n - tp - fp - fn
                counts = [tp, fp, fn, tn]; pr.append(counts)
                if tn + fp and abs(2 * tp / (2 * tp + fp + fn) - m['f1']) < .00005 and abs(.5 * (tp / (tp + fn) + tn / (tn + fp)) - m['balanced_accuracy']) < .00005:
                    complete.append(counts)
    require(pr == record['precision_recall_solutions'], 'P/R enumeration differs')
    require(complete == record['all_metric_solutions'] == [[7, 19, 69, 207]], 'Aggregate reconstruction differs')
    return dict(candidate='P5_10',public_rows=n,derived_counts=dict(zip(['TP','FP','FN','TN'],complete[0])),precision_recall_only_solutions=len(pr),all_reported_classification_metric_solutions=len(complete),row_level_labels=False,frozen_pair_evaluated=False,scope=record['derivation_assumptions'])

''';s=s[:i]+new+s[i:];s=s.replace("'next_evaluation_step': 'After genuine outcome reveal: M6B evaluates preserved predictions without fitting',","'next_evaluation_step': 'Aggregate P5_10 blind reveal documented; row-level outcomes still needed to evaluate the preserved pair and individual blind errors',\n                'aggregate_public_reveal': verify_aggregate_reveal(project),");p.write_text(s)
p=Path('reproducibility/refresh_submission.py');s=p.read_text();key="supporting-=source";s=s.replace(key,"""# Include the completed diversified run without scratch renders or duplicate inputs.
 diverse=PROJECT/'development_diagnostics/diverse_search_20261203'
 source.update(str(p.relative_to(PROJECT)) for p in diverse.glob('*.py'))
 supporting.update(str(p.relative_to(PROJECT)) for p in diverse.glob('*') if p.is_file() and p.suffix in ['.json','.txt','.gz'])
 supporting.update(str(p.relative_to(PROJECT)) for p in (diverse/'vm_evidence').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
 supporting-=source""");s=s.replace("'blind_performance_known':False","'blind_performance_known':False,'aggregate_competition_performance_known':True,'aggregate_reveal_scope':'P5_10 on 302 public rows; no row-level labels or frozen-pair metrics'");p.write_text(s)
