"""Probability-only inference for a parameter export of the unchanged frozen forest.

No sklearn/pickle import, fitting, networking, or hidden-label lookup occurs.
The JSON stores the exact learned preprocessing and tree parameters; validation
parity is checked when export_competition.py builds the upload snapshot.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def probabilities(records, model):
    names = model['features']
    if model.get('schema') != 'frozen_forest_parameters_v1':
        raise ValueError('Unsupported model parameter schema')
    if not records:
        return np.empty(0, dtype=float)
    raw = np.asarray([[float(row[name]) if str(row[name]).strip() else np.nan
                       for name in names] for row in records], dtype=float)
    # Match NamedFeatures: infinities become missing before learned clipping.
    missing = ~np.isfinite(raw)
    raw[missing] = np.nan
    prep = model['preprocessing']
    clipped = np.clip(raw, prep['lower'], prep['upper'])
    filled = np.where(np.isnan(clipped), np.asarray(prep['median']), clipped)
    indicators = missing[:, prep['indicator_features']].astype(float)
    features = np.concatenate([filled, indicators], axis=1)
    features = (features - prep['mean']) / prep['scale']
    # sklearn's tree prediction converts the transformed array to float32.
    features = features.astype(np.float32)
    scores = np.zeros(len(records), dtype=np.float64)
    trees = model['trees']
    if not trees:
        raise ValueError('Model has no trees')
    for tree in trees:
        left = np.asarray(tree['left'], dtype=np.int64)
        right = np.asarray(tree['right'], dtype=np.int64)
        field = np.asarray(tree['feature'], dtype=np.int64)
        threshold = np.asarray(tree['threshold'], dtype=np.float64)
        leaf_probability = np.asarray(tree['positive_probability'], dtype=np.float64)
        nodes = np.zeros(len(records), dtype=np.int64)
        # Acyclic trees have at most node_count traversal steps.
        for _ in range(len(left)):
            active = np.flatnonzero(left[nodes] != -1)
            if not len(active):
                break
            current = nodes[active]
            go_left = features[active, field[current]] <= threshold[current]
            nodes[active] = np.where(go_left, left[current], right[current])
        else:
            raise ValueError('Invalid or cyclic tree')
        scores += leaf_probability[nodes]
    scores /= len(trees)
    if not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError('Invalid predicted probabilities')
    return scores


def run(input_path, model_path, output_path):
    model = json.loads(Path(model_path).read_text())
    with Path(input_path).open(newline='') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError('Duplicate input columns')
        missing = set(['observation_id', *model['features']]) - set(fields)
        if missing:
            raise ValueError('Missing required input columns: ' + ', '.join(sorted(missing)))
        records = list(reader)
    ids = [row['observation_id'] for row in records]
    if any(not value.strip() for value in ids) or len(ids) != len(set(ids)):
        raise ValueError('Observation IDs must be nonempty and unique')
    scores = probabilities(records, model)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['observation_id', 'predicted_probability'])
        writer.writerows(zip(ids, scores))
    return len(ids)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print('Wrote', run(args.input, args.model, args.output), 'probabilities.')
