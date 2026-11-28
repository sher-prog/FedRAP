"""Score exported recommendation pickles with the Paper 2 metric set."""
import argparse
import glob
import os
import pickle
import re

import numpy as np
import pandas as pd


def _read(path):
    df = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    df = df.rename(columns={'user_id:token': 'user_id', 'item_id:token': 'item_id'})
    return df[(df['item_id'] != '') & (df['user_id'] != '')]


def load_reference(data_dir, dataset):
    test = _read(os.path.join(data_dir, dataset + '.test.inter'))
    groundtruth = test.groupby('user_id')['item_id'].apply(set)

    full = _read(os.path.join(data_dir, dataset + '.inter'))
    item_pop = full.groupby('item_id').size() / full['user_id'].nunique()
    user_pop = (full.groupby('user_id')['item_id'].apply(list)
                    .apply(lambda iids: float(np.mean([item_pop.get(i, 0.0) for i in iids]))))
    return groundtruth, item_pop, user_pop


def per_user(recs, groundtruth, item_pop, user_pop, nodp=None):
    rows = []
    for uid, items in recs.items():
        uid = str(uid)
        items = [str(i) for i in items]
        gt = groundtruth.get(uid)
        if gt is None or not gt:
            continue

        row = {
            'uid': uid,
            'recall': len(gt & set(items)) / len(gt),
            'arp': float(np.mean([item_pop.get(i, 0.0) for i in items])),
            'upp': float(user_pop.get(uid, np.nan)),
        }
        if nodp is not None:
            base = set(str(i) for i in nodp.get(uid, []))
            cur = set(items)
            union = len(cur | base)
            row['jaccard'] = len(cur & base) / union if union else 1.0
            row['impacted'] = 0.0 if cur == base else 1.0
        rows.append(row)
    return pd.DataFrame(rows)


def find_pickles(saved_dir, models):
    found = {}
    for model in models:
        pattern = os.path.join(saved_dir, model, '*', model + '-seed*.pkl')
        for path in sorted(glob.glob(pattern)):
            eps = os.path.basename(os.path.dirname(path))
            seed = re.search(r'seed(\d+)\.pkl$', path).group(1)
            found[(model, eps, seed)] = path
    return found


def load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--saved_dir', default='saved/ml1m')
    parser.add_argument('--dataset', default='ml1m')
    parser.add_argument('--models', nargs='+', default=['FedRAP', 'Popularity', 'Random'])
    parser.add_argument('--csv', default='results/metrics.csv')
    parser.add_argument('--groups', type=int, default=3)
    args = parser.parse_args()

    groundtruth, item_pop, user_pop = load_reference(args.data_dir, args.dataset)
    print('reference: {} test users, {} items, {} profile users'.format(
        len(groundtruth), len(item_pop), len(user_pop)))

    found = find_pickles(args.saved_dir, args.models)
    if not found:
        raise SystemExit('no pickles under ' + args.saved_dir)

    summary, group_rows = [], []
    for (model, eps, seed), path in sorted(found.items()):
        nodp_path = found.get((model, 'nodp', seed))
        nodp = load(nodp_path) if (nodp_path and eps != 'nodp') else None

        df = per_user(load(path), groundtruth, item_pop, user_pop, nodp)
        if df.empty:
            print('  no scorable users in ' + path)
            continue

        row = {
            'model': model, 'eps': eps, 'seed': seed, 'users': len(df),
            'recall': df['recall'].mean(),
            'arp': df['arp'].mean(),
            'upp': df['upp'].mean(),
            'poplift': (df['arp'].mean() - df['upp'].mean()) / df['upp'].mean(),
            'jaccard': df['jaccard'].mean() if 'jaccard' in df else np.nan,
            'impacted': df['impacted'].mean() if 'impacted' in df else np.nan,
        }
        summary.append(row)

        labels = ['low', 'mid', 'high'][:args.groups]
        df['group'] = pd.qcut(df['upp'], args.groups, labels=labels)
        for label, sub in df.groupby('group', observed=True):
            group_rows.append({'model': model, 'eps': eps, 'seed': seed,
                               'group': label, 'users': len(sub),
                               'recall': sub['recall'].mean(),
                               'arp': sub['arp'].mean()})

    out = pd.DataFrame(summary)
    os.makedirs(os.path.dirname(args.csv), exist_ok=True)
    out.to_csv(args.csv, index=False, float_format='%.4f')
    pd.DataFrame(group_rows).to_csv(
        args.csv.replace('.csv', '_by_group.csv'), index=False, float_format='%.4f')

    pd.set_option('display.width', 200)
    print('\n=== overall ===')
    print(out.to_string(index=False, float_format=lambda v: '{:.4f}'.format(v)))
    print('\n=== by user profile popularity ===')
    print(pd.DataFrame(group_rows).to_string(
        index=False, float_format=lambda v: '{:.4f}'.format(v)))
    print('\n-> {} and {}'.format(args.csv, args.csv.replace('.csv', '_by_group.csv')))