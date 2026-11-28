"""Random and popularity baselines on the Paper 2 split.

Metric definitions are copied from FedRAPEngine.federatedEvaluateFull so the
rows are directly comparable to FedRAP.
"""
import argparse
import collections
import math
import os
import pickle
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.paper2_data import Paper2Data


def metrics(recs, targets, top_k):
    """HR@k, NDCG@k, Recall@k averaged over users with a non-empty target."""
    discounts = [1.0 / math.log2(rank + 2) for rank in range(top_k)]
    hr_sum = ndcg_sum = recall_sum = 0.0
    n_users = 0
    for user, target in targets.items():
        if not target:
            continue
        hits = [1.0 if item in target else 0.0 for item in recs[user]]
        n_hits = sum(hits)
        hr_sum += 1.0 if n_hits > 0 else 0.0
        recall_sum += n_hits / len(target)
        dcg = sum(h * d for h, d in zip(hits, discounts))
        idcg = sum(discounts[:min(len(target), top_k)])
        ndcg_sum += dcg / idcg
        n_users += 1
    return hr_sum / n_users, ndcg_sum / n_users, recall_sum / n_users, n_users


def popularity_recs(data, exclude, top_k):
    """Rank by train-set interaction count. Ties broken by item index."""
    counts = collections.Counter()
    for user in range(data.num_users):
        counts.update(data.train_items[user])
    ranked = [i for i, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    ranked += [i for i in range(data.num_items) if i not in counts]

    recs = {}
    for user in range(data.num_users):
        seen = exclude[user]
        out = []
        for item in ranked:
            if item not in seen:
                out.append(item)
                if len(out) == top_k:
                    break
        recs[user] = out
    return recs


def random_recs(data, exclude, top_k, seed):
    rng = random.Random(seed)
    recs = {}
    for user in range(data.num_users):
        seen = exclude[user]
        pool = [i for i in range(data.num_items) if i not in seen]
        recs[user] = rng.sample(pool, min(top_k, len(pool)))
    return recs


def export(recs, data, model, eps, seed, top_k):
    tag = 'nodp' if eps == 'nodp' else 'e' + eps
    out_dir = os.path.join('saved', 'ml1m', model, tag)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, '{}-seed{}.pkl'.format(model, seed))

    payload = {data.user_ids[u]: [data.item_ids[i] for i in items]
               for u, items in recs.items()}
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(payload, f)
    os.replace(tmp, path)
    print('  exported {} users, top-{} -> {}'.format(len(payload), top_k, path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--paper2_dir', type=str, required=True)
    parser.add_argument('--eps', type=str, default='nodp')
    parser.add_argument('--split', type=str, default='test', choices=['val', 'test'])
    parser.add_argument('--top_k', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()

    data = Paper2Data(args.paper2_dir, args.eps)
    exclude = data.excludeFor(args.split)
    targets = data.val_items if args.split == 'val' else data.test_items

    print('split={}  eps={}  users={}  items={}  seed={}'.format(
        args.split, args.eps, data.num_users, data.num_items, args.seed))
    print('{:<12} {:>9} {:>9} {:>9} {:>7}'.format(
        'model', 'HR@' + str(args.top_k), 'NDCG@' + str(args.top_k),
        'Recall@' + str(args.top_k), 'users'))

    for name, recs in [('Random', random_recs(data, exclude, args.top_k, args.seed)),
                       ('Popularity', popularity_recs(data, exclude, args.top_k))]:
        hr, ndcg, recall, n = metrics(recs, targets, args.top_k)
        print('{:<12} {:>9.4f} {:>9.4f} {:>9.4f} {:>7d}'.format(name, hr, ndcg, recall, n))
        if args.export:
            export(recs, data, name, args.eps, args.seed, args.top_k)