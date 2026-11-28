"""Scrape every training log into one results table."""
import argparse
import ast
import csv
import glob
import re

CONFIG = re.compile(r"INFO (\{'alias'.*\})\s*$")
VAL = re.compile(r"\[Val\] HR@\d+ = ([\d.]+), NDCG@\d+ = ([\d.]+), Recall@\d+ = ([\d.]+)")
TEST = re.compile(r"\[FINAL\]\[Test\] HR@\d+ = ([\d.]+), NDCG@\d+ = ([\d.]+), Recall@\d+ = ([\d.]+)")
STOP = re.compile(r"\[EarlyStop\].*stopping at round (\d+)")
TIME = re.compile(r"Time consuming: ([\d.]+)")
RSS = re.compile(r"(\d+)\s+maximum resident set size")
REAL = re.compile(r"([\d.]+) real\s")

FIELDS = ['run', 'lambda', 'mu', 'eps', 'seed', 'regular', 'num_round',
          'rounds_run', 'best_val_recall', 'best_val_round', 'stopped_round',
          'final_val_recall', 'test_hr', 'test_ndcg', 'test_recall',
          'train_s', 'wall_s', 'peak_rss_gb']


def parse(path):
    configs, vals, test, stopped = [], [], None, None
    train_s = wall_s = rss = None
    finished = False

    with open(path, errors='replace') as f:
        for line in f:
            m = CONFIG.search(line)
            if m:
                try:
                    configs.append(ast.literal_eval(m.group(1)))
                except (ValueError, SyntaxError):
                    pass
                continue
            m = VAL.search(line)
            if m:
                vals.append(tuple(float(x) for x in m.groups()))
                continue
            m = TEST.search(line)
            if m:
                test = tuple(float(x) for x in m.groups())
                continue
            m = STOP.search(line)
            if m:
                stopped = int(m.group(1))
                continue
            if 'is finished' in line:
                finished = True
                continue
            m = TIME.search(line)
            if m and finished:
                train_s = float(m.group(1))
                continue
            m = RSS.search(line)
            if m:
                rss = int(m.group(1)) / 1073741824
                continue
            m = REAL.search(line)
            if m:
                wall_s = float(m.group(1))

    if not configs or not vals:
        return None
    if len(configs) > 2:
        print('  skipping {} (interleaved: {} configs)'.format(path, len(configs)))
        return None

    cfg = configs[0]
    recalls = [v[2] for v in vals]
    best = max(recalls)

    return {
        'run': cfg.get('comment', ''),
        'lambda': cfg.get('lambda'),
        'mu': cfg.get('mu'),
        'eps': cfg.get('paper2_eps'),
        'seed': cfg.get('seed'),
        'regular': cfg.get('regular'),
        'num_round': cfg.get('num_round'),
        'rounds_run': len(vals),
        'best_val_recall': round(best, 4),
        'best_val_round': recalls.index(best) + 1,
        'stopped_round': stopped,
        'final_val_recall': round(recalls[-1], 4),
        'test_hr': round(test[0], 4) if test else None,
        'test_ndcg': round(test[1], 4) if test else None,
        'test_recall': round(test[2], 4) if test else None,
        'train_s': round(train_s) if train_s else None,
        'wall_s': round(wall_s) if wall_s else None,
        'peak_rss_gb': round(rss, 2) if rss else None,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pattern', default='logs/*.txt')
    parser.add_argument('--csv', default='results/summary.csv')
    args = parser.parse_args()

    rows = [r for r in (parse(p) for p in sorted(glob.glob(args.pattern))) if r]
    rows.sort(key=lambda r: (str(r['eps']), r['lambda'] or 0, r['seed'] or 0))

    if not rows:
        raise SystemExit('no parseable runs matched ' + args.pattern)

    with open(args.csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    show = ['run', 'lambda', 'eps', 'seed', 'rounds_run', 'best_val_recall',
            'best_val_round', 'test_recall', 'peak_rss_gb']
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in show}
    print('  '.join(c.ljust(widths[c]) for c in show))
    for r in rows:
        print('  '.join(str(r[c]).ljust(widths[c]) for c in show))
    print('\n{} runs -> {}'.format(len(rows), args.csv))