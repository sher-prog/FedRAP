#!/usr/bin/env python3
"""
Size and build nested user subsets of the Anime dataset for Experiment 2.

"""

import argparse
import os
import sys

import pandas as pd

# --- memory model, calibrated on the ML-1M run of 2026-11-28 -----------------
# Per client FedRAP stores item_personality + item_commonality, both
# (num_items x latent_dim) float32, and keeps them for every client at once.
#   floor = 2 * n_items * latent_dim * 4 bytes * n_users
# For ML-1M that floor is 4.94 GiB; /usr/bin/time -l measured a peak memory
# footprint of 8.17 GiB. The surplus is the materialised negative samples plus
# allocator churn from five copy.deepcopy calls per client per round.
#
# Note that this factor is calibrated on a SINGLE run. Re-measure after tier 1
# and update it before trusting the tier 3 prediction.
ML1M_FLOOR_BYTES = 2 * 3430 * 32 * 4 * 6035      # 5,299,212,800
ML1M_PEAK_BYTES = 8770456192                      # measured
OVERHEAD_FACTOR = ML1M_PEAK_BYTES / ML1M_FLOOR_BYTES   # 1.655

GIB = 1024 ** 3


def gib(n_bytes):
    return n_bytes / GIB


def predict(n_users, n_items, latent_dim):
    floor = 2 * n_items * latent_dim * 4 * n_users
    return floor, floor * OVERHEAD_FACTOR


def kcore(df, user_core, item_core):
    """Iterate until both cores hold simultaneously."""
    it = 0
    while True:
        before = len(df)
        counts = df.groupby("user").size()
        df = df[df["user"].isin(counts[counts >= user_core].index)]
        counts = df.groupby("item").size()
        df = df[df["item"].isin(counts[counts >= item_core].index)]
        it += 1
        print("    pass {}: {:>9,} interactions, {:>7,} users, {:>6,} items".format(
            it, len(df), df["user"].nunique(), df["item"].nunique()))
        if len(df) == before:
            return df
        if it > 50:
            sys.exit("k-core did not converge in 50 passes")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ratings", required=True,
                   help="Anime rating.csv (user_id, anime_id, rating)")
    p.add_argument("--user_col", default="user_id")
    p.add_argument("--item_col", default="anime_id")
    p.add_argument("--rating_col", default="rating")
    p.add_argument("--min_rating", type=float, default=7.0,
                   help="positive if rating >= this. ML-1M used >=4 on a 1-5 "
                        "scale; 7 is the analogue on Anime's 1-10 scale. "
                        "Anime's -1 ('watched, unrated') is excluded by any "
                        "positive threshold.")
    p.add_argument("--user_core", type=int, default=20,
                   help="20 matches ML-1M's own native minimum profile size")
    p.add_argument("--item_core", type=int, default=5)
    p.add_argument("--tiers", default="2000,6000,18000",
                   help="comma-separated user counts, ascending")
    p.add_argument("--latent_dim", type=int, default=32)
    p.add_argument("--budget_gib", type=float, default=12.7,
                   help="flag tiers above this. 12.7 = Colab free, "
                        "51 = Colab Pro high-RAM, 8 = this Mac")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prefix", default="anime")
    p.add_argument("--out_dir",
                   default="/Users/shernicechetty/paper2-data/dataset")
    p.add_argument("--write", action="store_true",
                   help="actually write the CSVs (default is a dry run)")
    args = p.parse_args()

    tiers = [int(t) for t in args.tiers.split(",")]
    if tiers != sorted(tiers):
        sys.exit("--tiers must be ascending, so the subsets nest")

    print("\n=== load ===")
    df = pd.read_csv(args.ratings,
                     usecols=[args.user_col, args.item_col, args.rating_col])
    df = df.rename(columns={args.user_col: "user",
                            args.item_col: "item",
                            args.rating_col: "rating"})
    print("    raw: {:,} rows, {:,} users, {:,} items".format(
        len(df), df["user"].nunique(), df["item"].nunique()))

    print("\n=== binarize (rating >= {}) ===".format(args.min_rating))
    df = df[df["rating"] >= args.min_rating][["user", "item"]]
    df = df.drop_duplicates()
    print("    kept: {:,} interactions, {:,} users, {:,} items".format(
        len(df), df["user"].nunique(), df["item"].nunique()))

    print("\n=== k-core (user>={}, item>={}) ===".format(
        args.user_core, args.item_core))
    df = kcore(df, args.user_core, args.item_core)
    if df.empty:
        sys.exit("k-core removed everything; lower the thresholds")

    all_users = pd.Index(sorted(df["user"].unique()))
    print("\n    filtered pool: {:,} users, {:,} items, {:,} interactions".format(
        len(all_users), df["item"].nunique(), len(df)))

    if tiers[-1] > len(all_users):
        print("\n    NOTE: largest tier ({:,}) exceeds the pool ({:,}); "
              "it will be clipped".format(tiers[-1], len(all_users)))

    # One shuffle, then prefixes of it -> tier1 subset of tier2 subset of tier3.
    shuffled = all_users.to_series().sample(frac=1.0, random_state=args.seed)

    print("\n=== tiers ===")
    print("    {:<6} {:>8} {:>8} {:>12} {:>11} {:>11}  {}".format(
        "tier", "users", "items", "interactions", "floor GiB", "pred GiB", "fits?"))

    rows = []
    for i, n in enumerate(tiers, start=1):
        users = pd.Index(shuffled.iloc[:min(n, len(all_users))])
        sub = df[df["user"].isin(users)]
        n_users = sub["user"].nunique()
        n_items = sub["item"].nunique()
        floor, peak = predict(n_users, n_items, args.latent_dim)
        ok = "yes" if gib(peak) <= args.budget_gib else "NO"
        print("    t{:<5} {:>8,} {:>8,} {:>12,} {:>11.2f} {:>11.2f}  {}".format(
            i, n_users, n_items, len(sub), gib(floor), gib(peak), ok))
        rows.append((i, users, sub))

    # nesting check
    for a, b in zip(rows, rows[1:]):
        assert set(a[1]).issubset(set(b[1])), "tiers are not nested"
    print("\n    nesting verified: t1 subset of t2 subset of t3")

    print("\n    budget {:.1f} GiB. Prediction = floor x {:.3f}, calibrated on "
          "one ML-1M run.\n    Re-measure after tier 1 and update "
          "OVERHEAD_FACTOR before trusting t3.".format(
              args.budget_gib, OVERHEAD_FACTOR))

    if not args.write:
        print("\n=== quick run, nothing written, re-run with --write ===\n")
        return

    print("\n=== write ===")
    os.makedirs(args.out_dir, exist_ok=True)
    for i, _, sub in rows:
        name = "{}_t{}".format(args.prefix, i)
        path = os.path.join(args.out_dir, name + "_preprocessed.csv")
        # headerless, user_id,item_id -- what data_splits_and_dp.py reads
        sub[["user", "item"]].to_csv(path, header=False, index=False)
        os.makedirs(os.path.join(args.out_dir, name), exist_ok=True)
        print("    {:>12,} rows -> {}".format(len(sub), path))

    print("\n    next, for each tier, in data_splits_and_dp.py:")
    print('      set DATASET = "{}_t1"  (then _t2, _t3)'.format(args.prefix))
    print("      set epsilons = []   <- Experiment 2 is no-DP; the full")
    print("                             sweep would write 36 unused files")
    print()


if __name__ == "__main__":
    main()