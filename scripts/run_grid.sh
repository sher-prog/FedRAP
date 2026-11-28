# DP grid for Experiment 1.

set -u
cd "$(dirname "$0")/.."

DATA=/Users/shernicechetty/paper2-data/dataset/ml1m
LAMBDA=0.0
ROUNDS=100                  
EPS_LIST="nodp 0.01 0.1 1"
SEEDS="0 1"
PARALLEL=2

mkdir -p logs

JOBS=0
for EPS in $EPS_LIST; do
  for SEED in $SEEDS; do
    TAG="grid_e${EPS}_s${SEED}"
    LOG="logs/${TAG}.txt"

    if [ -f "$LOG" ] && grep -q "\[Export\]" "$LOG"; then
      echo "skip   $TAG  (already complete)"
      continue
    fi

    echo "launch $TAG  $(date '+%H:%M:%S')"
    OMP_NUM_THREADS=1 caffeinate -i /usr/bin/time -l .venv/bin/python train.py \
      --dataset paper2 --data_file ml1m.dat \
      --paper2_eps "$EPS" --paper2_dir "$DATA" \
      --num_round $ROUNDS --seed "$SEED" \
      --lambda $LAMBDA --vary_param fixed \
      --type grid --comment "$TAG" \
      > "$LOG" 2>&1 &

    JOBS=$((JOBS + 1))
    if [ $((JOBS % PARALLEL)) -eq 0 ]; then wait; fi
  done
done
wait

echo
echo "=== baselines per epsilon ==="
for EPS in $EPS_LIST; do
  .venv/bin/python scripts/baseline.py --paper2_dir "$DATA" \
    --split test --eps "$EPS" --seed 0 --export
done

echo
echo "=== summary ==="
.venv/bin/python scripts/collect_results.py
echo "grid finished $(date '+%H:%M:%S')"