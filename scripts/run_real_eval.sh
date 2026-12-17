#!/bin/bash
# Real-building benchmark: current policies vs baselines on the scanned scene + held-out variants
cd "/media/binh/New Volume/VLA_Project/08_HSG_VLA"
export HSG_MAP=real
for S in ${LEVELS:-0.3 0.0 0.15 0.5}; do
  [ -f results/active/real_stale$S/results.json ] && continue
  nice -n 10 python3 scripts/run_active.py --bench data/bench_real --splits real_orig,real_test --map-verify --mapping-views 150 --stale $S --stale-radius 4 --policies "no_look,always_scan,region0.8,macro:results/q/macro_r1_net.npz@0.02" --out results/active/real_stale$S > results/active/real_stale$S.log 2>&1
  echo "[$(date +%H:%M)] stale $S done"
done
