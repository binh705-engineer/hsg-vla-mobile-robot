#!/bin/bash
# Gazebo + Nav2 closed loop on the real-building worlds, after the real benchmark eval has finished.
# One world (~1 h) then 20 min rest. Resumable: a world with a done.txt is skipped.
cd "/media/binh/New Volume/VLA_Project/08_HSG_VLA"
while [ ! -f results/active/real_stale0.5/results.json ]; do sleep 60; done
source scripts/sim_env.sh > /dev/null 2>&1
export HSG_MAP=real
for L in real_orig_000 real_test_000 real_test_001 real_test_002; do
  O=results/closed_loop_active/real_$L
  [ -f $O/done.txt ] && continue
  rm -f $O/episodes.jsonl
  echo "[$(date +%H:%M)] $L start"
  timeout 7200 python3 scripts/run_closed_loop_active.py --bench data/bench_real --layout $L --max-inst 60 --max-run 10 \
    --stale 0.3 --stale-radius 4 --policies "region0.8,macro:results/q/macro_r1_net.npz@0.02" --out $O > $O.log 2>&1 && date > $O/done.txt
  echo "[$(date +%H:%M)] $L end, rest 20 min"
  sleep 1200
done
echo "[$(date +%H:%M)] all done"
