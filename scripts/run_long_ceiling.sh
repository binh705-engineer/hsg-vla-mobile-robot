#!/bin/bash
# Laptop (no Gazebo): how much room is left for the option selector on multi-step commands?
# oracle selector (sees rollout outcomes) vs v3 vs region, real_test + real_test_ms, 30% moved.
cd "/media/binh/New Volume/VLA_Project/08_HSG_VLA"
export HSG_MAP=real
[ -f results/active/long_ceiling_stale0.3/results.json ] || nice -n 10 python3 scripts/run_active.py --bench data/bench_real --splits real_test,real_test_ms --map-verify --mapping-views 150 --stale 0.3 --stale-radius 4 --policies "region0.8,macro:vast_results/results/q/macro_r1_net.npz@0.02,oraclemacro" --out results/active/long_ceiling_stale0.3 > results/active/long_ceiling_stale0.3.log 2>&1
echo "[$(date +%H:%M)] done"
