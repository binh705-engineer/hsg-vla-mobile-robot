#!/bin/bash
# Laptop (no Gazebo): effect of re-approaching an object seen at a new place (HSG_REAPPROACH=1, now default)
cd "/media/binh/New Volume/VLA_Project/08_HSG_VLA"
export HSG_MAP=real
P="region0.8,macro:vast_results/results/q/macro_r1_net.npz@0.02,macro:vast_results/results/q/macro_longadv_s0.npz+vast_results/results/q/macro_longadv_s1.npz+vast_results/results/q/macro_longadv_s2.npz+vast_results/results/q/macro_longadv_s3.npz+vast_results/results/q/macro_longadv_s4.npz@0.02"
for S in 0.3 0.15 0.5; do
  [ -f results/active/reapp_stale$S/results.json ] || nice -n 10 python3 scripts/run_active.py --bench data/bench_real --splits real_test,real_test_ms --map-verify --mapping-views 150 --stale $S --stale-radius 4 --policies "$P" --out results/active/reapp_stale$S > results/active/reapp_stale$S.log 2>&1
  echo "[$(date +%H:%M)] $S done"
done
