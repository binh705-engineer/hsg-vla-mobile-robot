#!/bin/bash
# Main table: all splits x stale levels, rules + learned selector (v3 and ensemble-gated)
cd "/media/binh/New Volume/VLA_Project/08_HSG_VLA"
for S in 0.0 0.15 0.3 0.5; do
  nice -n 10 python3 scripts/run_active.py --splits val,test_layout,test_phrasing,test_world,test_combo --map-verify --mapping-views 150 --stale $S --stale-radius 4 --policies "no_look,always_scan,region0.8,macro:results/q/macro_r1_net.npz@0.02,gated:results/q/macro_crn_s0.npz+results/q/macro_crn_s1.npz+results/q/macro_crn_s2.npz+results/q/macro_crn_s3.npz+results/q/macro_crn_s4.npz@2" --out results/active/main_stale$S > results/active/main_stale$S.log 2>&1
  echo "[$(date +%H:%M)] stale $S done"
done
