#!/bin/bash
# Use the CPUs freed when Gazebo ends: start round 2b's extra data right away (resumable parts; round 2 waits for it).
cd /root/hsg_gazebo
source venv/bin/activate
export HSG_ROBOT_PKG=/root/Downloads/skid_robot_v2
until grep -q "all done" gazebo_run.log 2>/dev/null; do sleep 60; done
HSG_MAP=real python scripts/gen_macro_data.py --bench data/bench_real --splits real_train,real_train_ms --workers 14 --to-end --k 6 --seed 1 --out results/q/macro_long_real2.npz > results/q/macro_long_real2.log 2>&1
