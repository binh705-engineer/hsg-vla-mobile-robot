#!/bin/bash
# Seed 1, iteration 2: the main generator died on one layout (IndexError in the completion rule, now skipped per
# rollout). Finish the missing layouts (taking over the dead lock), merge, train, then the iteration-2 evals.
cd /root/hsg_gazebo; source venv/bin/activate
export HSG_ROBOT_PKG=/root/Downloads/skid_robot_v2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
L=results/q; TORCHPY=/root/hsg_vlm_env/bin/python
while ps -eo args | grep -q "[g]en_macro_data.py.*dagger_s1_i2"; do sleep 30; done
echo "[$(date +%H:%M)] helpers done: $(ls $L/dagger_s1_i2_parts/*.npz | wc -l) parts"
taskset -c 6-31,38-63 python scripts/gen_macro_data.py --workers 20 --bench data/bench_real --splits real_train,real_train_ms --to-end --stales 0.15,0.3,0.5 --k 4 --seed 102 --follow $L/dagger_s1_i1_net.npz --follow-delta 0.02 --beta 0.2 --out $L/dagger_s1_i2.npz > $L/dagger_s1_i2_fix.log 2>&1
echo "[$(date +%H:%M)] merged: $(tail -1 $L/dagger_s1_i2_fix.log)"
taskset -c 6-31,38-63 $TORCHPY scripts/train_q.py $L/macro_long_v1.npz $L/macro_long_real.npz $L/macro_long_real2.npz $L/dagger_s1_i1.npz $L/dagger_s1_i2.npz --advantage --seed 1 --out $L/dagger_s1_i2_net.npz > $L/dagger_s1_i2_net.log 2>&1
echo "[$(date +%H:%M)] trained"
while ps -eo args | grep -q "[r]un_active.py.*dagger_s0_i1"; do sleep 30; done   # let the iteration-1 evals finish
E=$L/dagger_s0_i2_net.npz+$L/dagger_s1_i2_net.npz+$L/dagger_s2_i2_net.npz
for S in 0.3 0.15 0.5; do HSG_MAP=real taskset -c 6-31,38-63 python scripts/run_active.py --bench data/bench_real --splits real_test,real_test_ms --map-verify --mapping-views 150 --stale $S --stale-radius 4 --policies "macro:$E@0.02,macro:$L/dagger_s0_i2_net.npz@0.02" --out results/active/dagger_i2_real_stale$S > results/active/dagger_i2_real_stale$S.log 2>&1 & done
taskset -c 6-31,38-63 python scripts/run_active.py --splits val,test_world --map-verify --mapping-views 150 --stale 0.3 --stale-radius 4 --policies "macro:$E@0.02" --out results/active/dagger_i2_sim_stale0.3 > results/active/dagger_i2_sim_stale0.3.log 2>&1 &
wait
echo "[$(date +%H:%M)] i2 evals done"; touch DAGGER_I2_DONE
