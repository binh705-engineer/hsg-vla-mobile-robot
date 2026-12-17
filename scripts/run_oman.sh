#!/bin/bash
# New Vast box (64 threads): everything side by side, total load kept under ~58 threads.
#  A  DAgger, 3 chains x 12 workers (36)
#  B  re-approach fix, 15% and 50% moved (2)
#  C  Gazebo with resized furniture, 2 worlds x 10 commands (~10)
#  then: eval of the DAgger nets (8 processes)
cd /root/hsg_gazebo; source venv/bin/activate
export HSG_ROBOT_PKG=/root/Downloads/skid_robot_v2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
L=results/q
for s in 0 1 2; do bash scripts/run_dagger_vast.sh $s 12 2 > dagger_s$s.log 2>&1 & done
P="region0.8,macro:$L/macro_r1_net.npz@0.02,macro:$L/macro_longadv_s0.npz+$L/macro_longadv_s1.npz+$L/macro_longadv_s2.npz+$L/macro_longadv_s3.npz+$L/macro_longadv_s4.npz@0.02"
for S in 0.15 0.5; do HSG_MAP=real python scripts/run_active.py --bench data/bench_real --splits real_test,real_test_ms --map-verify --mapping-views 150 --stale $S --stale-radius 4 --policies "$P" --out results/active/reapp_stale$S > results/active/reapp_stale$S.log 2>&1 & done
TAG=fit bash scripts/run_vast_gazebo.sh 10 real_test_000 real_test_001 > gazebo_fit.log 2>&1 &
wait
echo "[$(date +%H:%M)] eval dagger"
for i in 1 2; do
  E=$L/dagger_s0_i${i}_net.npz+$L/dagger_s1_i${i}_net.npz+$L/dagger_s2_i${i}_net.npz
  for S in 0.3 0.15 0.5; do HSG_MAP=real python scripts/run_active.py --bench data/bench_real --splits real_test,real_test_ms --map-verify --mapping-views 150 --stale $S --stale-radius 4 --policies "macro:$E@0.02,macro:$L/dagger_s0_i${i}_net.npz@0.02" --out results/active/dagger_i${i}_real_stale$S > results/active/dagger_i${i}_real_stale$S.log 2>&1 & done
  python scripts/run_active.py --splits val,test_world --map-verify --mapping-views 150 --stale 0.3 --stale-radius 4 --policies "macro:$E@0.02" --out results/active/dagger_i${i}_sim_stale0.3 > results/active/dagger_i${i}_sim_stale0.3.log 2>&1 &
done
wait
echo "[$(date +%H:%M)] all done"; touch OMAN_DONE
