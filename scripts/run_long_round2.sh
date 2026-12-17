#!/bin/bash
# On Vast, after run_long_vast.sh: more attempts at long commands, each saved separately.
#  r2a: same to-end data, advantage targets, 5-seed ensemble
#  r2b: + a second, independent to-end data pass on the real train variants (seed 1, k 6) -> more data
# Evals: real_test + real_test_ms (30% / 15% / 50% moved) and sim val+test_world (30%).
cd /root/hsg_gazebo
source venv/bin/activate
export HSG_ROBOT_PKG=/root/Downloads/skid_robot_v2
TORCHPY=/root/VLA_Cloud/ml_env/bin/python
L=results/q
ev() {  # name policies
  for S in 0.3 0.15 0.5; do
    HSG_MAP=real python scripts/run_active.py --bench data/bench_real --splits real_test,real_test_ms --map-verify --mapping-views 150 --stale $S --stale-radius 4 --policies "$2" --out results/active/$1_real_stale$S > results/active/$1_real_stale$S.log 2>&1 &
  done
  python scripts/run_active.py --splits val,test_world --map-verify --mapping-views 150 --stale 0.3 --stale-radius 4 --policies "$2" --out results/active/$1_sim_stale0.3 > results/active/$1_sim_stale0.3.log 2>&1 &
  wait
}
echo "[$(date +%H:%M)] r2a train"
E=""; for s in 0 1 2 3 4; do $TORCHPY scripts/train_q.py $L/macro_long_v1.npz $L/macro_long_real.npz --advantage --out $L/macro_longadv_s$s.npz --seed $s > $L/macro_longadv_s$s.log 2>&1; E="$E+$L/macro_longadv_s$s.npz"; done; E=${E#+}
while pgrep -f "[m]acro_long_real2.npz" > /dev/null; do sleep 30; done; HSG_MAP=real python scripts/gen_macro_data.py --bench data/bench_real --splits real_train,real_train_ms --workers 16 --to-end --k 6 --seed 1 --out $L/macro_long_real2.npz > $L/macro_long_real2.log 2>&1 &
GEN=$!
echo "[$(date +%H:%M)] r2a eval"
ev r2a "region0.8,macro:$L/macro_r1_net.npz@0.02,macro:$E@0,macro:$E@0.02"
wait $GEN
echo "[$(date +%H:%M)] r2b train"
E2=""; for s in 0 1 2 3 4; do $TORCHPY scripts/train_q.py $L/macro_long_v1.npz $L/macro_long_real.npz $L/macro_long_real2.npz --out $L/macro_long2_s$s.npz --seed $s > $L/macro_long2_s$s.log 2>&1; E2="$E2+$L/macro_long2_s$s.npz"; done; E2=${E2#+}
echo "[$(date +%H:%M)] r2b eval"
ev r2b "region0.8,macro:$L/macro_r1_net.npz@0.02,macro:$E2@0,macro:$E2@0.02"
echo "[$(date +%H:%M)] round2 done"
