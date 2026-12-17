#!/bin/bash
# DAgger for long commands, one chain per seed (run several chains side by side):
#   iter i: the robot FOLLOWS the current learned selector on real_train + real_train_ms (to-end option values as
#   labels, from rollouts), the data is added to everything so far, the selector is retrained (advantage targets).
# usage: run_dagger_vast.sh <seed> <workers> <iters>
cd /root/hsg_gazebo; source venv/bin/activate
export HSG_ROBOT_PKG=/root/Downloads/skid_robot_v2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
TORCHPY=/root/hsg_vlm_env/bin/python
S=$1; W=$2; N=$3; L=results/q
POL=$L/macro_longadv_s0.npz+$L/macro_longadv_s1.npz+$L/macro_longadv_s2.npz+$L/macro_longadv_s3.npz+$L/macro_longadv_s4.npz
DATA="$L/macro_long_v1.npz $L/macro_long_real.npz $L/macro_long_real2.npz"
for i in $(seq 1 $N); do
  D=$L/dagger_s${S}_i$i.npz
  echo "[$(date +%H:%M)] s$S iter $i gen (follow $POL)"
  ARGS="--bench data/bench_real --splits real_train,real_train_ms --to-end --stales 0.15,0.3,0.5 --k 4 --seed $((100*S+i)) --follow $POL --follow-delta 0.02 --beta 0.2 --out $D"
  echo "$ARGS" > dagger_s$S.cmd          # dagger_boost.sh adds helper workers on the same output when CPUs free up
  [ -f $D ] || HSG_MAP=real python scripts/gen_macro_data.py --workers $W $ARGS > $L/dagger_s${S}_i$i.log 2>&1
  DATA="$DATA $D"
  echo "[$(date +%H:%M)] s$S iter $i train"
  OUT=$L/dagger_s${S}_i${i}_net.npz
  $TORCHPY scripts/train_q.py $DATA --advantage --seed $S --out $OUT > $L/dagger_s${S}_i${i}_net.log 2>&1
  POL=$OUT
done
rm -f dagger_s$S.cmd; echo "[$(date +%H:%M)] s$S done"
