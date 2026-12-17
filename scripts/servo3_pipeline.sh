#!/bin/bash
# Overnight on Vast (bunh 2026-12-14): retrain the option selector for the 3-angle servo (HSG_SERVO3=1: pans
# -45/0/+45 only; 'scan' = look around where the robot stands, also on arrival at an object it did not see, then go
# to where it was seen). Warm start from DAgger round 1, two DAgger rounds, evaluation against the frozen backup
# (DAgger round 1 under the same 3-angle rules), then stop the instance. Laptop not needed.
#   nohup setsid bash scripts/servo3_pipeline.sh > servo3_pipeline.log 2>&1 < /dev/null &
cd /root/hsg_gazebo; source venv/bin/activate
export HSG_ROBOT_PKG=/root/Downloads/skid_robot_v2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HSG_SERVO3=1
L=results/q; A=results/active; TORCHPY=/root/hsg_vlm_env/bin/python; CPUS=6-31,38-63
OLD=$L/dagger_s0_i1_net.npz+$L/dagger_s1_i1_net.npz+$L/dagger_s2_i1_net.npz
log(){ echo "[$(date +%H:%M)] $*"; }
gen(){ # <out> <follow> <seed> <workers> <bench args...>
  local out=$1 fol=$2 seed=$3 w=$4; shift 4
  [ -f $out ] || HSG_MAP=${MAP:-real} taskset -c $CPUS python scripts/gen_macro_data.py --workers $w "$@" --to-end --stales 0.15,0.3,0.5 \
    --k 4 --seed $seed --follow $fol --follow-delta 0.02 --beta 0.2 --out $out > ${out%.npz}.log 2>&1
}
evals(){ # <tag> <ensemble>
  for S in 0.3 0.15 0.5; do HSG_MAP=real taskset -c $CPUS python scripts/run_active.py --bench data/bench_real --splits real_test,real_test_ms \
    --map-verify --mapping-views 150 --stale $S --stale-radius 4 --policies "region0.8,macro:$OLD@0.02,macro:$2@0.02" \
    --out $A/servo3_$1_real_stale$S > $A/servo3_$1_real_stale$S.log 2>&1 & done
  taskset -c $CPUS python scripts/run_active.py --splits val,test_world --map-verify --mapping-views 150 --stale 0.3 --stale-radius 4 \
    --policies "region0.8,macro:$OLD@0.02,macro:$2@0.02" --out $A/servo3_$1_sim_stale0.3 > $A/servo3_$1_sim_stale0.3.log 2>&1 &
}
for it in 1 2; do
  log "round $it: data"
  for s in 0 1 2; do
    F=$([ $it = 1 ] && echo $L/dagger_s${s}_i1_net.npz || echo $L/servo3_s${s}_i1_net.npz)
    gen $L/servo3_s${s}_d$it.npz $F $((300 + 10 * it + s)) 12 --bench data/bench_real --splits real_train,real_train_ms &
  done
  FE=$([ $it = 1 ] && echo $OLD || echo $L/servo3_s0_i1_net.npz+$L/servo3_s1_i1_net.npz+$L/servo3_s2_i1_net.npz)
  MAP=sim gen $L/servo3_sim_d$it.npz $FE $((350 + it)) 12 --splits train &
  wait
  log "round $it: data done ($(ls $L/servo3_*_d$it.npz | wc -l) files)"
  for s in 0 1 2; do
    D="$L/servo3_sim_d1.npz $L/servo3_s${s}_d1.npz"; [ $it = 2 ] && D="$D $L/servo3_sim_d2.npz $L/servo3_s${s}_d2.npz"
    taskset -c $CPUS $TORCHPY scripts/train_q.py $D --advantage --seed $s --init $L/dagger_s${s}_i1_net.npz --lr 1e-3 --epochs 60 \
      --out $L/servo3_s${s}_i${it}_net.npz > $L/servo3_s${s}_i${it}_net.log 2>&1 &
  done
  wait
  log "round $it: trained"
  evals i$it $L/servo3_s0_i${it}_net.npz+$L/servo3_s1_i${it}_net.npz+$L/servo3_s2_i${it}_net.npz
  [ $it = 2 ] && wait
done
log "all done"; touch SERVO3_DONE
# stop the instance (bunh approved): results stay on the disk, the VLM server comes back via supervisor on Start
sleep 60; vastai stop instance $CONTAINER_ID --api-key $CONTAINER_API_KEY
