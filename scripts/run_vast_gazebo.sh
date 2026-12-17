#!/bin/bash
# On a Vast box: Gazebo + Nav2 closed loop for several real-building worlds in parallel, each with its own
# ROS domain, Gazebo port and virtual display. Usage: [TAG=fit] run_vast_gazebo.sh <max_run> <layout> [<layout> ...]
# Output: results/closed_loop_active/real_<layout>${TAG:+_$TAG}
cd /root/hsg_gazebo
MAXRUN=$1; shift
i=0
for L in "$@"; do
  O=results/closed_loop_active/real_$L${TAG:+_$TAG}
  mkdir -p $O
  ( export ROS_DOMAIN_ID=$((50 + i)) GAZEBO_MASTER_URI=http://localhost:$((11400 + i)) HSG_MAP=real
    source scripts/sim_env_vast.sh > /dev/null 2>&1
    rm -f $O/episodes.jsonl
    xvfb-run -a -s "-screen 0 640x480x24" ${VGL:+vglrun -d egl} timeout 10800 python scripts/run_closed_loop_active.py --bench data/bench_real --layout $L \
      --max-inst 60 --max-run $MAXRUN --stale 0.3 --stale-radius 4 \
      --policies "region0.8,macro:results/q/macro_r1_net.npz@0.02" --out $O > $O.log 2>&1 && date > $O/done.txt ) &
  i=$((i + 1))
  sleep 30
done
wait
echo "all done $(date)"
