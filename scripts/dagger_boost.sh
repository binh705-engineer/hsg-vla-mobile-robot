#!/bin/bash
# When the re-approach eval and the Gazebo run are over, give their CPUs to DAgger: a helper process with
# EXTRA workers on each chain's current data generation (same arguments, layouts from the other end, lock files
# keep them from doing a layout twice). Re-launched for each new DAgger iteration.
cd /root/hsg_gazebo; source venv/bin/activate
export HSG_ROBOT_PKG=/root/Downloads/skid_robot_v2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HSG_MAP=real
EXTRA=${1:-7}
until [ -f results/active/reapp_stale0.15/results.json ] && [ -f results/active/reapp_stale0.5/results.json ] && \
      ! pgrep -f "scripts/run_vast_gazebo.sh 10" > /dev/null; do sleep 60; done
echo "[$(date +%H:%M)] other jobs done, boosting DAgger by $EXTRA workers per chain"
declare -A HP
while ls dagger_s*.cmd > /dev/null 2>&1 || pgrep -f "[r]un_dagger_vast.sh" > /dev/null; do
  for c in dagger_s*.cmd; do
    [ -f "$c" ] || continue
    ARGS=$(cat $c); OUT=${ARGS##*--out }
    [ -f "$OUT" ] && continue
    if [ -z "${HP[$OUT]}" ] || ! kill -0 ${HP[$OUT]} 2> /dev/null; then
      [ -n "${HP[$OUT]}" ] && continue          # this iteration already had its helper (finished its share)
      python scripts/gen_macro_data.py --workers $EXTRA --helper --reverse $ARGS > ${OUT%.npz}_helper.log 2>&1 &
      HP[$OUT]=$!
      echo "[$(date +%H:%M)] helper $! on $OUT"
    fi
  done
  sleep 60
done
echo "[$(date +%H:%M)] boost done"
