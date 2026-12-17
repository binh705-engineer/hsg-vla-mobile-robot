#!/bin/bash
# Laptop side: wait until both Vast jobs end (or the deadline), copy results back, then stop the instance.
# Survives network drops (retries). Deadline 22:30 UTC = 05:30 VN, before the Dec 14 maintenance.
cd "/media/binh/New Volume/VLA_Project/08_HSG_VLA"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=30 -p 28713 root@113.175.167.235"
DEADLINE=$(date -u -d "2026-12-13 23:30" +%s)
while [ $(date -u +%s) -lt $DEADLINE ]; do
  st=$($SSH 'cd /root/hsg_gazebo; [ -f r2bx.done ] && ls results/active/r2a_sim_stale0.3/results.json results/active/r2a_real_stale0.3/results.json results/active/r2a_real_stale0.15/results.json results/active/r2a_real_stale0.5/results.json >/dev/null 2>&1 && echo GL' 2>/dev/null | tr -d '\n')
  echo "[$(date -u +%H:%M)] status '$st'"
  [ "$st" = "GL" ] && break
  sleep 300
done
mkdir -p vast_results
for i in 1 2 3 4 5 6; do
  rsync -az --timeout=120 -e "ssh -o BatchMode=yes -p 28713" --exclude "*_parts" --exclude "*.world" --exclude "sim_try*.log" \
    root@113.175.167.235:/root/hsg_gazebo/results root@113.175.167.235:/root/hsg_gazebo/gazebo_run.log \
    root@113.175.167.235:/root/hsg_gazebo/long_run.log root@113.175.167.235:/root/hsg_gazebo/round2.log vast_results/ && { echo "[$(date -u +%H:%M)] pulled"; break; }
  sleep 60
done
[ -f vast_results/long_run.log ] || { echo "pull failed, NOT stopping"; exit 1; }
$SSH 'vastai stop instance $CONTAINER_ID --api-key $(cat /root/.vast_api_key)' 2>&1 | tail -2
echo "[$(date -u +%H:%M)] stop requested"
