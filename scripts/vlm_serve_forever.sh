#!/bin/bash
# Keeps the VLM server up on the Vast box (restarts it if it dies), pinned to its own CPU cores (0-5 and their SMT
# siblings 32-37 on the 64-thread EPYC) so DAgger / Gazebo on the other cores do not slow its token loop.
#   nohup setsid bash scripts/vlm_serve_forever.sh > vlm_server.log 2>&1 < /dev/null &
cd /root/hsg_gazebo
export HF_HOME=/workspace/.hf_home OMP_NUM_THREADS=4
while true; do
  echo "[$(date +%H:%M:%S)] start"
  taskset -c 0-5,32-37 /root/hsg_vlm_env/bin/python scripts/vlm_server.py --port 8080
  echo "[$(date +%H:%M:%S)] server exited ($?), restarting in 5 s"
  sleep 5
done
