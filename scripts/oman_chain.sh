#!/bin/bash
# Runs on the Vast box by itself (laptop may be off): wait for setup, try GPU rendering, run everything, VLM timing.
cd /root/hsg_gazebo
log() { echo "[$(date +%H:%M)] $*" >> chain.log; }
until grep -q "setup done" /root/setup.log; do grep -q "^E: " /root/setup.log && { log "setup FAILED"; exit 1; }; sleep 30; done
log "setup done"
# GPU rendering for Gazebo: VirtualGL with the EGL back end on top of Xvfb
if ! command -v vglrun >/dev/null; then
  curl -sSL -o /tmp/vgl.deb https://github.com/VirtualGL/virtualgl/releases/download/3.1.3/virtualgl_3.1.3_amd64.deb && apt-get install -y /tmp/vgl.deb >> chain.log 2>&1
fi
VGL=""
if command -v vglrun >/dev/null && xvfb-run -a vglrun -d egl glxinfo 2>/dev/null | grep -q "OpenGL renderer string: NVIDIA"; then VGL=1; log "GPU rendering ok (VirtualGL EGL)"; else log "GPU rendering not available, CPU rendering"; fi
export VGL
bash scripts/run_oman.sh >> chain.log 2>&1 &
RUN=$!
log "vlm timing"
HF_HOME=/workspace/.hf_home /root/hsg_vlm_env/bin/python scripts/vlm_timing.py > vlm_timing.log 2>&1
log "vlm timing done"
wait $RUN
log "chain done"
