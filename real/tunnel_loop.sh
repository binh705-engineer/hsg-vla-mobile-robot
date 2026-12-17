#!/bin/bash
# keeps the laptop -> Vast VLM tunnel (localhost:8080) up: reconnects when ssh drops
while true; do
  ssh -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -N -p 40168 root@82.178.70.112 -L 8080:localhost:8080
  echo "[$(date +%H:%M:%S)] tunnel dropped, reconnecting in 3 s"; sleep 3
done
