#!/usr/bin/env bash
# Read-only pull of /root/VLA_Research from the Vast instance into 07_Archive, resuming after dropped connections.
# Nothing is written on Vast.
cd "/media/binh/New Volume/VLA_Project/07_Archive/Vast_Final_20261211" || exit 1
for i in $(seq 1 40); do
  echo "=== attempt $i $(date -Is)"
  rsync -a --partial --info=progress2 --no-inc-recursive --timeout=120 \
    -e "ssh -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -p 28713" \
    root@113.175.167.235:/root/VLA_Research rsync_research/ && { echo "=== DONE $(date -Is)"; exit 0; }
  echo "=== rsync exit $? $(date -Is)"; sleep 60
done
exit 1
