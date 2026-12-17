#!/bin/bash
# On Vast: wait for the first long-command pipeline, then run round 2, then mark everything finished.
cd /root/hsg_gazebo
until grep -qE "\] done|gen failed" long_run.log 2>/dev/null; do sleep 60; done
bash scripts/run_long_round2.sh > round2.log 2>&1
until grep -q "all done" gazebo_run.log 2>/dev/null; do sleep 60; done
date > ALL_FINISHED
