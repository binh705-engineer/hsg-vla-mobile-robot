#!/bin/bash
# duty.sh <run_s> <rest_s> <cmd...>: run cmd in its own process group; after every run_s seconds of work,
# pause the whole group (SIGSTOP) for rest_s seconds so the laptop cools down, then resume (SIGCONT).
RUN=$1; REST=$2; shift 2
setsid "$@" &
PID=$!
while kill -0 $PID 2>/dev/null; do
  for ((t=0; t<RUN; t+=10)); do sleep 10; kill -0 $PID 2>/dev/null || exit 0; done
  echo "[$(date +%H:%M)] duty: rest ${REST}s" >&2
  kill -STOP -$PID; sleep $REST; kill -CONT -$PID
  echo "[$(date +%H:%M)] duty: resume" >&2
done
wait $PID
