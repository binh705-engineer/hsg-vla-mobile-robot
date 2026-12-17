#!/bin/bash
# batch 1: data (~1 h), rest 30 min, batch 2: train 5 seeds + evaluate, rest
set -e
cd "/media/binh/New Volume/VLA_Project/08_HSG_VLA"
PY=".venv_det/bin/python"; $PY -c "import torch" 2>/dev/null || PY="env PYTHONPATH=.venv_det/lib/python3.10/site-packages /usr/bin/python3.10"
echo "[$(date +%H:%M)] gen start"
nice -n 10 python3 scripts/gen_macro_data.py --splits train --workers 4 --stales 0,0,0,0 --dr --out results/q/macro_dr.npz > results/q/macro_dr.log 2>&1
echo "[$(date +%H:%M)] gen done, resting 15 min"; sleep    0
for s in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES= $PY scripts/train_q.py results/q/macro_dr.npz --out results/q/macro_dr_s$s.npz --hidden 64 --epochs 150 --wd 1e-3 --seed $s > results/q/macro_dr_s$s.log 2>&1; done
E="results/q/macro_dr_s0.npz+results/q/macro_dr_s1.npz+results/q/macro_dr_s2.npz+results/q/macro_dr_s3.npz+results/q/macro_dr_s4.npz"
echo "[$(date +%H:%M)] train done, eval"
nice -n 10 python3 scripts/run_active.py --splits val,test_world --map-verify --mapping-views 150 --stale 0.3 --stale-radius 4 --policies "region0.8,macro:results/q/macro_r1_net.npz@0.02,macro:$E,macro:$E@0.01,macro:$E@0.02,macro:$E@0.04" --out results/active/macro_dr_stale0.3 > results/active/macro_dr_stale0.3.log 2>&1
echo "[$(date +%H:%M)] eval done"
