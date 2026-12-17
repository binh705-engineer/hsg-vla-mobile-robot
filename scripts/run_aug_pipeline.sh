#!/bin/bash
cd "/media/binh/New Volume/VLA_Project/08_HSG_VLA"
PY=.venv_det/bin/python
echo "[$(date +%H:%M)] gen aug"
nice -n 10 python3 scripts/gen_macro_data.py --bench data/bench_aug --splits train_aug --workers 4 --stales 0,0,0,0 --dr --k 6 --out results/q/macro_aug_crn.npz > results/q/macro_aug_crn.log 2>&1 || exit 1
nice -n 10 python3 scripts/gen_macro_data.py --splits train --workers 4 --stales 0,0,0,0 --dr --k 6 --out results/q/macro_dr_crn.npz > results/q/macro_dr_crn.log 2>&1 || exit 1
echo "[$(date +%H:%M)] train"
E=""
for s in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES= $PY scripts/train_q.py results/q/macro_dr_crn.npz results/q/macro_aug_crn.npz --out results/q/macro_crn_s$s.npz --hidden 64 --epochs 150 --wd 1e-3 --advantage --seed $s > results/q/macro_crn_s$s.log 2>&1; E="$E+results/q/macro_crn_s$s.npz"; done
E=${E#+}
echo "[$(date +%H:%M)] eval"
nice -n 10 python3 scripts/run_active.py --splits val,test_world --map-verify --mapping-views 150 --stale 0.3 --stale-radius 4 --policies "region0.8,macro:$E,macro:$E@0.01,macro:$E@0.02,macro:$E@0.04" --out results/active/macro_crn_stale0.3 > results/active/macro_crn_stale0.3.log 2>&1
echo "[$(date +%H:%M)] done"
