#!/bin/bash
# Add real-building TRAIN variants to the selector's data, retrain 5 seeds, evaluate on held-out real_test
# (+ the sim val/test_world to check nothing else got worse). real_test is never used for training.
cd "/media/binh/New Volume/VLA_Project/08_HSG_VLA"
PY=.venv_det/bin/python
echo "[$(date +%H:%M)] gen real_train"
HSG_MAP=real nice -n 10 python3 scripts/gen_macro_data.py --bench data/bench_real --splits real_train --workers 3 --stales 0,0,0,0 --dr --k 6 --out results/q/macro_real_crn.npz > results/q/macro_real_crn.log 2>&1 || exit 1
echo "[$(date +%H:%M)] train"
E=""
for s in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES= nice -n 10 $PY scripts/train_q.py results/q/macro_dr_crn.npz results/q/macro_aug_crn.npz results/q/macro_real_crn.npz --out results/q/macro_real_s$s.npz --hidden 64 --epochs 150 --wd 1e-3 --advantage --seed $s > results/q/macro_real_s$s.log 2>&1; E="$E+results/q/macro_real_s$s.npz"; done
E=${E#+}
echo "[$(date +%H:%M)] eval"
for S in 0.3 0.0 0.15 0.5; do
  [ -f results/active/realtrained_stale$S/results.json ] && continue
  HSG_MAP=real nice -n 10 python3 scripts/run_active.py --bench data/bench_real --splits real_orig,real_test --map-verify --mapping-views 150 --stale $S --stale-radius 4 --policies "region0.8,macro:$E@0,macro:$E@0.02" --out results/active/realtrained_stale$S > results/active/realtrained_stale$S.log 2>&1
done
nice -n 10 python3 scripts/run_active.py --splits val,test_world --map-verify --mapping-views 150 --stale 0.3 --stale-radius 4 --policies "region0.8,macro:$E@0,macro:$E@0.02" --out results/active/realtrained_sim_stale0.3 > results/active/realtrained_sim_stale0.3.log 2>&1
echo "[$(date +%H:%M)] done"
