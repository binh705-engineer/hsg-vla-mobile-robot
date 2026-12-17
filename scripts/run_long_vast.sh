#!/bin/bash
# On Vast: long-command improvement. Option values = success of the WHOLE command (rest by the region rule), new
# inputs n_left / next_kind_object; data from bench_v1 train + real-building train variants (+ their multi-step
# commands); 3 seeds; eval on held-out real_test (+ multi-step real_test_ms) and the sim val/test_world.
cd /root/hsg_gazebo
source venv/bin/activate
export HSG_ROBOT_PKG=/root/Downloads/skid_robot_v2
TORCHPY=/root/VLA_Cloud/ml_env/bin/python
L=results/q
echo "[$(date +%H:%M)] gen"
[ -f $L/macro_long_v1.npz ] || python scripts/gen_macro_data.py --splits train --workers 10 --to-end --out $L/macro_long_v1.npz > $L/macro_long_v1.log 2>&1 &
pgrep -f "macro_long_real.npz" > /dev/null || [ -f $L/macro_long_real.npz ] || HSG_MAP=real python scripts/gen_macro_data.py --bench data/bench_real --splits real_train,real_train_ms --workers 10 --to-end --out $L/macro_long_real.npz > $L/macro_long_real.log 2>&1 &
wait
while pgrep -f "gen_macro_data.py --bench data/bench_real --splits real_train,real_train_ms" > /dev/null; do sleep 30; done
[ -f $L/macro_long_v1.npz ] && [ -f $L/macro_long_real.npz ] || { echo "gen failed"; exit 1; }
echo "[$(date +%H:%M)] train"
E=""
for s in 0 1 2; do $TORCHPY scripts/train_q.py $L/macro_long_v1.npz $L/macro_long_real.npz --out $L/macro_long_s$s.npz --seed $s > $L/macro_long_s$s.log 2>&1; E="$E+$L/macro_long_s$s.npz"; done
E=${E#+}
echo "[$(date +%H:%M)] eval"
P="region0.8,macro:$L/macro_r1_net.npz@0.02,macro:$L/macro_long_s0.npz@0.02,macro:$E@0.02,macro:$E@0"
for S in 0.3 0.15 0.5; do
  HSG_MAP=real python scripts/run_active.py --bench data/bench_real --splits real_test,real_test_ms --map-verify --mapping-views 150 --stale $S --stale-radius 4 --policies "$P" --out results/active/long_real_stale$S > results/active/long_real_stale$S.log 2>&1 &
done
python scripts/run_active.py --splits val,test_world --map-verify --mapping-views 150 --stale 0.3 --stale-radius 4 --policies "$P" --out results/active/long_sim_stale0.3 > results/active/long_sim_stale0.3.log 2>&1 &
wait
echo "[$(date +%H:%M)] done"
