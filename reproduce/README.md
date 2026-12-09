# Reproducing the tables

All commands run from `sage/` with Python 3.10+ and `numpy` (`torch` only for the learned baseline). The measured skill models are read from `../data/skill_models/` (override with `SAGE_MODELS=...`). Every run prints its table to the terminal and writes the per-situation results to `--out`. Add `--procs N` to use N processes.

Shorthands used below:

```bash
REF='{"speed":1.0,"reach":1.0,"q":0.95,"p_fall":0.03,"kick":1.0}'   # reference generic keeper
M=../data/measurements
```

## Table I: skill outcomes

The saved and cleared rows are counts over the 384 episodes per variant in `data/measurements/n_{abl,clr,dir}_{s3,s5,alte}.jsonl` (block, block and clear, directed). Opponent first and danger:

```bash
python gk_threat.py --n 1000 --save-model e6v7c --t-clear 0.30 1.76 \
  --skill blocca=$M/n_abl_cmd9.jsonl \
  --skill spazza=$M/n_clr_s3.jsonl,$M/n_clr_s5.jsonl,$M/n_clr_alte.jsonl \
  --skill lato_caso=$M/n_dir_s3.jsonl,$M/n_dir_s5.jsonl,$M/n_dir_alte.jsonl
```

Add `--t-ready 3.0` for the slower keeper of the text. Our outputs: `table1/danger_tr0.6.txt` and `table1/danger_tr3.0.txt`.

## Table II: generic keepers and our two keepers

Generic keepers (1000 situations, seed 20). Each card is the first line of the corresponding output; for the reference keeper:

```bash
python gk_subbuteo.py --n 1000 --seed 20 --def-active --cap "$REF" --p-reb 0.6 \
  --policies linea esce_sempre soglia bhuman26 sage
```

`linea` is Wait, `esce_sempre` is Chase the ball, `soglia` is Threshold, `bhuman26` the benchmark, `sage` ours. Thr.\* is `soglia` with `--thr-margin m`, `m` in {0, 0.75, 1.5, 2.5, 4.0}, chosen on seed 21 and reported on seed 20.

Final keeper (block and clear, 3 x 1500 situations):

```bash
for s in 0 1 2; do
  python gk_subbuteo.py --n 1500 --seed $s --def-active --save-model e3v7c --p-reb 0.5 \
    --policies linea esce_sempre soglia bhuman26 sage
done
```

Baseline keeper: the same with `--save-model fsm --p-reb 0.96`. Wrong cards: `--cap <keeper that plays> --plan-cap <card the selector plans with> --policies sage`.

## Learned choice (PPO baseline)

```bash
python gk_rl_switch.py train --out rl_ref.npz --iters 300 --episodes 4096 --seed 1
python gk_rl_switch.py eval --rl-ref rl_ref.npz -- --n 1000 --seed 20 --def-active --p-reb 0.6 --cap "$REF"
```

The training-budget points use `--iters 10 --episodes 1024` (10 thousand), `--iters 25 --episodes 2048` (50 thousand) and `--iters 49 --episodes 4096` (200 thousand). For our two keepers add the `--save-model` and `--p-reb` of Table II to both training and evaluation. `rl/an.py` computes the paired differences.

## Table III: unseen opponents

```bash
python gk_rl_switch.py eval --novel A -- --n 2000 --seed 20 --def-active --p-reb 0.6 --cap "$REF" \
  --policies linea soglia bhuman26 sage sage_wide
```

`--novel` takes `none`, `A`, `B` or `R` (random). For the final keeper use `--n 1500 --seed 0 --save-model e3v7c --p-reb 0.5`. The Wider columns are `sage_wide` run with `NO_LOB=1`. `table3/tab_nolob.py` builds the table from the outputs (set `RESULTS` to their folder), leaving out the situations listed in `table3/lob*.json`.

## Safety

```bash
for s in 0 1 2; do
  python gk_subbuteo.py --n 1500 --seed $s --def-active --save-model e3v7c --p-reb 0.5 --policies bhuman26 linea sage
  python gk_subbuteo.py --n 1500 --seed $s --def-active --save-model e3v7c --p-reb 0.5 --policies bhuman26 linea sage --safe-stop
done
```

Our outputs are in `safety/`.
