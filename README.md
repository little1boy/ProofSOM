# ProofSOM

Reference condition shaping and deterministic evidence anchoring for auditable
edge traffic decisions. This repository holds the evaluation code, the
anchoring implementation, the data-split configuration and the figure scripts
described in the Data and Code Availability section of the manuscript.

## Layout

```
code/                     evaluation and anchoring code
  iot_lib.py              dataset adapters, hashed split, sampling, serialization,
                          two- and three-question request builders
  nsl_lib.py              minimal compatibility layer (see Notes)
  build_pool_iot.py       candidate pool construction, consensus cleaning, rare-class floor
  select_examples_iot.py  k-medoids condensation of the reference set
  ablation_examples.py    ablation configurations of reference shaping
  sweep_iot.py            per-flow two- and three-question scan, writes preds jsonl
  anchor_eval_iot.py      deterministic anchor evaluation
  calibrate.py            dev-side threshold calibration (NSL line)
  intervention.py         field-masking intervention (NSL line)
  emit_eval.py            evaluation export
  baseline_ml.py          RF and XGBoost baselines under the same budget
  stats_preds.py          metrics from a preds file
  qdist.py                local label agreement distribution (Fig. 3c)
  calib_case_154538.py    single-flow calibration on the case-study flow
  examples_iot_*_k1.json  per-class medoid examples, seed 13, K = 1
  figure/                 early figure scripts
figure_scripts/           final figure scripts and shared plotting style
```

## Requirements

Python 3.9 or later, with `numpy`, `matplotlib`, `pandas` (optional for
`baseline_ml.py`, together with `scikit-learn` and `xgboost`).

For the decision service:

- `startlux-decide` from the StartLux-Decision repository,
- `transformers` 5.6 or later and `jinja2`,
- llama.cpp, build b11549 or later, with a non-causal attention patch.

Install the package from its repository checkout:

```bash
pip install -e <path to StartLux-Decision>
```

## Data

Place the three public datasets under `data/` with the following layout, which
is what `iot_lib.py` expects.

```
data/Edge-IIoTset dataset/ML-EdgeIIoT-dataset.csv
data/TON_IoT/train_test_network.csv
data/MedSec-25 IoMT Cybersecurity Dataset/MedSec-25.csv
```

Edge-IIoTset has 61 features plus two label columns, TON_IoT has 42 features
with `type` as the label column, and MedSec-25 has 83 features of which four
identifier columns are dropped. Splits are fixed by hashing with seed 1234,
candidate pools are sampled with seed 13 capped at 1000 per class, and the
test set is sampled with seed 7, 200 flows per dataset. All thresholds are
determined on the dev side only.

## Model and serving

The backbone is StartLux-Decision v1.1 4B Instant, quantized to Q8_0, about
4.48 GB. The weights are released under CC BY-NC 4.0 and are not redistributed
here. They are available from the StartLux organization on ModelScope and
Hugging Face, repository `StartLux-Decision-v1.1-4B-Instant-GGUF`, file
`StartLux-Decision-v1.1-4B-Instant-Q8_0.gguf`. The tokenizer and the decision
configuration come from `StartLux-Decision-v1.1-4B-Instant` in the same
organization.

Start llama-server with the flags below. They are not optional. The Instant
model reads its prompt bidirectionally, and a server started with defaults
evaluates the prompt in pieces and returns different probabilities without
raising an error.

```bash
llama-server -m <model dir>/StartLux-Decision-v1.1-4B-Instant-Q8_0.gguf \
  -ngl 99 -c 20480 --parallel 1 --ctx-checkpoints 0 -b 16384 -ub 16384 \
  --port 8081
```

Then put the decision server in front of it, with the bidirectional mode set
explicitly so that the package does not probe the context:

```bash
export STARTLUX_LLAMACPP_BIDIR=server
startlux-decide serve --model <model dir> --backend llamacpp \
  --llamacpp-url http://127.0.0.1:8081 --port 8090
```

## Reproducing the results

All commands below are run for `--ds edge`, `--ds ton` and `--ds medsec`,
with `data/` as the working directory so that the relative dataset paths
resolve.

```bash
# 1. candidate pool, consensus cleaning, rare-class floor  (~25 s for Edge)
python ../code/build_pool_iot.py --ds edge --seed 13 --out pool_iot_edge_s13.json

# 2. medoid condensation, K = 1 per class  (~2 s)
python ../code/select_examples_iot.py --ds edge --pool pool_iot_edge_s13.json \
  --k 1 --out examples_iot_edge_s13_k1.json

# 3. per-flow three-question scan  (about 45 min for Edge on the setup used here)
python ../code/sweep_iot.py --ds edge --n 200 --seed 7 --test-only --inline \
  --examples-file examples_iot_edge_s13_k1.json \
  --out preds_iot_edge_s13_k1.jsonl

# 4. metrics at the dataset threshold
python ../code/stats_preds.py preds_iot_edge_s13_k1.jsonl --ds edge
```

`qdist.py` reproduces the agreement distribution reported under Proposition 1,
and `calib_case_154538.py` reruns the case-study flow of the manuscript.

## Expected results

Thresholds are 0.35 for Edge-IIoTset, 0.50 for TON_IoT and 0.72 for MedSec-25.
The figures reported in the manuscript and those obtained by an independent
rerun of this code on a different machine are listed together.

| Dataset | F1 (paper) | F1 (rerun) | Recall (paper / rerun) | FPR (paper / rerun) | Novel recall |
|---|---|---|---|---|---|
| Edge-IIoTset | 0.8954 | 0.8917 | 0.849 / 0.8492 | 0.081 / 0.0946 | 0.85 (17/20) |
| TON_IoT | 0.8966 | 0.8923 | 0.929 / 0.9206 | 0.243 / 0.2432 | 0.90 (18/20) |
| MedSec-25 | 0.8722 | 0.8722 | 0.7857 / 0.7857 | 0.027 / 0.0270 | not applicable |

The MedSec-25 row matches the manuscript to four decimal places. The other two
differ by at most 0.0043 in F1. The difference is consistent with the
reference examples, which were regenerated by `select_examples_iot.py` after
the original working directory was lost. When categorical features are
one-hot encoded, distance ties occur and the medoid chosen can be a different
member of the same tie class. MedSec-25 has numerical features only and no
ties, which is why it reproduces exactly. Judgements agree at the verdict
level on all three datasets, and the novel-attack recall is identical on the
two datasets that carry a novel quota.

## Notes

- `nsl_lib.py` is a minimal compatibility layer, not the original file. Only
  `load_examples_from_file` is implemented, since that is the only symbol the
  IoT pipeline uses. The remaining entries belong to an earlier NSL-KDD line
  of experiments and raise `NotImplementedError` when called.
- `select_examples_iot.py` is likewise a rewrite. The original script targeted
  NSL-KDD with hard-coded class names. The algorithm is the same farthest-first
  initialization with alternating medoid updates.
- `style_common.py` in `figure_scripts/` was reconstructed to match the
  interface used by the figure scripts. Rendered figures are close to the
  originals but not guaranteed to be pixel-identical.
- The figure scripts expect intermediate data files (`fig_data.json`,
  `fig2_data.json`, `fig5_data.json`) that are produced by `prep_data.py` from
  the prediction files and are not included here.
- Prediction files (`preds_*.jsonl`) are not included. They are produced by
  step 3 above and take roughly 45 to 70 minutes per dataset on an RTX 3070
  8 GB.

## License

The code in this repository is released under the MIT License. The
model weights are distributed by StartLux under CC BY-NC 4.0 and are subject
to that license.
