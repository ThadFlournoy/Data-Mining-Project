# EECS 568 Course Project: Health Prediction on Synthetic MIMIC-III

We predict two outcomes for each hospital admission from its diagnosis, procedure, and drug codes:
**in-hospital mortality** (primary task) and **prolonged stay (> 7 days)**. We compare the course's RNN
baseline with **CodeAttn-Hybrid**, a code-level self-attention model, on PyHealth's synthetic MIMIC-III.

**Data statement:** all experiments use PyHealth's synthetic MIMIC-III data (official course copy,
verified by SHA-256). No real patient data was used.

## 1. Setup

Python 3.11 is required.

```bash
python3.11 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt   # pinned: pyhealth==1.1.6, numpy<2, pandas<2, setuptools<81
```

`requirements-lock.txt` lists the exact package versions we used (`pip freeze`).

## 2. Data

1. Download `synthetic_mimic3_eecs568.zip` from Canvas.
2. Unzip it so the six CSV files are in `data/synthetic_mimic3/`. The `data/` folder is in `.gitignore` and is never committed.
3. Check the files: `python baseline_synthetic_mimic3_rnn.py --verify` (all six should say `OK`).

The CSV files are never modified. All preprocessing happens in code.

## 3. Reproduce every result (one command)


python run_all.py add --dev for a quick smoke test on a small subset


This verifies the data, trains the RNN baseline and every CodeAttn variant on seeds 42, 43, and 44,
and writes the report tables to `results/tables.md`. Finished runs are skipped, so the script can be
stopped and restarted. A full run from scratch takes about 2 hours on an Apple-silicon laptop CPU.

To rebuild only the tables: `python make_tables.py --method codeattn-hybrid`

### Single runs

```bash
# baseline
python baseline_synthetic_mimic3_rnn.py --task mortality --model rnn --seed 42 --output runs/mortality_rnn_s42
# our method and its ablation
python method_code_transformer.py --task mortality --variant hybrid   --seed 42
python method_code_transformer.py --task mortality --variant sum_only --seed 42
```

## 4. Configuration

Hyperparameters live in config files, not in code:

| File | Used by | Settings |
|---|---|---|
| `configs/baseline.json` | RNN baseline | 10 epochs, batch size 64 (PyHealth defaults otherwise: Adam, lr 1e-3, embedding/hidden 128) |
| `configs/codeattn.json` | all CodeAttn variants | 10 epochs, batch size 64, Adam lr 3e-4, dim 64, 1 layer, 4 heads, dropout 0.2 |

Fixed for every run: cohort function, patient-level 80/10/10 split with seed 42, metrics (AUROC, AUPRC),
and model seeds 42/43/44. The test score uses the checkpoint with the best validation AUROC.
Inputs are only the admission's diagnosis, procedure, and drug codes. No outcome or end-of-stay field
(DEATHTIME, DISCHTIME, DISCHARGE_LOCATION, LOS, DOD) is used.

## 5. Cohort (reproduced exactly)

| Quantity | Value |
|---|---|
| Patients / admissions in the data | 49,993 / 52,769 |
| Task cohort (admissions with all three code types) | 45,006 |
| Mortality positives | 1,858 (4.13%) |
| Prolonged-stay positives | 9,423 (20.94%) |
| Train / val / test (by patient, seed 42) | 36,011 / 4,495 / 4,500 |

## 6. Method

Each sample is a single admission. The baseline passes the codes as one visit, so PyHealth sums all code
embeddings into one vector and the RNN runs over a sequence of length 1.

**CodeAttn** treats every code as its own token. Each code embedding gets a code-type embedding
(diagnosis / procedure / drug), a learned [CLS] token is prepended, and one Transformer encoder layer lets
codes attend to each other. **CodeAttn-Hybrid** (final method) concatenates the [CLS] output with a
sum-pooled branch, `tanh(W · Σ embeddings)`. The sum keeps the number of codes, which the RNN baseline
also uses.

| Variant (`--variant`) | Description | Role |
|---|---|---|
| `hybrid` | attention [CLS] + sum branch | **final method** |
| `sum_only` | Hybrid without the attention branch | ablation |
| `full` | attention [CLS] only | variant |
| `no_attn` | mean pooling instead of attention | ablation |
| `no_type` | attention without code-type embeddings | ablation |

The final method was chosen by validation AUROC averaged over both tasks: Hybrid 0.7281 vs. CodeAttn 0.7241. The two tie on mortality (0.8618 vs. 0.8628); Hybrid is better on prolonged stay (0.5944 vs. 0.5853). Rerunning CodeAttn seed 42 reproduced its test scores exactly (AUROC 0.8727, AUPRC 0.3983).

## 7. Results (test split, mean ± std over seeds 42/43/44)

**Table 1: baseline vs. method**

| Model | Mortality AUPRC | Mortality AUROC | Prolonged stay AUPRC | Prolonged stay AUROC |
|---|---|---|---|---|
| Baseline (RNN) | 0.3952 ± 0.0210 | 0.8654 ± 0.0064 | 0.2886 ± 0.0076 | 0.5963 ± 0.0093 |
| CodeAttn-Hybrid | 0.4008 ± 0.0031 | 0.8614 ± 0.0038 | 0.2816 ± 0.0068 | 0.6004 ± 0.0049 |
| Δ (Method − Baseline) | +0.0056 | −0.0040 | −0.0069 | +0.0041 |

**Table 2: ablations on mortality**

| Variant | AUPRC | AUROC | Params | Train s/run |
|---|---|---|---|---|
| CodeAttn-Hybrid | 0.4008 ± 0.0031 | 0.8614 ± 0.0038 | 747,649 | 339 |
| Hybrid w/o attention (sum only) | 0.3031 ± 0.0254 | 0.8296 ± 0.0159 | 714,113 | 23 |
| CodeAttn (attention only) | 0.3984 ± 0.0157 | 0.8609 ± 0.0108 | 743,425 | 339 |
| CodeAttn w/o attention (mean pool) | 0.2545 ± 0.0103 | 0.8358 ± 0.0019 | 709,953 | 27 |
| CodeAttn w/o code-type embedding | 0.4015 ± 0.0169 | 0.8627 ± 0.0108 | 743,425 | 328 |
| Baseline (RNN) | 0.3952 ± 0.0210 | 0.8654 ± 0.0064 | 1,716,609 | 36 |

Hardware: Apple-silicon MacBook, CPU only. Scoring the 4,500 test admissions takes about 1 s for every model.

## 8. Repository layout

```
baseline_synthetic_mimic3_rnn.py   course baseline (unchanged) + --verify data check
method_code_transformer.py         CodeAttn / CodeAttn-Hybrid and ablations
make_tables.py                     builds Table 1, Table 2, and the validation model-selection table
run_all.py                        one command for every result --dev = quick smoke test
configs/                           hyperparameters
runs/<task>_<model>_s<seed>/       log.txt, result_*.json, checkpoints best.ckpt (checkpoint used for test scores)
explore/                           early exploratory runs (big CodeAttn, RETAIN, PyHealth Transformer)
results/tables.md                  tables printed by make_tables.py
requirements.txt                   pinned environment (course); requirements-lock.txt = exact versions
```

## 9. Limitations

- Synthetic data: absolute metric values are not clinically meaningful.
- The method ties the baseline on mortality: the differences are smaller than the seed-to-seed spread.
- The CodeAttn model size (dim 64, 1 layer, lr 3e-4) was chosen after an early comparison that looked at
  the seed-42 test score. Hybrid vs. CodeAttn was then chosen on validation AUROC.
- Results can differ in the last digits across machines and PyTorch versions, even with fixed seeds.
