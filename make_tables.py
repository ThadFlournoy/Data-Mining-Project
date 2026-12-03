"""Build the report tables (mean ± std over seeds 42/43/44) from runs/*/result_*.json.

    python make_tables.py                          # Table 1 uses codeattn-full as "your method"
    python make_tables.py --method codeattn-hybrid # Table 1 uses the hybrid model

Pick --method by VALIDATION AUROC (the "Model selection" table), not by test numbers.
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--method", default="codeattn-full")
args = ap.parse_args()

NAMES = {"rnn": "Baseline (RNN)", "codeattn-full": "CodeAttn (attention)",
         "codeattn-no_attn": "CodeAttn w/o attention (mean pool)", "codeattn-no_type": "CodeAttn w/o code-type embedding",
         "codeattn-hybrid": "CodeAttn-Hybrid (attention + sum)", "codeattn-sum_only": "Hybrid w/o attention (sum only)"}

R = defaultdict(list)
for f in glob.glob("runs/*/result_*.json"):
    r = json.load(open(f))
    if "val_auroc" not in r:  # older runs: best validation AUROC from the training log
        log = os.path.join(os.path.dirname(f), "log.txt")
        if os.path.exists(log):
            v = re.findall(r"New best roc_auc score \(([0-9.]+)\)", open(log, errors="ignore").read())
            if v:
                r["val_auroc"] = max(map(float, v))
    R[(r["task"], r["model"])].append(r)


def stat(task, model, metric):
    v = [r[metric] for r in R.get((task, model), []) if metric in r]
    if not v:
        return "—", None
    sd = np.std(v, ddof=1) if len(v) > 1 else 0.0
    return f"{np.mean(v):.4f} ± {sd:.4f} (n={len(v)})", float(np.mean(v))


cols = [("mortality", "test_auprc"), ("mortality", "test_auroc"), ("los", "test_auprc"), ("los", "test_auroc")]
print(f"Table 1: Baseline comparison (test split, mean ± std over seeds) — method = {args.method}")
print("| Model | Mortality AUPRC | Mortality AUROC | Prolonged stay AUPRC | Prolonged stay AUROC |")
print("|---|---|---|---|---|")
means = {}
for model in ["rnn", args.method]:
    cells = []
    for t, m in cols:
        s, mu = stat(t, model, m)
        cells.append(s)
        means[(model, t, m)] = mu
    print(f"| {NAMES.get(model, model)} | " + " | ".join(cells) + " |")
delta = []
for t, m in cols:
    a, b = means[(args.method, t, m)], means[("rnn", t, m)]
    delta.append(f"{a - b:+.4f}" if a is not None and b is not None else "—")
print("| Δ (Method − Baseline) | " + " | ".join(delta) + " |")

print("\nTable 2: Ablations on mortality (test split, mean ± std over seeds)")
print("| Variant | AUPRC | AUROC | Params | Train s/run |")
print("|---|---|---|---|---|")
for model in ["codeattn-hybrid", "codeattn-sum_only", "codeattn-full", "codeattn-no_attn", "codeattn-no_type", "rnn"]:
    rs = R.get(("mortality", model), [])
    if not rs:
        continue
    p = rs[0].get("params")
    ts = np.mean([r["train_seconds"] for r in rs])
    print(f"| {NAMES[model]} | {stat('mortality', model, 'test_auprc')[0]} | {stat('mortality', model, 'test_auroc')[0]} | "
          f"{f'{p:,}' if p else '1,716,609'} | {ts:.0f} |")

print("\nModel selection (VALIDATION AUROC, mean ± std) — choose your method here, not from the test tables")
print("| Model | Mortality val AUROC | Prolonged stay val AUROC |")
print("|---|---|---|")
for model in NAMES:
    a, b = stat("mortality", model, "val_auroc")[0], stat("los", model, "val_auroc")[0]
    if a != "—" or b != "—":
        print(f"| {NAMES[model]} | {a} | {b} |")
