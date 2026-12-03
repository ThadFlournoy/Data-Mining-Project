"""EECS 568 method: code-level Transformer (CodeAttn) on the official cohort.

The baseline wraps each admission's codes as [[codes]] (one visit), so PyHealth sums every
code into a single vector and the RNN runs over a length-1 sequence. CodeAttn instead treats
the admission's diagnosis, procedure, and drug codes as one set of tokens, adds a code-type
embedding, prepends a learned [CLS] token, and applies self-attention so codes can interact.

Data, cohort, split (seed 42), trainer, metrics, and seeds are identical to the baseline.

    python method_code_transformer.py --task mortality --variant full    --seed 42
    python method_code_transformer.py --task mortality --variant no_attn --seed 42   # ablation 1
    python method_code_transformer.py --task mortality --variant no_type --seed 42   # ablation 2
    python method_code_transformer.py --task mortality --variant hybrid  --seed 42   # final method
    python method_code_transformer.py --task mortality --variant sum_only --seed 42  # ablation of hybrid

Hyperparameters are read from configs/codeattn.json (override with --config or any flag).
"""
import argparse
import json
import os
import time

import torch
import torch.nn as nn
from pyhealth.datasets import MIMIC3Dataset, get_dataloader, split_by_patient
from pyhealth.models import BaseModel
from pyhealth.trainer import Trainer
from pyhealth.utils import set_seed

from baseline_synthetic_mimic3_rnn import EXPECTED, EXPECTED_POSITIVES, SPLIT_SEED, TASKS

FEATURES = ["conditions", "procedures", "drugs"]


class CodeAttn(BaseModel):
    """variant: full     = type emb + [CLS] self-attention
                no_attn  = same embeddings, masked mean pooling instead of attention
                no_type  = attention without code-type embeddings
                hybrid   = [CLS] attention output concatenated with a sum-pooled branch (keeps code counts, like the RNN)
                sum_only = hybrid without the attention branch (ablation of hybrid)"""

    def __init__(self, dataset, variant="full", dim=64, layers=1, heads=4, dropout=0.2, max_codes=256):
        super().__init__(dataset=dataset, feature_keys=FEATURES, label_key="label", mode="binary")
        self.variant = variant
        self.max_codes = max_codes
        self.feat_tokenizers = self.get_feature_tokenizers()
        self.label_tokenizer = self.get_label_tokenizer()
        self.embeddings = self.get_embedding_layers(self.feat_tokenizers, dim)
        self.type_emb = nn.Embedding(len(FEATURES), dim)
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        if variant not in ("no_attn", "sum_only"):  # ablations without attention have no attention parameters
            layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        if variant in ("hybrid", "sum_only"):  # sum branch: no LayerNorm, so the number of codes still shows
            self.sum_proj = nn.Sequential(nn.Linear(dim, dim), nn.Tanh())
        self.drop = nn.Dropout(dropout)
        n_in = 2 * dim if variant == "hybrid" else dim
        self.fc = nn.Linear(n_in, self.get_output_size(self.label_tokenizer))

    def encode(self, **kwargs):
        toks, masks = [], []
        for i, key in enumerate(FEATURES):
            # one visit per sample (PyHealth already de-duplicates codes); optional length cap per type
            codes = [[v[0][: self.max_codes]] for v in kwargs[key]]
            ids = self.feat_tokenizers[key].batch_encode_3d(codes)  # [B, 1, n]
            ids = torch.tensor(ids, dtype=torch.long, device=self.device).flatten(1)  # [B, n]
            x = self.embeddings[key](ids)
            if self.variant != "no_type":
                x = x + self.type_emb.weight[i]
            toks.append(x)
            masks.append(ids != 0)  # 0 = padding
        x, mask = torch.cat(toks, 1), torch.cat(masks, 1)
        m = mask.unsqueeze(-1).float()
        if self.variant == "no_attn":
            return self.norm((x * m).sum(1) / m.sum(1).clamp(min=1))
        if self.variant in ("hybrid", "sum_only"):
            summed = self.sum_proj((x * m).sum(1))
            if self.variant == "sum_only":
                return summed
        h = torch.cat([self.cls.expand(x.size(0), -1, -1), x], 1)
        hmask = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
        cls = self.norm(self.encoder(h, src_key_padding_mask=~hmask)[:, 0])
        return torch.cat([cls, summed], 1) if self.variant == "hybrid" else cls

    def forward(self, **kwargs):
        logits = self.fc(self.drop(self.encode(**kwargs)))
        y_true = self.prepare_labels(kwargs[self.label_key], self.label_tokenizer)
        return {"loss": self.get_loss_function()(logits, y_true), "y_prob": self.prepare_y_prob(logits),
                "y_true": y_true, "logit": logits}


def main():
    # hyperparameters come from a JSON config file; any command-line flag overrides the file
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="configs/codeattn.json")
    cfg_path = pre.parse_known_args()[0].config
    ap = argparse.ArgumentParser(parents=[pre])
    ap.add_argument("--root", default="./data/synthetic_mimic3")
    ap.add_argument("--task", choices=TASKS, default="mortality")
    ap.add_argument("--variant", choices=["full", "no_attn", "no_type", "hybrid", "sum_only"], default="full")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--max_codes", type=int, default=256, help="max codes per type; lower = faster")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--output", default=None)
    if os.path.exists(cfg_path):
        ap.set_defaults(**json.load(open(cfg_path)))
    else:
        print(f"[config] {cfg_path} not found, using built-in defaults")
    args = ap.parse_args()
    print(f"[config] {cfg_path}: {vars(args)}")
    name = f"codeattn-{args.variant}"
    out = args.output or f"./runs/{args.task}_{name}_s{args.seed}"
    os.makedirs(out, exist_ok=True)

    set_seed(args.seed)
    base = MIMIC3Dataset(root=args.root, tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"], dev=args.dev)
    sd = base.set_task(TASKS[args.task])
    n_pos = sum(s["label"] for s in sd.samples)
    tr, va, te = split_by_patient(sd, [0.8, 0.1, 0.1], seed=SPLIT_SEED)
    got = {"samples": len(sd), "train": len(tr), "val": len(va), "test": len(te)}
    print(f"[cohort] {got} positives={n_pos}")
    if not args.dev and (got != EXPECTED or n_pos != EXPECTED_POSITIVES[args.task]):
        print("WARNING: cohort differs from the course specification")

    set_seed(args.seed)
    model = CodeAttn(sd, variant=args.variant, dim=args.dim, layers=args.layers, heads=args.heads,
                     dropout=args.dropout, max_codes=args.max_codes)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {name} params={n_params:,}")
    trainer = Trainer(model=model, metrics=["roc_auc", "pr_auc"], output_path=out, exp_name=name)
    t0 = time.time()
    trainer.train(train_dataloader=get_dataloader(tr, args.batch_size, shuffle=True),
                  val_dataloader=get_dataloader(va, args.batch_size, shuffle=False),
                  epochs=args.epochs, monitor="roc_auc", optimizer_params={"lr": args.lr})
    train_s = time.time() - t0
    val_dl = get_dataloader(va, args.batch_size, shuffle=False)
    vm = trainer.evaluate(val_dl)  # best checkpoint is already loaded
    t0 = time.time()
    m = trainer.evaluate(get_dataloader(te, args.batch_size, shuffle=False))
    result = {"task": args.task, "model": name, "seed": args.seed, "epochs": args.epochs, "params": n_params,
              "config": cfg_path, "layers": args.layers, "dim": args.dim, "heads": args.heads, "dropout": args.dropout,
              "max_codes": args.max_codes, "lr": args.lr, "batch_size": args.batch_size,
              "train_seconds": round(train_s), "val_auroc": round(float(vm["roc_auc"]), 4),
              "val_auprc": round(float(vm["pr_auc"]), 4), "test_infer_seconds": round(time.time() - t0, 1),
              "test_auroc": round(float(m["roc_auc"]), 4), "test_auprc": round(float(m["pr_auc"]), 4)}
    print(json.dumps(result, indent=1))
    with open(f"{out}/result_{args.task}_{name}_seed{args.seed}.json", "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
