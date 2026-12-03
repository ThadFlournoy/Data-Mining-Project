"""One command for every result in the report. Works on macOS, Linux, and Windows.

    python run_all.py          # full reproduction (venv active, run from the project folder)
    python run_all.py --dev    # quick smoke test: small data subset, 1 epoch, writes to runs_dev/

Steps: verify data -> RNN baseline -> CodeAttn variants -> tables (results/tables.md).
Hyperparameters: configs/baseline.json and configs/codeattn.json. Seeds 42/43/44; the split seed (42) is fixed in code.
Finished runs (result JSON present) are skipped, so the script can be stopped and restarted.
"""
import argparse
import json
import os
import subprocess
import sys

PY = sys.executable  # the Python of the active environment, on any OS
SEEDS = [42, 43, 44]
# (task, variant, role in the report)
METHOD_RUNS = [
    ("mortality", "hybrid", "final method (Table 1)"),
    ("los", "hybrid", "final method, task 2 (Table 1)"),
    ("mortality", "sum_only", "ablation: Hybrid without attention (Table 2)"),
    ("mortality", "full", "attention-only variant (Table 2)"),
    ("mortality", "no_attn", "ablation: mean pooling instead of attention (Table 2)"),
    ("mortality", "no_type", "ablation: no code-type embedding (Table 2)"),
    ("los", "full", "attention-only variant, task 2"),
]
ENV = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}  # live output; ±/Δ safe on Windows


def run(cmd, log_path=None):
    """Run a command, show its output live, and copy it to log_path (like `tee`)."""
    print(">", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=ENV)
    log = open(log_path, "wb") if log_path else None
    while chunk := proc.stdout.read1(4096):
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
        if log:
            log.write(chunk)
    if log:
        log.close()
    return proc.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="smoke test on a small subset (1 epoch, runs_dev/)")
    args = ap.parse_args()
    runs_dir = "runs_dev" if args.dev else "runs"
    extra = ["--dev", "--epochs", "1"] if args.dev else []
    failed = []

    print("[1/4] Verifying the official data files")
    if run([PY, "baseline_synthetic_mimic3_rnn.py", "--verify"]) != 0:
        sys.exit("Data check failed: re-download synthetic_mimic3_eecs568.zip from Canvas.")

    def one(name, out, result, cmd):
        if os.path.exists(os.path.join(out, result)):
            print(f"skip {out} (done)")
            return
        os.makedirs(out, exist_ok=True)
        print(f"=== {name} -> {out} ===")
        if run(cmd, os.path.join(out, "log.txt")) != 0:
            failed.append(out)

    print("[2/4] RNN baseline (configs/baseline.json)")
    base = json.load(open(os.path.join("configs", "baseline.json")))
    base_args = [a for k, v in base.items() for a in (f"--{k}", str(v))]
    for task in ["mortality", "los"]:
        for seed in SEEDS:
            out = os.path.join(runs_dir, f"{task}_rnn_s{seed}")
            one(f"baseline {task} seed {seed}", out, f"result_{task}_rnn_seed{seed}.json",
                [PY, "baseline_synthetic_mimic3_rnn.py", "--task", task, "--seed", str(seed), "--output", out]
                + base_args + extra)

    print("[3/4] CodeAttn models (configs/codeattn.json)")
    for seed in SEEDS:
        for task, variant, role in METHOD_RUNS:
            out = os.path.join(runs_dir, f"{task}_codeattn-{variant}_s{seed}")
            one(f"CodeAttn {variant} {task} seed {seed} ({role})", out, f"result_{task}_codeattn-{variant}_seed{seed}.json",
                [PY, "method_code_transformer.py", "--config", os.path.join("configs", "codeattn.json"), "--task", task,
                 "--variant", variant, "--seed", str(seed), "--output", out] + extra)

    if args.dev:
        print("[4/4] Skipping tables in --dev mode (smoke test only).")
    else:
        print("[4/4] Tables -> results/tables.md")
        os.makedirs("results", exist_ok=True)
        tables = subprocess.run([PY, "make_tables.py", "--method", "codeattn-hybrid"], capture_output=True, env=ENV)
        sys.stdout.buffer.write(tables.stdout + tables.stderr)
        with open(os.path.join("results", "tables.md"), "wb") as f:
            f.write(tables.stdout)

    if failed:
        print("\nThese runs failed (see their log.txt):", *failed, sep="\n  ")
        sys.exit(1)
    print("\nAll runs finished.")


if __name__ == "__main__":
    main()
