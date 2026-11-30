"""
Controlled experiment runner.

Usage (from the thedivsharma folder, seal_env active):
    python run_suite.py --model small --articles 15
    python run_suite.py --model small --articles 50
    python run_suite.py --model big   --articles 15
    python run_suite.py --model big   --articles 50

Only TWO things change between experiments: the model and the number of
articles. Every other setting is the original teammate value and is fixed
below, so the four results can be compared fairly.

Safety: refuses to start if results/cache or results/runs already contain
files (so old cache can never leak in). When all runs succeed it prints the
summary and moves results/ to results_<model>_<articles>/ so the next
experiment starts from a clean folder.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
PYTHON = str(REPO_ROOT.parent / "seal_env" / "Scripts" / "python.exe")

MODELS = {
    "small": "Qwen/Qwen2.5-0.5B",
    "big":   r"C:\Users\PESU-RF\Desktop\TEAM39_Capstone\SEAL_Scaled\modelsqwen2.5-7b",
}

# ---- fixed for ALL experiments (teammate's original values) ----------------
SEEDS_DEFAULT         = [1, 2, 3]
MODES                 = ["baseline", "replay", "nsce"]
QUESTIONS_PER_ARTICLE = 8
SELF_EDIT_MODEL       = "qwen2.5:1.5b"   # teammate's self-edit writer (ollama)
EVAL_BATCH_SIZE       = "8"              # speed only; does not change answers
# LoRA r=16, alpha=32, epochs=2, lr=5e-5, replay_n=2, nsce budget=64,
# train batch=1, grad checkpointing ON  -> all left at run_continual.py defaults
# ----------------------------------------------------------------------------


def run(cmd):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(REPO_ROOT))
    print(f"  -> exit {r.returncode} ({time.time()-t0:.0f}s)", flush=True)
    return r.returncode == 0


def cache_ready(seed, k):
    p = REPO_ROOT / "results" / "cache" / f"seed{seed}.json"
    try:
        return len(json.loads(p.read_text()).get("articles", [])) == k
    except Exception:
        return False


def run_ready(seed, mode, k):
    p = REPO_ROOT / "results" / "runs" / f"seed{seed}_{mode}.json"
    try:
        return json.loads(p.read_text()).get("steps_completed") == k
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["small", "big"], required=True)
    ap.add_argument("--articles", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS_DEFAULT)
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run of the SAME experiment")
    args = ap.parse_args()

    model_name = MODELS[args.model]
    k = args.articles
    tag = f"{args.model}_{k}"
    results = REPO_ROOT / "results"

    leftovers = [d for d in (results / "cache", results / "runs")
                 if d.exists() and any(d.iterdir())]
    if leftovers and not args.resume:
        print("STOP: results/ already has files from an earlier experiment:")
        for d in leftovers:
            print("   ", d)
        print("Move or delete the results folder first (or use --resume if this "
              "is the same experiment you are continuing).")
        sys.exit(2)

    print(f"=== EXPERIMENT {tag}: model={model_name}, articles={k}, "
          f"questions={QUESTIONS_PER_ARTICLE}, seeds={args.seeds} ===")

    failures = []
    for seed in args.seeds:
        if cache_ready(seed, k):
            print(f"[skip] cache seed{seed} complete")
        else:
            ok = run([PYTHON, "generate_self_edits.py",
                      "--seed", str(seed),
                      "--k_articles", str(k),
                      "--questions_per_article", str(QUESTIONS_PER_ARTICLE),
                      "--model_name", model_name,
                      "--self_edit_model", SELF_EDIT_MODEL])
            if not ok:
                failures.append(f"cache seed{seed}")
                continue
        for mode in MODES:
            if run_ready(seed, mode, k):
                print(f"[skip] run seed{seed}_{mode} complete")
                continue
            ok = run([PYTHON, "run_continual.py", "--seed", str(seed),
                      "--mode", mode, "--eval_batch_size", EVAL_BATCH_SIZE])
            if not ok:
                failures.append(f"run seed{seed}_{mode}")

    print("\n=== SUITE FINISHED ===")
    if failures:
        print("FAILURES:", failures)
        print("results/ left in place so you can fix and re-run with --resume")
        sys.exit(1)

    run([PYTHON, "analyze_results.py"])
    dest = REPO_ROOT / f"results_{tag}"
    if dest.exists():
        print(f"NOT moving results: {dest} already exists")
        sys.exit(1)
    shutil.move(str(results), str(dest))
    print(f"\nSaved this experiment to: {dest}")
    print("results/ is now empty, ready for the next experiment.")


if __name__ == "__main__":
    main()
