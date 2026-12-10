import argparse, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    (1, "data.py", "download HMDA, lender names and mortgage rates"),
    (2, "db.py", "Clean the data and build data/hmda.duckdb"),
    (3, "analysis.py", "Exploratory figures and tables"),
    (4, "odds.py", "Adjusted odds of denial by group and year"),
    (5, "model.py", "Baseline and ML models (train 2022-2024, test 2025)"),
    (6, "audit.py", "Fairness audit and accuracy-versus-fairness curve"),
    (7, "exp.py", "Statistical tests, tuning, ablation, error analysis, sensitivity"),
]


def main():
    parser = argparse.ArgumentParser(description="Run the mortgage-denial audit pipeline.")
    parser.add_argument("--from", dest="start", type=int, default=1, metavar="N",
                        help="first step to run (default 1)")
    parser.add_argument("--only", type=int, metavar="N", help="run a single step")
    parser.add_argument("--list", action="store_true", help="list the steps and exit")
    args = parser.parse_args()

    if args.list:
        for n, script, what in STEPS:
            print(f"  {n}. {script:<20} {what}")
        return

    numbers = [n for n, _, _ in STEPS]
    chosen = [args.only] if args.only is not None else [n for n in numbers if n >= args.start]
    if not chosen or any(n not in numbers for n in chosen):
        sys.exit(f"Step must be between {numbers[0]} and {numbers[-1]}.")

    started = time.time()
    for n, script, what in STEPS:
        if n not in chosen:
            continue
        print(f"\n===== Step {n} of {len(STEPS)}: {what} ({script}) =====", flush=True)
        t = time.time()
        # sys.executable = the same Python (and installed packages) that is running main.py
        result = subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT)
        if result.returncode != 0:
            sys.exit(f"\nStep {n} ({script}) failed. Fix the error above, then run:  "
                     f"python main.py --from {n}")
        print(f"----- step {n} done in {time.time() - t:.0f}s", flush=True)

    print(f"\nAll done in {(time.time() - started) / 60:.1f} min. "
          "Figures are in figures/, tables are in outputs/.")


if __name__ == "__main__":
    main()
