"""
results.py - collect the results of EVERY run folder (runs_long, runs_creep, runs_*_tp, ...) in one table.

  python results.py            # prints the table, saves results_all.txt and results_curves.png

Needs no simulator. Safe to run at any time. Put it next to long_run.py.
"""
import csv, json, sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
LAST = 5          # number of latest checkpoint evaluations used for the average and the range


def f(x):
    try:
        return float(x)
    except Exception:
        return float("nan")


def load():
    runs = []
    for folder in sorted(ROOT.glob("runs_*")):
        if not folder.is_dir():
            continue
        st = {}
        if (folder / "settings.json").exists():
            st = json.loads((folder / "settings.json").read_text())
        for d in sorted(folder.iterdir()):
            if not (d / "eval.csv").exists() and not (d / "final.json").exists():
                continue
            rows = list(csv.DictReader(open(d / "eval.csv"))) if (d / "eval.csv").exists() else []
            final = json.loads((d / "final.json").read_text()) if (d / "final.json").exists() else None
            speeds = ",".join(f"{s:g}" for s in st.get("speeds", [0, 4.5, 9]))
            runs.append({"label": f"{folder.name}/{d.name}", "speeds": speeds, "tp": st.get("timeout_penalty", 0),
                         "rows": rows, "final": final})
    return runs


def main():
    runs = load()
    if not runs:
        sys.exit(f"no run folders found in {ROOT.resolve()}")
    out = []
    out.append(f"{'run':<34}{'speeds':<12}{'t.pen':>6}{'steps[M]':>9}{'sim-h':>7} | {'FINAL crash/arr/tout (n)':<26} | "
               f"last {LAST} evals: mean crash/arr/tout   crash range | best crash (at)")
    for r in runs:
        rows, fin = r["rows"], r["final"]
        steps = fin["step"] if fin else (f(rows[-1]["step"]) if rows else float("nan"))
        simh = fin["sim_h"] if fin else (f(rows[-1]["sim_h"]) if rows else float("nan"))
        fs = (f"{fin['crash_pct']:.0f}/{fin['arrived_pct']:.0f}/{fin['timeout_pct']:.0f} ({fin['n']})" if fin else "not finished")
        if rows:
            tail = rows[-LAST:]
            m = lambda k: sum(f(x[k]) for x in tail) / len(tail)
            cr = [f(x["crash_pct"]) for x in tail]
            b = min(rows, key=lambda x: f(x["crash_pct"]))
            ls = (f"{m('crash_pct'):5.1f}/{m('arrived_pct'):5.1f}/{m('timeout_pct'):5.1f}        {min(cr):.0f}-{max(cr):.0f}".ljust(48)
                  + f"| {f(b['crash_pct']):.0f}% ({f(b['step']) / 1e6:.0f}M, arr {f(b['arrived_pct']):.0f}%)")
        else:
            ls = "no checkpoint evaluations"
        out.append(f"{r['label']:<34}{r['speeds']:<12}{r['tp']:>6g}{steps / 1e6:>9.1f}{simh:>7.0f} | {fs:<26} | {ls}")
    out.append("")
    out.append("All checkpoint evaluations (step[M]: crash/arrived/timeout %), every 5th plus the last:")
    for r in runs:
        rows = r["rows"]
        pick = [x for i, x in enumerate(rows) if i % 5 == 0 or i == len(rows) - 1]
        out.append(f"  {r['label']}: " + "  ".join(
            f"{f(x['step']) / 1e6:.0f}M:{f(x['crash_pct']):.0f}/{f(x['arrived_pct']):.0f}/{f(x['timeout_pct']):.0f}" for x in pick))
    text = "\n".join(out)
    print(text)
    (ROOT / "results_all.txt").write_text(text, encoding="utf-8")
    print(f"\nsaved {ROOT / 'results_all.txt'}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(17, 5))
        for r in runs:
            if not r["rows"]:
                continue
            x = [f(v["step"]) / 1e6 for v in r["rows"]]
            for ax, k in zip(axes, ("crash_pct", "arrived_pct", "timeout_pct")):
                ax.plot(x, [f(v[k]) for v in r["rows"]], marker="o", ms=2, lw=1, label=r["label"].replace("_f5_C15_s0", ""))
        for ax, t in zip(axes, ("Crash %", "Arrived %", "Timeout %")):
            ax.set_title(t)
            ax.set_xlabel("training steps [millions]")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=7)
        fig.suptitle("100 fixed evaluation episodes per point")
        fig.tight_layout()
        fig.savefig(ROOT / "results_curves.png", dpi=130)
        print(f"saved {ROOT / 'results_curves.png'}")
    except Exception as e:
        print(f"(no plot: {type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
