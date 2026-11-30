"""Figures for the report from committed CSVs (no GPU, no answer files; runs on a laptop).

Reads results/main_<method>.csv (scripts/eval_all.py) and, if present, results/comparison.csv
(scripts/compare_methods.py). Methods without a main CSV are left out, so it can run before
every method is done.

  figures/learning_forgetting.png  x = GSM8K change, y = MMLU change, both vs the method's own
      untrained baseline (QLoRA: 4-bit, others: bf16), in points. Line = seed 0 through its
      checkpoints, starting at the baseline (0, 0); filled marker with error bars = the 3-seed
      pooled final result with its paired 95% CI (from comparison.csv).
  figures/accuracy_by_step.png     GSM8K and MMLU accuracy per checkpoint (seed 0), with the
      untrained bf16 and 4-bit levels as dashed lines, so QLoRA's absolute level stays visible.

Usage (Mac venv, repo root):  python scripts/plot_results.py
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from team11 import formatting  # noqa: E402

# Fixed per method, never by order of appearance. Validated as a 3-hue set for scatter use
# (all pairs, incl. colour-blind simulation); shapes and direct labels carry identity as well.
STYLE = {
    "full": {"color": "#257de0", "marker": "o", "label": "Full FT"},
    "lora": {"color": "#f47230", "marker": "s", "label": "LoRA"},
    "qlora": {"color": "#00b894", "marker": "^", "label": "QLoRA"},
}
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)


def curve(rows):
    """Baseline (step 0) + seed-0 checkpoints, in step order."""
    pts = [r for r in rows if r["seed"] in ("", "0")]
    return sorted(pts, key=lambda r: int(r["step"]))


def learning_forgetting(main, pooled, out):
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.axhline(0, color=INK_2, linewidth=1, linestyle="--")
    ax.axvline(0, color=INK_2, linewidth=1, linestyle="--")
    for method, rows in main.items():
        s, pts = STYLE[method], curve(rows)
        x = [float(r["gsm8k_change"]) for r in pts]
        y = [float(r["mmlu_change"]) for r in pts]
        ax.plot(x, y, color=s["color"], linewidth=2, marker=s["marker"], markersize=6,
                markerfacecolor="white", markeredgewidth=1.5, zorder=2)
        for r, xi, yi in zip(pts, x, y):  # step labels only at the first and last checkpoint
            if r is pts[1] or r is pts[-1]:
                ax.annotate(f"step {r['step']}", (xi, yi), xytext=(-7, -4) if r is pts[1] else (7, -4),
                            textcoords="offset points", ha="right" if r is pts[1] else "left",
                            fontsize=8, color=INK_2)
        p = pooled.get(method)
        if p:  # pooled final result with 95% CIs on both axes
            g, m = p["gsm8k"], p["mmlu"]
            gx, my = float(g["change_vs_own_baseline"]), float(m["change_vs_own_baseline"])
            ax.errorbar(gx, my,
                        xerr=[[gx - float(g["change_vs_own_baseline_lo"])], [float(g["change_vs_own_baseline_hi"]) - gx]],
                        yerr=[[my - float(m["change_vs_own_baseline_lo"])], [float(m["change_vs_own_baseline_hi"]) - my]],
                        fmt=s["marker"], color=s["color"], markersize=9, markeredgecolor="white",
                        markeredgewidth=1.5, elinewidth=1.5, capsize=3, zorder=3)
        lx, ly = (gx, my) if p else (x[-1], y[-1])
        base = "4-bit" if method == "qlora" else "bf16"
        ax.annotate(f"{s['label']} (vs untrained {base})", (lx, ly), xytext=(-8, 8), ha="right",
                    textcoords="offset points", fontsize=9, color=INK, fontweight="bold")
    ax.set_xlabel("GSM8K change (points)  →  learned more", color=INK, fontsize=10)
    ax.set_ylabel("MMLU change (points)  ↓  forgot more", color=INK, fontsize=10)
    ax.set_title("Learning vs forgetting during one epoch (GSM8K test, MMLU 5-shot)",
                 color=INK, fontsize=11, loc="left")
    note = ("Line: seed 0 at steps 87–435, from the untrained model at (0, 0).  "
            "Filled marker: 3 seeds pooled, 95% CI." if pooled else
            "Line: seed 0 at steps 87–435, from the untrained model at (0, 0).")
    fig.text(0.01, 0.01, note, fontsize=8, color=INK_2)
    ax.margins(x=0.08, y=0.1)
    style_axes(ax)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def accuracy_by_step(main, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True)
    baselines = {}  # untrained levels, from each method's baseline row
    for rows in main.values():
        for r in rows:
            if r["model"].startswith("base-"):
                baselines[r["model"]] = r
    for ax, ev, title in zip(axes, ["gsm8k", "mmlu"], ["GSM8K test accuracy (%)", "MMLU accuracy (%)"]):
        for name, r in sorted(baselines.items()):
            level = float(r[ev])
            ax.axhline(level, color=INK_2, linewidth=1, linestyle="--")
            ax.annotate(f"untrained {name[5:].replace('4bit', '4-bit')}", (435, level), xytext=(0, 3), textcoords="offset points",
                        ha="right", fontsize=8, color=INK_2)
        for method, rows in main.items():
            s = STYLE[method]
            pts = [r for r in curve(rows) if not r["model"].startswith("base-")]
            ax.plot([int(r["step"]) for r in pts], [float(r[ev]) for r in pts], color=s["color"],
                    linewidth=2, marker=s["marker"], markersize=6, label=s["label"])
            ax.annotate(s["label"], (int(pts[-1]["step"]), float(pts[-1][ev])), xytext=(6, -3),
                        textcoords="offset points", fontsize=9, color=INK, fontweight="bold")
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("optimizer update (seed 0)", color=INK, fontsize=9)
        ax.set_xticks([87, 174, 261, 348, 435])
        ax.set_xlim(60, 500)
        style_axes(ax)
    if len(main) >= 2:  # one method: the direct label is enough
        axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    root = formatting.find_repo_root()
    main_rows = {m: read_csv(root / "results" / f"main_{m}.csv")
                 for m in STYLE if (root / "results" / f"main_{m}.csv").exists()}
    if not main_rows:
        raise SystemExit("no results/main_<method>.csv yet: run scripts/eval_all.py first")
    pooled = {}
    comp = root / "results" / "comparison.csv"
    if comp.exists():
        for r in read_csv(comp):
            if r["kind"] == "method" and r["a"] in main_rows and r.get("change_vs_own_baseline"):
                pooled.setdefault(r["a"], {})[r["eval"]] = r
        pooled = {m: p for m, p in pooled.items() if len(p) == 2}
    out = root / "figures"
    out.mkdir(exist_ok=True)
    learning_forgetting(main_rows, pooled, out / "learning_forgetting.png")
    accuracy_by_step(main_rows, out / "accuracy_by_step.png")
    print(f"methods: {', '.join(main_rows)}; pooled points: {', '.join(pooled) or 'none yet'}")
    print(f"saved {out / 'learning_forgetting.png'} and {out / 'accuracy_by_step.png'}")


if __name__ == "__main__":
    main()
