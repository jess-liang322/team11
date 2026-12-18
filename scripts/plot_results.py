"""Figures for the report from committed files (no GPU, no answer files; runs on a laptop).

Reads results/main_<method>.csv (scripts/eval_all.py), results/comparison.csv
(scripts/compare_methods.py), the committed results/<eval>/<model>/test_summary.json files,
results/runs.csv and results/inference/*.json. Methods without a main CSV are left out, so it
can run before every method is done.

  figures/learning_forgetting.png  x = GSM8K change, y = MMLU change, ALL vs the untrained bf16
      model (one shared origin), in points. Each line starts at the method's own untrained model
      (QLoRA: untrained 4-bit, drawn as its own point; others: bf16 at (0, 0)); dashed to the
      first checkpoint (nothing measured in between), solid through seed 0's checkpoints.
      Filled marker with error bars = 3-seed pooled final result, paired 95% CI vs bf16.
      Why one origin: QLoRA's gain over its own 4-bit start (comparison.csv) is real, but
      plotted from (0, 0) it read as "learned more than LoRA", when it ends below LoRA on both.
  figures/accuracy_by_step.png     GSM8K accuracy, MMLU accuracy and mean GSM8K answer length per
      checkpoint (seed 0), untrained bf16 and 4-bit as dashed lines. Answer length is the
      evidence for why GSM8K drops (decisions.md, Nov 28).
  figures/cost.png                 training peak memory at 0.6B and 1.7B, training time per
      epoch (0.6B, with Spot $), batch-1 latency and batched throughput per serving mode.

Usage (Mac venv, repo root):  python scripts/plot_results.py
"""
import csv
import json
import re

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


def summary(root, ev, name):
    """Committed test summary of one model (results/<ev>/<name>/test_summary.json), or None."""
    path = root / "results" / ev / name / "test_summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def pooled_vs_bf16(rows):
    """(change, lo, hi) vs untrained bf16 from a comparison.csv method row, or None."""
    for prefix in ("change_vs_bf16", "change_vs_own_baseline"):
        if prefix == "change_vs_own_baseline" and rows["own_baseline_name"] != "base-bf16":
            continue
        if rows.get(prefix):
            return tuple(float(rows[prefix + s]) for s in ("", "_lo", "_hi"))
    return None


def learning_forgetting(root, main, pooled, out):
    bf16 = {ev: 100 * summary(root, ev, "base-bf16")["accuracy"] for ev in ("gsm8k", "mmlu")}
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.axhline(0, color=INK_2, linewidth=1, linestyle=":")
    ax.axvline(0, color=INK_2, linewidth=1, linestyle=":")
    starts = {}
    own_notes = []
    for method, rows in main.items():
        s, pts = STYLE[method], curve(rows)
        x = [float(r["gsm8k"]) - bf16["gsm8k"] for r in pts]
        y = [float(r["mmlu"]) - bf16["mmlu"] for r in pts]
        starts[pts[0]["model"]] = (x[0], y[0])
        # untrained -> first checkpoint: dashed (nothing measured in between); then solid
        ax.plot(x[:2], y[:2], color=s["color"], linewidth=1.5, linestyle="--", zorder=2)
        ax.plot(x[1:], y[1:], color=s["color"], linewidth=2, marker=s["marker"], markersize=7,
                markerfacecolor="white", markeredgewidth=1.5, zorder=2)
        p = pooled.get(method, {})
        g, m = pooled_vs_bf16(p["gsm8k"]) if p else None, pooled_vs_bf16(p["mmlu"]) if p else None
        # step label at the first checkpoint only, to its left (the curve leaves it to the right);
        # the line ends at the last checkpoint, and the note says steps run 87 to 435
        ax.annotate(f"step {pts[1]['step']}", (x[1], y[1]), xytext=(-8, -3),
                    textcoords="offset points", ha="right", fontsize=8, color=INK_2)
        if g and m:  # pooled final result, paired 95% CIs on both axes
            ax.errorbar(g[0], m[0], xerr=[[g[0] - g[1]], [g[2] - g[0]]], yerr=[[m[0] - m[1]], [m[2] - m[0]]],
                        fmt=s["marker"], color=s["color"], markersize=10, markeredgecolor="white",
                        markeredgewidth=1.5, elinewidth=1.5, capsize=3, zorder=3)
            lx, ly = g[2], m[0]  # name right of the pooled point's GSM8K error bar: clear of the curves
        else:
            lx, ly = x[-1], y[-1]
        ax.annotate(s["label"], (lx, ly), xytext=(6, -4), textcoords="offset points", ha="left",
                    fontsize=10, color=INK, fontweight="bold")
        if p and p["gsm8k"]["own_baseline_name"] != "base-bf16":  # e.g. QLoRA vs untrained 4-bit
            og, om = (float(p[ev]["change_vs_own_baseline"]) for ev in ("gsm8k", "mmlu"))
            sign = lambda v: f"{v:+.1f}".replace("-", "−")  # noqa: E731  (typographic minus)
            own_notes.append(f"{s['label']} vs its own untrained 4-bit start: GSM8K {sign(og)}, MMLU {sign(om)}")
    for name, (bx, by) in starts.items():  # untrained models as grey points
        ax.plot(bx, by, marker="D", markersize=8, color=INK_2, markeredgecolor="white", zorder=4)
        label = "untrained " + name[5:].replace("4bit", "4-bit")
        ax.annotate(label, (bx, by), xytext=(8, 4), textcoords="offset points", fontsize=9, color=INK_2)
    ax.set_xlabel("GSM8K change vs untrained bf16 (points)", color=INK, fontsize=10)
    ax.set_ylabel("MMLU change vs untrained bf16 (points)", color=INK, fontsize=10)
    ax.set_title("Learning vs forgetting during one epoch, all vs untrained bf16\n"
                 f"(untrained bf16 = GSM8K test {bf16['gsm8k']:.1f}%, MMLU 5-shot {bf16['mmlu']:.1f}%)",
                 color=INK, fontsize=11, loc="left")
    note = ["Open markers: seed 0, steps 87 to 435 along each line; "
            "dashed: untrained → first checkpoint (not measured between)."]
    if pooled:
        note.append("Filled marker: 3 seeds pooled, paired 95% CI vs untrained bf16.  " + "; ".join(own_notes))
    fig.text(0.01, 0.01, "\n".join(note), fontsize=7.5, color=INK_2)
    ax.margins(x=0.12, y=0.12)  # room for the step labels left of the leftmost checkpoint
    style_axes(ax)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def accuracy_by_step(root, main, out):
    # Third panel: mean new tokens of the GSM8K test answers, from the committed summaries.
    for rows in main.values():
        for r in rows:
            s = summary(root, "gsm8k", r["model"])
            r["length"] = s["mean_new_tokens"] if s else float("nan")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
    baselines = {}  # untrained levels, from each method's baseline row
    for rows in main.values():
        for r in rows:
            if r["model"].startswith("base-"):
                baselines[r["model"]] = r
    panels = [("gsm8k", "GSM8K test accuracy (%)"), ("mmlu", "MMLU accuracy (%)"),
              ("length", "GSM8K answer length (mean new tokens)")]
    for ax, (ev, title) in zip(axes, panels):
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
            if ev != "length":  # lengths overlap almost exactly; the legend names them instead
                ax.annotate(s["label"], (int(pts[-1]["step"]), float(pts[-1][ev])), xytext=(6, -3),
                            textcoords="offset points", fontsize=9, color=INK, fontweight="bold")
        if ev == "length" and len(main) >= 2:
            ax.legend(frameon=False, fontsize=9, loc="center right")
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("optimizer update (seed 0)", color=INK, fontsize=9)
        ax.set_xticks([87, 174, 261, 348, 435])
        ax.set_xlim(60, 500)
        style_axes(ax)
    # no legend in the first two panels: each line is named at its end (a legend there sat on the
    # untrained 4-bit line); the length panel, whose lines overlap, has its own legend
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def chosen_lr(rows):
    """The LR of a method's main runs, read from its checkpoint names (e.g. lora_lr0.0002_s0-step87)."""
    for r in rows:
        hit = re.search(r"_lr([0-9.e-]+)_s\d", r["model"])
        if hit:
            return float(hit.group(1))
    return None


def bar_labels(ax, bars, texts):
    for b, t in zip(bars, texts):
        # va="bottom": a multi-line label sits wholly above the bar (baseline anchoring sank it in)
        ax.annotate(t, (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8, color=INK)


EPOCH_UPDATES = 435  # one epoch: 6,973 examples at batch 16, the same for every method


def cost(root, main, out):
    runs = read_csv(root / "results" / "runs.csv")
    methods = list(STYLE)  # fixed order and colours; methods without data say "pending"
    # Training at 0.6B: the latest one-epoch row (435 updates) per seed at the chosen LR (= the
    # evaluated checkpoints). Follow-up runs with the same method, LR and seed but other training
    # data (e.g. self-distillation, 264 or 364 updates) must not stand in for the main runs.
    def main_run(r, m, lr):
        return (r["kind"] == "train" and r["method"] == m and r["model"] == "Qwen3-0.6B" and lr
                and r["lr"] and abs(float(r["lr"]) - lr) < 1e-12 and r["updates"] == str(EPOCH_UPDATES))

    train = {}
    for m in methods:
        lr = chosen_lr(main.get(m, []))
        latest = {}
        for r in runs:
            if main_run(r, m, lr):
                latest[r["seed"]] = r
        if latest:
            rows = list(latest.values())
            mean = lambda k: sum(float(r[k]) for r in rows) / len(rows)  # noqa: E731
            members = sorted({r["member"] for r in rows})
            # same method + LR on another member's VM, not plotted: a check on VM-to-VM timing
            other = [float(r["seconds"]) / 60 for r in runs if main_run(r, m, lr) and r["member"] not in members]
            train[m] = {"gb": mean("peak_gpu_gb"), "min": mean("seconds") / 60, "usd": mean("usd"),
                        "members": members, "other_min": other,
                        "provisioning": "/".join(sorted({r["provisioning"] for r in rows})),
                        "usd_per_hour": mean("usd_per_hour")}
    big = {r["run_id"]: r for r in runs if r["kind"] == "memory"}  # Qwen3-1.7B memory-only runs
    infer = {k: json.loads((root / "results" / "inference" / f"{k}.json").read_text())
             for k in ("bf16", "lora", "qlora") if (root / "results" / "inference" / f"{k}.json").exists()}

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), gridspec_kw={"width_ratios": [1.6, 1, 1, 1]})
    # (a) peak training memory, grouped by model size
    ax = axes[0]
    card = 24  # NVIDIA L4 nominal memory
    ax.axhline(card, color=INK_2, linewidth=1, linestyle="--")
    ax.annotate(f"L4 card: {card} GB", (0.99, card), xycoords=ax.get_yaxis_transform(), xytext=(0, 3),
                textcoords="offset points", ha="right", fontsize=8, color=INK_2)
    w = 0.26
    for i, m in enumerate(methods):
        s = STYLE[m]
        r06 = train.get(m)
        r17 = big.get(f"memory-{m}-1.7b")
        oom17 = bool(r17) and r17["result"] == "OOM"
        # OOM: runs.csv stores ">X" = allocated when it ran out; the bar stops there, hatched
        for j, (val, text) in enumerate([
                (r06["gb"] if r06 else 0, f"{r06['gb']:.1f}" if r06 else "pending"),
                (float(r17["peak_gpu_gb"].lstrip(">")) if r17 else 0,
                 "OOM" if oom17 else f"{float(r17['peak_gpu_gb']):.1f}" if r17 else "")]):
            oom = text == "OOM"
            b = ax.bar(j + (i - 1) * w, val, w * 0.92, color="white" if oom else s["color"],
                       edgecolor=s["color"], hatch="///" if oom else None, linewidth=1.2,
                       label=s["label"] if j == 0 else None)
            if oom:  # label inside the hatched bar, clear of the 24 GB line
                ax.annotate("OOM", (b[0].get_x() + b[0].get_width() / 2, val / 2), ha="center", va="center",
                            fontsize=9, fontweight="bold", color=INK,
                            bbox={"boxstyle": "square,pad=0.2", "fc": "white", "ec": "none"})
            else:
                bar_labels(ax, b, [text])
    full17, bf = big.get("memory-full-1.7b"), big.get("memory-full-bf16-1.7b")
    if full17 and full17["result"] == "OOM":
        text = (f"Full FT, our recipe (fp32\nmaster weights): out of\nmemory with "
                f"{full17['peak_gpu_gb'].lstrip('>')} GB allocated")
        if bf:
            text += f".\nPure bf16 (not our recipe):\n{float(bf['peak_gpu_gb']):.1f} GB"
        ax.annotate(text, (1 - w / 2 + 0.06, 10), ha="left", fontsize=7, color=INK_2)
    ax.set_xticks([0, 1], ["Qwen3-0.6B\n(main runs)", "Qwen3-1.7B\n(memory-only, 20 updates)"])
    ax.set_title("Training peak GPU memory (GB)", color=INK, fontsize=10, loc="left")
    # between the two groups, under the 24 GB line: stays clear once full FT at 0.6B (~14 GB) lands
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.36, 0.86))
    # (b) training time per epoch at 0.6B, with dollars on Spot
    ax = axes[1]
    for i, m in enumerate(methods):
        t = train.get(m)
        b = ax.bar(i, t["min"] if t else 0, 0.6, color=STYLE[m]["color"])
        # $ as actually paid; a method not trained on Spot says so (its Spot equivalent is in the note)
        bar_labels(ax, b, [f"{t['min']:.1f} min\n${t['usd']:.3f}" + ("" if t["provisioning"] == "spot"
                                                                     else f"\n({t['provisioning']})")
                           if t else "pending"])
    ax.set_xticks(range(len(methods)), [STYLE[m]["label"] for m in methods])
    ax.set_title("Training time, 1 epoch at 0.6B (min)", color=INK, fontsize=10, loc="left")
    # (c, d) inference per serving mode: one series, so one neutral colour; names on the axis
    # short lines, so neighbouring tick labels don't run together
    serve_names = {"bf16": "bf16\n(full FT,\nmerged\nLoRA)", "lora": "bf16 +\nLoRA\nadapter\n(unmerged)",
                   "qlora": "4-bit +\nadapter\n(QLoRA)"}
    keys = list(infer)
    for ax, key, title, fmt in [
            (axes[2], "latency_ms_per_token", "Batch-1 latency (ms per token)", "{:.0f}"),
            (axes[3], "throughput_tokens_per_s", "Throughput, batch 128 (tokens/s)", "{:.0f}")]:
        b = ax.bar(range(len(keys)), [infer[k][key] for k in keys], 0.6, color="#8a8a8a")
        texts = [fmt.format(infer[k][key]) for k in keys]
        if key == "throughput_tokens_per_s":
            texts = [f"{t}\n${infer[k]['usd_per_million_tokens']['spot']:.3f}/1M" for t, k in zip(texts, keys)]
        bar_labels(ax, b, texts)
        ax.set_xticks(range(len(keys)), [serve_names[k] for k in keys], fontsize=8)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    for ax in axes:
        style_axes(ax)
        ax.margins(y=0.18)
        ax.grid(False, axis="x")
    vms = []
    for m, t in train.items():
        part = f"{STYLE[m]['label']}: {'/'.join(t['members'])}'s VM"
        if t["other_min"]:
            part += " (same run on another VM: " + ", ".join(f"{v:.1f}" for v in t["other_min"]) + " min)"
        vms.append(part)
    spot = next((t["usd_per_hour"] for t in train.values() if t["provisioning"] == "spot"), None)
    rates = f"Spot ${spot:.2f}/h" if spot else "see runs.csv"
    for m, t in train.items():  # cost as paid, plus what the same minutes cost at Spot, so methods compare
        if t["provisioning"] != "spot":
            rates += (f" ({STYLE[m]['label']}: {t['provisioning']} ${t['usd_per_hour']:.2f}/h"
                      + (f"; ${t['min'] / 60 * spot:.3f} at Spot" if spot else "") + ")")
    fig.text(0.01, 0.01,
             f"Memory and time: mean over the evaluated seeds (results/runs.csv), NVIDIA L4, {rates}; time = "
             "training loop only (loading and saving excluded).\nSame GPU type and requirements-gpu.txt on every VM; "
             + "; ".join(vms) + ".\nInference: 128 new tokens, median of repeats (results/inference/); trained values don't "
             "change speed, so one run per serving mode. $/1M tokens assumes the GPU is kept fully busy "
             "(no idle time).", fontsize=7.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


TEACHER_UPDATES = 364  # one epoch of the 5,825 Qwen3-1.7B answers (and of the matched-question control)


def accuracy_memory(root, main, out):
    """GSM8K test accuracy vs peak training memory, original (hollow) vs teacher (filled) solutions.

    One point per method and training-solution source: mean over seeds 0-2 of the final checkpoint's
    GSM8K accuracy (equal to the per-question pooled accuracy, same 1,319 questions), error bar =
    seed range. Memory = mean peak training memory of those runs (results/runs.csv). Teacher runs are
    the 364-update runs on data/distill_1.7b; the matched-question control (data/subset_refs_1.7b,
    same update count) is excluded. A method without all three teacher seeds is left out.
    """
    runs = read_csv(root / "results" / "runs.csv")
    base = {b: 100 * summary(root, "gsm8k", f"base-{b}")["accuracy"] for b in ("bf16", "4bit")}

    def train_memory(m, lr, updates):
        """Mean peak memory over seeds 0-2 (latest row per seed), control runs excluded."""
        latest = {}
        for r in runs:
            if (r["kind"] == "train" and r["method"] == m and r["model"] == "Qwen3-0.6B" and r["lr"]
                    and abs(float(r["lr"]) - lr) < 1e-12 and r["updates"] == str(updates)
                    and r["seed"] in ("0", "1", "2") and "subset_refs" not in r["notes"]):
                latest[r["seed"]] = float(r["peak_gpu_gb"])
        return sum(latest.values()) / len(latest) if len(latest) == 3 else None

    points = {}
    for m, rows in main.items():
        lr = chosen_lr(rows)
        orig = [float(r["gsm8k"]) for r in rows if r["seed"] in ("0", "1", "2") and r["step"] == str(EPOCH_UPDATES)]
        teach = [summary(root, "gsm8k", f"distill1.7b-{m}_lr{lr:g}_s{s}-step{TEACHER_UPDATES}") for s in range(3)]
        if len(orig) != 3 or None in teach:
            continue
        teach = [100 * s["accuracy"] for s in teach]
        mem = {"orig": train_memory(m, lr, EPOCH_UPDATES), "teach": train_memory(m, lr, TEACHER_UPDATES)}
        if None in mem.values():
            continue
        points[m] = {"orig": (mem["orig"], orig), "teach": (mem["teach"], teach)}
    if not points:
        print("accuracy_memory: no method has all three teacher seeds yet; figure skipped")
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    style_axes(ax)
    for b, label in (("bf16", "Untrained bf16"), ("4bit", "Untrained 4-bit")):
        ax.axhline(base[b], color=INK_2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        # mid-chart: clear of the arrows (x of about 4-5 GB and 14 GB)
        ax.annotate(f"{label} {base[b]:.1f}%", (9.5, base[b]), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=INK_2)
    for m, p in points.items():
        s = STYLE[m]
        xy = {}
        for kind, (mem, accs) in p.items():
            mean = sum(accs) / 3
            xy[kind] = (mem, mean)
            ax.errorbar(mem, mean, yerr=[[mean - min(accs)], [max(accs) - mean]], fmt="none",
                        ecolor=s["color"], elinewidth=1.5, capsize=3, zorder=2)
            filled = kind == "teach"
            ax.plot(mem, mean, marker=s["marker"], markersize=9, linestyle="none", zorder=3,
                    markerfacecolor=s["color"] if filled else "white", markeredgecolor=s["color"],
                    markeredgewidth=2)
        ax.annotate("", xy=xy["teach"], xytext=xy["orig"], zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=GRID_ARROW, linewidth=1.2, shrinkA=7, shrinkB=7))
        left = m == "qlora"  # LoRA's arrow runs just right of QLoRA's point
        ax.annotate(s["label"], xy["teach"], xytext=(-9 if left else 9, 0), textcoords="offset points",
                    ha="right" if left else "left", va="center", fontsize=9, color=INK)
    # legend for the fill encoding only; method identity is labelled directly at each point
    ax.plot([], [], marker="o", markersize=8, linestyle="none", markerfacecolor="white",
            markeredgecolor=INK_2, markeredgewidth=2, label="Original GSM8K solutions (435 updates)")
    ax.plot([], [], marker="o", markersize=8, linestyle="none", color=INK_2,
            label="Qwen3-1.7B (teacher) solutions (364 updates)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.6, 1.0), fontsize=8, frameon=False)
    ax.set_xlim(0, 16)
    ax.set_ylim(35, 72)
    ax.set_xlabel("Peak training memory (GB), one NVIDIA L4", color=INK, fontsize=9)
    ax.set_ylabel("GSM8K test accuracy (%)", color=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


GRID_ARROW = "#9a9a9a"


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
    learning_forgetting(root, main_rows, pooled, out / "learning_forgetting.png")
    accuracy_by_step(root, main_rows, out / "accuracy_by_step.png")
    cost(root, main_rows, out / "cost.png")
    accuracy_memory(root, main_rows, out / "accuracy_memory.pdf")
    print(f"methods: {', '.join(main_rows)}; pooled points: {', '.join(pooled) or 'none yet'}")
    print(f"saved learning_forgetting.png, accuracy_by_step.png, cost.png and accuracy_memory.pdf in {out}")


if __name__ == "__main__":
    main()
