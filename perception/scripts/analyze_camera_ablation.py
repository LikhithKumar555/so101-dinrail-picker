"""Which part of the camera model costs the detector most? (step R.1c)

  python perception/scripts/analyze_camera_ablation.py

Reads experiments/camera_ablation/parts_<parts>.csv (dry runs of evaluate_sheet_test.py with
--model-parts) and reports, per configuration, the graspable rate, and per model part:

  alone      graspable(clean) - graspable(only this part)        what the part does by itself
  left out   graspable(all but this part) - graspable(full model) what removing it would gain
  interaction of tone and noise: [TN - T - N + clean]            0 if their effects just add up

All runs show the SAME views (paired), so differences come from the camera parts only. The 12
blocks of one image share view and light and are not independent: confidence intervals come from
a cluster bootstrap that resamples whole images.
Writes experiments/camera_ablation/summary.md and media/camera_ablation.png.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from so101_perception.print_sheet import LAYOUT

ROOT = Path(__file__).resolve().parents[2]
ORDER = ["none", "tone", "blur", "noise", "blur+noise", "tone+noise", "tone+blur", "tone+blur+noise"]
LABEL = {"none": "clean render", "tone": "tone only", "blur": "blur only", "noise": "noise only",
         "blur+noise": "all but tone", "tone+noise": "all but blur", "tone+blur": "all but noise",
         "tone+blur+noise": "full model"}
PARTS = {"tone": ("tone", "blur+noise"), "noise": ("noise", "tone+blur"), "blur": ("blur", "tone+noise")}


def load(folder: Path) -> dict:
    """parts -> {(image, block): graspable}"""
    runs = {}
    for name in ORDER:
        path = folder / f"parts_{name}.csv"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        with open(path) as f:
            runs[name] = {(r["image"], int(r["block"])): r["graspable"] == "True" for r in csv.DictReader(f)}
    keys = set.intersection(*(set(r) for r in runs.values()))
    if any(len(r) != len(keys) for r in runs.values()):
        raise SystemExit("the runs do not contain the same images/blocks - not a paired comparison")
    return runs


def matrix(runs: dict):
    """(n_images, n_blocks) 0/1 array per run, same order everywhere."""
    images = sorted({k[0] for k in runs["none"]})
    blocks = sorted({k[1] for k in runs["none"]})
    return images, {n: np.array([[runs[n][(i, b)] for b in blocks] for i in images], float) for n in ORDER}


def bootstrap(stat, n_images: int, reps: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([stat(rng.integers(0, n_images, n_images)) for _ in range(reps)])


def main(a):
    runs = load(ROOT / a.dir)
    images, M = matrix(runs)
    n_img = len(images)
    rate = lambda name, idx=slice(None): 100 * M[name][idx].mean()
    ci = lambda stat: np.percentile(bootstrap(stat, n_img, a.reps, a.seed), [2.5, 97.5])

    rows = []
    for name in ORDER:
        lo, hi = ci(lambda idx, n=name: rate(n, idx))
        rows.append((name, rate(name), lo, hi))
    effects = {}
    for part, (alone, without) in PARTS.items():
        e_alone = lambda idx, p=alone: rate("none", idx) - rate(p, idx)
        e_out = lambda idx, w=without: rate(w, idx) - rate("tone+blur+noise", idx)
        effects[part] = {"alone": (e_alone(slice(None)), *ci(e_alone)),
                         "left out": (e_out(slice(None)), *ci(e_out))}
    inter = lambda idx: rate("tone+noise", idx) - rate("tone", idx) - rate("noise", idx) + rate("none", idx)
    inter_v = (inter(slice(None)), *ci(inter))
    colours = sorted({b.colour for b in LAYOUT})
    by_colour = {name: {c: 100 * M[name][:, [i for i, b in enumerate(LAYOUT) if b.colour == c]].mean()
                        for c in colours} for name in ORDER}

    lines = [f"# Camera model ablation ({n_img} views x {M['none'].shape[1]} blocks, paired)", "",
             "| Configuration | Graspable | 95 % CI | " + " | ".join(f"{c} blocks" for c in colours) + " |",
             "|---|---|---|" + "---|" * len(colours)]
    for name, r, lo, hi in rows:
        lines.append(f"| {LABEL[name]} (`{name}`) | {r:.1f} % | {lo:.1f} - {hi:.1f} | "
                     + " | ".join(f"{by_colour[name][c]:.0f} %" for c in colours) + " |")
    lines += ["", "| Part | Cost alone (points) | 95 % CI | Gain if left out (points) | 95 % CI |", "|---|---|---|---|---|"]
    for part, e in effects.items():
        lines.append(f"| {part} | {e['alone'][0]:+.1f} | {e['alone'][1]:+.1f} .. {e['alone'][2]:+.1f} | "
                     f"{e['left out'][0]:+.1f} | {e['left out'][1]:+.1f} .. {e['left out'][2]:+.1f} |")
    lines += ["", f"Interaction tone x noise (TN - T - N + clean): {inter_v[0]:+.1f} points "
                  f"(95 % CI {inter_v[1]:+.1f} .. {inter_v[2]:+.1f}); negative = together worse than the sum.",
              "", f"CIs: cluster bootstrap over the {n_img} views ({a.reps} resamples)."]
    text = "\n".join(lines)
    print(text)
    out = ROOT / a.dir / "summary.md"
    out.write_text(text + "\n")
    print(f"\nwrote {out.relative_to(ROOT)}")
    figure(ROOT / a.figure, rows, effects, a.real)
    print(f"wrote {a.figure}")


def figure(path: Path, rows, effects, real: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, ink, ink2, grid = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink2})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    # left: graspable per configuration with CI
    y = np.arange(len(rows))[::-1]
    vals = [r[1] for r in rows]
    a1.barh(y, vals, height=0.55, color=blue)
    a1.errorbar(vals, y, xerr=[[v - r[2] for v, r in zip(vals, rows)], [r[3] - v for v, r in zip(vals, rows)]],
                fmt="none", ecolor=ink2, elinewidth=1, capsize=2)
    for yi, r in zip(y, rows):
        a1.text(r[3] + 1.5, yi, f"{r[1]:.1f} %", va="center", color=ink, fontsize=8)
    a1.axvline(real, color=ink2, ls="--", lw=1)
    a1.text(real + 1, -0.95, f"real laptop photos {real:.1f} %", color=ink2, fontsize=8, va="center")
    a1.set_ylim(-1.3, len(rows) - 0.5)
    a1.set_yticks(y, [LABEL[r[0]] for r in rows])
    a1.set_xlim(0, 105)
    a1.set_xlabel("graspable blocks [%] (95 % CI)")
    a1.set_title("Dry run of the sheet test, camera model parts switched on", color=ink, fontsize=10, loc="left")
    a1.grid(axis="x", color=grid, lw=0.6)
    a1.set_axisbelow(True)
    # right: cost per part, alone vs left out
    parts = list(effects)
    x = np.arange(len(parts))
    w = 0.36
    for k, (key, colour) in enumerate((("alone", blue), ("left out", orange))):
        v = np.array([effects[p][key][0] for p in parts])
        lo = v - np.array([effects[p][key][1] for p in parts])
        hi = np.array([effects[p][key][2] for p in parts]) - v
        xs = x + (k - 0.5) * (w + 0.04)
        a2.bar(xs, v, width=w, color=colour, label={"alone": "cost alone (from the clean render)",
                                                    "left out": "gain if left out (from the full model)"}[key])
        a2.errorbar(xs, v, yerr=[lo, hi], fmt="none", ecolor=ink2, elinewidth=1, capsize=2)
        for xi, vi, h in zip(xs, v, hi):
            a2.text(xi, vi + h + 0.6, f"{vi:.1f}", ha="center", color=ink, fontsize=8)
    a2.set_xticks(x, parts)
    a2.set_ylabel("graspable [percentage points]")
    a2.set_title("What each part costs", color=ink, fontsize=10, loc="left")
    a2.axhline(0, color=ink2, lw=0.8)
    a2.grid(axis="y", color=grid, lw=0.6)
    a2.set_axisbelow(True)
    a2.legend(frameon=False, fontsize=8, loc="upper right")
    for ax in (a1, a2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="experiments/camera_ablation")
    p.add_argument("--figure", default="media/camera_ablation.png")
    p.add_argument("--real", type=float, default=51.5, help="graspable on the real photos [%]")
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
