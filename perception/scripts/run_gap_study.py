"""Ideal vs realistic simulation of the camera-driven pick-and-place (steps R.2, R.3).

  python perception/scripts/run_gap_study.py                         # main profiles, detector, 40 episodes
  python perception/scripts/run_gap_study.py --profiles sweep        # joint-offset sweep 0.5 / 1 / 2 / 3 deg
  python perception/scripts/run_gap_study.py --profiles calibration  # R.3: none / teach / full at 1, 2, 3 deg
  python perception/scripts/run_gap_study.py --perception oracle     # true block poses (no detector needed)
  python perception/scripts/run_gap_study.py --summary-only          # only re-analyse existing CSVs

With --perception oracle a perfect detector replaces the trained one (every block found, its image
position exact, reported through the camera pose the cell uses): that isolates the robot's own
errors. The camera model then has no effect (no detector to disturb).

Profiles (all paired: same episodes, same joint-offset directions, same camera-noise numbers):
  ideal              clean images, exact camera pose, exact joints
  handeye            camera pose from the hand-eye calibration (= the 60/60 setup of step 4.5a)
  camera             measured webcam model (R.1): tone curve + blur + noise
  camera_notone      measured webcam model without the tone curve (the tone curve also contains the
                     printer and the paper - for MuJoCo scenes its transfer is uncertain, so the
                     study brackets it: with and without)
  joints_1deg        joint calibration error, std 1 deg per joint
  realistic          handeye + camera + joints_1deg
  realistic_notone   handeye + camera_notone + joints_1deg
  joints_<x>deg      (sweep) joint error only, x = 0.5 / 1 / 2 / 3

Calibration (R.3, --profiles calibration), per episode = after every homing:
  joints_<x>deg_teach  ordinary hand-eye calibration run with the mis-zeroed arm + rail taught
  joints_<x>deg_cal    hand-eye calibration that also estimates the pitch-joint errors, errors
                       compensated + rail taught
  realistic_cal        camera + 1 deg joint errors + the full calibration

A profile whose CSV already exists is skipped (use --force to recompute).
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from so101_perception.camera_model import CameraModel
from so101_perception.gap_study import (OraclePerception, Realism, cluster_bootstrap,
                                        load_handeye_pose, run_episode)

ROOT = Path(__file__).resolve().parents[2]
MAIN = ["ideal", "handeye", "camera", "camera_notone", "joints_1deg", "realistic", "realistic_notone"]
SWEEP = ["ideal", "joints_0.5deg", "joints_1deg", "joints_2deg", "joints_3deg"]
CALIBRATION = ["ideal", "joints_1deg", "joints_1deg_teach", "joints_1deg_cal", "joints_2deg", "joints_2deg_teach",
               "joints_2deg_cal", "joints_3deg", "joints_3deg_teach", "joints_3deg_cal", "realistic", "realistic_cal"]
ORDER = list(dict.fromkeys(MAIN + SWEEP + CALIBRATION))
STAGES = ["placed", "perception", "wrong block", "grasp", "place"]


def make_profile(name: str, camera: CameraModel | None) -> Realism:
    no_tone = camera.restricted(["blur", "noise"]) if camera else None
    fixed = {"ideal": Realism("ideal"),
             "handeye": Realism("handeye", handeye=True),
             "camera": Realism("camera", camera=camera),
             "camera_notone": Realism("camera_notone", camera=no_tone),
             "realistic": Realism("realistic", camera=camera, joint_offset_deg=1.0, handeye=True),
             "realistic_notone": Realism("realistic_notone", camera=no_tone, joint_offset_deg=1.0, handeye=True),
             "realistic_cal": Realism("realistic_cal", camera=camera, joint_offset_deg=1.0, calibration="full")}
    if name in fixed:
        if "camera" in name or "realistic" in name:
            if camera is None:
                raise SystemExit(f"profile {name} needs --camera-model")
        return fixed[name]
    if name.startswith("joints_"):
        size, _, mode = name[len("joints_"):].partition("deg")
        cal = {"": "none", "_teach": "teach", "_cal": "full"}.get(mode)
        if cal is not None:
            return Realism(name, joint_offset_deg=float(size), calibration=cal)
    raise SystemExit(f"unknown profile {name}")


def run_profile(prof: Realism, a, perception, handeye_T, out: Path):
    rows, t0 = [], time.time()
    for ep in range(a.episodes):
        ep_rows = run_episode(prof, ep, a.seed, perception, handeye_T)
        for r in ep_rows:
            r["perception_mode"] = a.perception
        rows += ep_rows
        ok = sum(r["success"] for r in rows)
        print(f"\r  {prof.name:18s} episode {ep + 1:3d}/{a.episodes}: {ok}/{len(rows)} placed "
              f"({time.time() - t0:5.0f} s)", end="", flush=True)
    print()
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read(path: Path) -> list:
    with open(path) as f:
        return list(csv.DictReader(f))


def per_episode(rows: list, key: str = "success") -> dict:
    eps = {}
    for r in rows:
        eps.setdefault(int(r["episode"]), []).append(float(r[key]))
    return {e: np.mean(v) for e, v in eps.items()}


def summary(out_dir: Path, names: list, a) -> str:
    data = {n: read(out_dir / f"{n}.csv") for n in names if (out_dir / f"{n}.csv").exists()}
    if not data:
        raise SystemExit(f"no results in {out_dir}")
    mode = {r["perception_mode"] for rows in data.values() for r in rows}
    lines = [f"# Gap study: ideal vs realistic simulation ({', '.join(sorted(mode))} perception)", "",
             "| Profile | Placed | 95 % CI | vs ideal (points) | 95 % CI | "
             + " | ".join(s for s in STAGES[1:]) + " | perception xy (median) | place across (median abs) |",
             "|---|---|---|---|---|" + "---|" * (len(STAGES) - 1) + "---|---|"]
    ideal = per_episode(data["ideal"]) if "ideal" in data else None
    results = {}
    for n, rows in data.items():
        pe = per_episode(rows)
        eps = sorted(pe)
        rate = cluster_bootstrap(np.array([pe[e] for e in eps]) * 100, seed=a.seed)
        if ideal is not None and set(eps) == set(ideal):
            diff = cluster_bootstrap(np.array([(pe[e] - ideal[e]) * 100 for e in eps]), seed=a.seed)
        else:
            diff = (np.nan, np.nan, np.nan)
        counts = {s: sum(r["stage"] == s for r in rows) for s in STAGES}
        xy = [float(r["perception_err_xy_mm"]) for r in rows if r.get("perception_err_xy_mm")]
        across = [abs(float(r["place_err_across_mm"])) for r in rows if r.get("place_err_across_mm")]
        results[n] = (rate, diff, counts, len(rows))
        lines.append(f"| `{n}` | {counts['placed']}/{len(rows)} = {rate[0]:.1f} % | {rate[1]:.1f} - {rate[2]:.1f} | "
                     f"{diff[0]:+.1f} | {diff[1]:+.1f} .. {diff[2]:+.1f} | "
                     + " | ".join(str(counts[s]) for s in STAGES[1:])
                     + f" | {np.median(xy) if xy else float('nan'):.2f} mm | "
                       f"{np.median(across) if across else float('nan'):.2f} mm |")
    lines += ["", f"Failure stages: perception = block not detected; wrong block = the chosen detection "
                  f"belongs to another block; grasp = the block never left the table; place = placed outside "
                  f"the tolerance (3 mm across, 5 mm along the rail, 5 deg).",
              f"CIs: cluster bootstrap over episodes (3 blocks each), paired with `ideal`."]
    text = "\n".join(lines)
    (out_dir / "summary.md").write_text(text + "\n")
    return text, results


def figure(path: Path, results: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, aqua, ink, ink2, grid = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e5e5e5"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink2})
    bars = [n for n in MAIN + ["joints_1deg_teach", "joints_1deg_cal", "realistic_cal"] if n in results]
    sizes = lambda suffix: sorted({float(n[7:].partition("deg")[0]) for n in results
                                   if n.startswith("joints_") and n.partition("deg")[2] == suffix})
    lines = [(suffix, label, colour) for suffix, label, colour in
             (("", "nothing done (homing only)", blue), ("_teach", "hand-eye calibration + rail taught", orange),
              ("_cal", "+ joint errors estimated and compensated", aqua)) if len(sizes(suffix)) >= 1]
    two = any(len(sizes(sfx)) > 1 for sfx, _, _ in lines)
    fig, axes = plt.subplots(1, 2 if two else 1, figsize=(13 if two else 7, 4.6),
                             gridspec_kw={"width_ratios": [1.2, 1]} if two else None)
    axes = np.atleast_1d(axes)
    a1 = axes[0]
    y = np.arange(len(bars))[::-1]
    v = np.array([results[n][0][0] for n in bars])
    lo = v - np.array([results[n][0][1] for n in bars])
    hi = np.array([results[n][0][2] for n in bars]) - v
    a1.barh(y, v, height=0.55, color=blue)
    a1.errorbar(v, y, xerr=[lo, hi], fmt="none", ecolor=ink2, elinewidth=1, capsize=2)
    for yi, vi, h in zip(y, v, hi):
        a1.text(vi + h + 1.5, yi, f"{vi:.0f} %", va="center", color=ink, fontsize=8)
    a1.set_yticks(y, bars)
    a1.set_xlim(0, 112)
    a1.set_xlabel("blocks placed on the rail [%] (95 % CI)")
    a1.set_title("Error sources (1 deg joint error) and the calibration", color=ink, fontsize=10, loc="left")
    a1.grid(axis="x", color=grid, lw=0.6)
    a1.set_axisbelow(True)
    if two:
        a2 = axes[1]
        for suffix, label, colour in lines:
            xs = sizes(suffix)
            names = [f"joints_{x:g}deg{suffix}" for x in xs]
            if "ideal" in results:
                xs, names = [0.0] + xs, ["ideal"] + names
            m = np.array([results[n][0][0] for n in names])
            a2.fill_between(xs, [results[n][0][1] for n in names], [results[n][0][2] for n in names],
                            color=colour, alpha=0.12, lw=0)
            a2.plot(xs, m, "-o", color=colour, lw=2, ms=6, label=label)
            a2.text(xs[-1] + 0.06, m[-1], f"{m[-1]:.0f} %", va="center", color=ink, fontsize=8)
        a2.set(xlabel="joint calibration error after homing, std per joint [deg]", ylabel="placed [%]",
               ylim=(0, 108))
        a2.set_title("How exact must the homing be - and what calibration buys", color=ink, fontsize=10, loc="left")
        a2.grid(color=grid, lw=0.6)
        a2.set_axisbelow(True)
        a2.legend(frameon=False, fontsize=8, loc="lower left")
    for ax in axes:
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


def main(a):
    out_dir = ROOT / (a.out or f"experiments/gap_study_{a.perception}")
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {"main": MAIN, "sweep": SWEEP, "calibration": CALIBRATION,
             "all": MAIN + [n for n in SWEEP if n not in MAIN]}.get(a.profiles, a.profiles.split(","))
    if not a.summary_only:
        camera = CameraModel.load(ROOT / a.camera_model) if a.camera_model else None
        if a.perception == "oracle":
            perception = OraclePerception()
        else:
            from so101_perception.pose_estimation import BlockLocalizer
            perception = None                         # created once the camera is known
        handeye_T = load_handeye_pose(ROOT / a.handeye)
        for n in names:
            out = out_dir / f"{n}.csv"
            if out.exists() and not a.force:
                print(f"  {n:18s} exists, skipped ({out.relative_to(ROOT)})")
                continue
            prof = make_profile(n, camera)
            print(f"  {n:18s} {prof.describe()}")
            if perception is None:
                from so101_perception.pose_estimation import camera_from_mujoco
                perception = BlockLocalizer(ROOT / a.weights, None, imgsz=a.imgsz, conf=0.5)
            run_profile(prof, a, perception, handeye_T, out)
    text, results = summary(out_dir, list(dict.fromkeys(ORDER + names)), a)
    print("\n" + text)
    fig_path = ROOT / (a.figure or f"media/gap_study_{a.perception}.png")
    figure(fig_path, results)
    print(f"\nwrote {out_dir / 'summary.md'} and {fig_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--profiles", default="main", help="main, sweep, calibration, all, or a comma-separated list")
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--seed", type=int, default=1000, help="episode seeds (4.5a used 0..19)")
    p.add_argument("--perception", choices=["detector", "oracle"], default="detector")
    p.add_argument("--weights", default="outputs/yolo/blocks_obb/weights/best.pt")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--camera-model", default="perception/calibration/laptop_webcam_model.yaml")
    p.add_argument("--handeye", default="perception/calibration/handeye_sim.yaml")
    p.add_argument("--out", default=None, help="default experiments/gap_study_<perception>")
    p.add_argument("--figure", default=None, help="default media/gap_study_<perception>.png")
    p.add_argument("--force", action="store_true", help="recompute profiles whose CSV exists")
    p.add_argument("--summary-only", action="store_true")
    main(p.parse_args())
