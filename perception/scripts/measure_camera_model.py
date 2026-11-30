"""Measure the camera model (step R.1) from bursts of the printed test sheet.

  python perception/scripts/measure_camera_model.py --burst /mnt/d/so101_data/camera_burst/burst_*

  1. per burst: average -> noise-free photo; checkerboard -> camera pose of the sheet; render the
     same view without noise or blur (same intrinsics, same pose); reject unusable bursts
  2. identify(): noise level function and tone curve pooled over all bursts, blur and noise
     correlation averaged (their spread over the bursts = measurement uncertainty)
  3. check per burst: does the model applied to the clean render reproduce the real colours and
     noise in each region of the sheet?
  4. write perception/calibration/<name>_model.yaml and a figure for the README

Then test the model where it matters, on the detector:
  python perception/scripts/evaluate_sheet_test.py --dry-run 30 --camera-model perception/calibration/laptop_webcam_model.yaml
and compare with the real photos (laptop webcam: 51.5 % graspable).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from so101_perception.calibration import load_camera_info_yaml
from so101_perception.camera_model import CameraModel, colour_spread, flat_mask, identify
from so101_perception.print_sheet import (A4_H_MM, A4_W_MM, LAYOUT, SHEET_BOARD, block_corners_mm,
                                          board_px_per_mm, page_to_board, rasterize_sheet,
                                          render_sheet_view, sheet_pose)

ROOT = Path(__file__).resolve().parents[2]
PAGE_MM = np.array([[0, 0], [A4_W_MM, 0], [A4_W_MM, A4_H_MM], [0, A4_H_MM]])


def load_burst(folder: Path) -> np.ndarray:
    paths = sorted(folder.glob("frame_*.png"))
    if len(paths) < 8:
        raise SystemExit(f"{folder}: need at least 8 frames, found {len(paths)}")
    frames = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in paths]
    if len({f.shape for f in frames}) != 1:
        raise SystemExit(f"{folder}: frames have different sizes")
    return np.stack(frames)


def page_polygon_px(page_mm: np.ndarray, T, K, dist) -> np.ndarray:
    """Page millimetre points -> pixels, through the measured sheet pose."""
    pts = np.column_stack([page_to_board(page_mm), np.zeros(len(page_mm))])
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    px, _ = cv2.projectPoints(pts, rvec, T[:3, 3], K, dist)
    return px.reshape(-1, 2)


def polygon_mask(shape, poly_px, erode_px: int = 0) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(poly_px).astype(np.int32)], 1)
    if erode_px:
        m = cv2.erode(m, np.ones((2 * erode_px + 1,) * 2, np.uint8))
    return m.astype(bool)


def region_masks(shape, render, T, K, dist) -> dict:
    """Where to compare: paper, black squares, printed background, blocks by colour."""
    page = polygon_mask(shape, page_polygon_px(PAGE_MM, T, K, dist), erode_px=12)
    flat = flat_mask(render.astype(np.float64), erode_px=4)
    g = render.astype(float).mean(axis=-1)
    blocks = {}
    for b in LAYOUT:
        m = polygon_mask(shape, page_polygon_px(block_corners_mm(b), T, K, dist), erode_px=3)
        blocks[b.colour] = blocks.get(b.colour, np.zeros(shape[:2], bool)) | m
    any_block = np.any(list(blocks.values()), axis=0)
    regions = {"paper (white)": page & flat & (g > 240),
               "checkerboard black": page & flat & (g < 15),
               "printed background": page & flat & ~any_block & (np.abs(g - 0.30 * 255) < 6)}
    for colour, m in blocks.items():
        regions[f"{colour} blocks"] = m & flat
    return {k: v for k, v in regions.items() if v.sum() > 50}


def prepare(folder: Path, K, dist, size, background: str, sheet) -> dict | None:
    frames = load_burst(folder)
    h, w = frames.shape[1:3]
    if (w, h) != tuple(size):
        raise SystemExit(f"{folder.name}: {w} x {h}, calibration is {size[0]} x {size[1]}")
    mean = frames.astype(np.float32).mean(axis=0)
    found = sheet_pose(cv2.cvtColor(mean.astype(np.uint8), cv2.COLOR_RGB2GRAY), K, dist)
    if found is None:
        print(f"  {folder.name}: checkerboard not found - skipped")
        return None
    T, corners, rms = found
    render = render_sheet_view(*sheet, K, dist, T, (w, h), noise=0, blur=0)
    regions = region_masks(frames.shape[1:], render, T, K, dist)
    meta = json.loads((folder / "meta.json").read_text()) if (folder / "meta.json").exists() else {}
    info = {"distance_cm": float(np.linalg.norm(T[:3, 3]) * 100), "pose_rms_px": rms,
            "px_per_mm": board_px_per_mm(corners), "stream": meta.get("camera", {}).get("FOURCC", "?")}
    print(f"  {folder.name}: {len(frames)} frames, {info['stream']}, sheet {info['distance_cm']:.1f} cm away, "
          f"{info['px_per_mm']:.2f} px/mm, pose RMS {rms:.2f} px")
    return {"name": folder.name, "frames": frames, "render": render, "corners": corners,
            "sheet_mask": polygon_mask(frames.shape[1:], page_polygon_px(PAGE_MM, T, K, dist), erode_px=12),
            "regions": regions, "info": info}


def region_check(model: CameraModel, cap: dict, mean: np.ndarray, rng) -> dict:
    """Real vs model per region: mean colour and noise std (model applied to the clean render)."""
    sim = np.stack([model.apply(cap["render"], rng) for _ in range(len(cap["frames"]))]).astype(np.float32)
    real = cap["frames"].astype(np.float32)
    pred = model.tone(cap["render"])
    out = {}
    for name, m in cap["regions"].items():
        out[name] = {"real_rgb": np.round(mean[m].mean(axis=0), 1).tolist(),
                     "model_rgb": np.round(pred[m].mean(axis=0), 1).tolist(),
                     "colour_error": round(float(np.linalg.norm(mean[m].mean(axis=0) - pred[m].mean(axis=0))), 1),
                     "noise_real": round(float(np.sqrt(real[:, m].var(axis=0, ddof=1).mean())), 2),
                     "noise_model": round(float(np.sqrt(sim[:, m].var(axis=0, ddof=1).mean())), 2)}
    return out


def figure(path: Path, model: CameraModel, details: dict, caps: list, rng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from so101_perception.camera_model import _erf_edge
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    # 1. noise level function
    nlf = details["nlf"]
    for c, col in enumerate("rgb"):
        ax[0, 0].plot(nlf["levels"][c], nlf["variances"][c], "o", color=col, ms=4, alpha=0.7)
        ax[0, 0].plot(model.noise_levels, model.noise_var[c], "-", color=col, lw=1, label="RGB"[c])
    ax[0, 0].set(title="noise level function (all bursts pooled)", xlabel="mean level [DN]",
                 ylabel="temporal variance [DN²]")
    ax[0, 0].legend(fontsize=8)
    # 2. one edge profile, real vs render
    p0 = details["per"][details["use"][0]]
    for key, colour, label in (("edge_real", "C0", "real"), ("edge_render", "C1", "render")):
        e = p0[key]
        if e["profiles"]:
            t, prof, popt = e["profiles"][len(e["profiles"]) // 2]
            ax[0, 1].plot(t, prof, ".", color=colour, ms=3)
            ax[0, 1].plot(t, _erf_edge(t, *popt), "-", color=colour,
                          label=f"{label}: sigma {e['sigma']:.2f} px ({e['n_edges']} edges)")
    ax[0, 1].set(title=f"edge width -> extra blur {model.blur_px:.2f} px", xlabel="across the edge [px]",
                 ylabel="grey level")
    ax[0, 1].legend(fontsize=8)
    # 3. tone curve per channel + where the blue blocks land
    for c, col in enumerate("rgb"):
        ax[0, 2].plot(model.tone_in[c], model.tone_out[c], "o-", color=col, ms=4, label="RGB"[c])
    for cap in caps:
        m = cap["regions"].get("blue blocks")
        if m is not None:
            r_, real = cap["render"][m].mean(axis=0), cap["mean"][m].mean(axis=0)
            for c, col in enumerate("rgb"):
                ax[0, 2].plot(r_[c], real[c], "*", color=col, ms=11, mec="k")
    ax[0, 2].plot([0, 255], [0, 255], "k:", lw=1)
    ax[0, 2].set(title="tone curve (dots: greys; stars: blue ink)", xlabel="rendered level",
                 ylabel="camera output [DN]")
    ax[0, 2].legend(fontsize=8)
    # 4-6. crops
    cap = caps[0]
    c = np.asarray(cap["corners"]).reshape(-1, 2).mean(axis=0).astype(int)
    y0, x0 = max(c[1] - 90, 0), max(c[0] - 160, 0)
    crop = lambda im: im[y0:y0 + 180, x0:x0 + 320]
    for a_, im, title in ((ax[1, 0], cap["frames"][0], "real: one frame"),
                          (ax[1, 1], model.apply(cap["render"], rng), "model applied to the render"),
                          (ax[1, 2], cap["render"], "clean render (what the simulator gives)")):
        a_.imshow(crop(im), interpolation="nearest")
        a_.set_title(title)
        a_.axis("off")
    fig.suptitle(f"Measured camera model '{model.name}' ({len(details['use'])} bursts)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)


def main(a):
    K, dist, size = load_camera_info_yaml(ROOT / a.calib)
    sheet = rasterize_sheet(8.0, a.background)
    print("bursts:")
    caps = [c for c in (prepare(Path(b), K, dist, size, a.background, sheet) for b in a.burst) if c]
    if not caps:
        raise SystemExit("no usable burst")
    d = np.array([c["info"]["distance_cm"] for c in caps])
    if d.max() > 1.2 * d.min():
        print(f"  WARNING: distances differ ({d.min():.0f} - {d.max():.0f} cm): focus and light may differ too")
    model, report, details = identify(caps, SHEET_BOARD.rows, SHEET_BOARD.cols, name=a.name)
    for i, problem in report["bursts_rejected"].items():
        print(f"  REJECTED {caps[i]['name']}: {problem}")
    used = [caps[i] for i in details["use"]]
    for i, cap in zip(details["use"], used):
        cap["mean"] = details["per"][i]["stats"]["mean"]

    rng = np.random.default_rng(0)
    checks = {cap["name"]: region_check(model, cap, cap["mean"], rng) for cap in used}
    first = used[0]["name"]
    print(f"\nreal vs model, burst {first}:")
    print(f"  {'region':22s} {'real RGB':>17s} {'model RGB':>17s}  colour err   noise real  model [DN]")
    for name, r in checks[first].items():
        print(f"  {name:22s} {str(np.round(r['real_rgb']).astype(int)):>17s} "
              f"{str(np.round(r['model_rgb']).astype(int)):>17s}  {r['colour_error']:9.1f}   "
              f"{r['noise_real']:10.2f} {r['noise_model']:6.2f}")
    grey_regions = [n for n in checks[first] if "blue" not in n]
    print("\nall bursts (grey regions: worst colour error / mean noise ratio model/real; blue blocks: colour error):")
    for name, ch in checks.items():
        worst = max(ch[n]["colour_error"] for n in grey_regions if n in ch)
        ratio = np.mean([ch[n]["noise_model"] / max(ch[n]["noise_real"], 1e-6) for n in ch])
        blue = ch.get("blue blocks", {}).get("colour_error", float("nan"))
        print(f"  {name}: grey colour error <= {worst:5.1f} DN   noise model/real {ratio:4.2f}   blue {blue:5.1f} DN")

    spread = colour_spread(used[0]["render"].astype(float), flat_mask(used[0]["render"].astype(float)))
    report["colour_spread_of_sheet"] = np.round(spread, 4).tolist()
    report["bursts"] = {c["name"]: {k: round(float(v), 3) if isinstance(v, float) else v
                                    for k, v in c["info"].items()} for c in caps}
    report["check_by_region"] = checks
    print(f"\nmodel '{a.name}' from {report['bursts_used']} bursts:")
    print(f"  extra blur        {model.blur_px:.3f} px   (per burst {report['blur_px_per_burst']}, "
          f"spread {report['blur_px_spread']})")
    print(f"  noise std         " + ", ".join(f"{k} DN: {v}" for k, v in report["noise_std_at_dn"].items()))
    print(f"  noise correlation x {model.noise_corr_x:.2f} px, y {model.noise_corr_y:.2f} px, "
          f"between R/G/B {model.noise_corr_rgb:.2f}   (neighbour rho x {report['neighbour_correlation_x_per_burst']}, "
          f"y {report['neighbour_correlation_y_per_burst']})")
    for c in range(3):
        knots = ", ".join(f"{i:.0f}->{o:.0f}" for i, o in zip(model.tone_in[c], model.tone_out[c]))
        print(f"  tone curve {'RGB'[c]}      {knots}")
    print(f"  exposure drift    {report['exposure_drift_percent_per_burst']} %")
    out = ROOT / a.out
    model.save(out, report)
    print(f"wrote {out}")
    figure(ROOT / a.figure, model, details, used, rng)
    print(f"wrote {ROOT / a.figure}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--burst", required=True, nargs="+", help="burst folders (frame_###.png from capture_burst.py)")
    p.add_argument("--calib", default="perception/calibration/laptop_webcam.yaml")
    p.add_argument("--name", default="laptop_webcam")
    p.add_argument("--out", default="perception/calibration/laptop_webcam_model.yaml")
    p.add_argument("--figure", default="media/camera_model_laptop.png")
    p.add_argument("--background", default="dark", help="the --background the sheet was printed with")
    main(p.parse_args())
