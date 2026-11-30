"""A measured camera model: what a real camera does to an image that a renderer does not.

Forward model, in the order light goes through a camera:

    rendered RGB --tone curve--> --optics (blur)--> --noise--> --8 bit--> image

  tone curve   per channel, monotone, measured on the grey levels of the printed sheet. It covers
               everything between "designed grey value" and "camera output": the printer (ink is
               not black, mid-tones print darker - dot gain), the light, exposure and white
               balance, and the camera's gamma. A 3x3 colour matrix would need a colour chart:
               greys plus one blue do not determine it (see colour_spread), so colours that are
               not grey (the blue blocks) are left as a measured residual.
  optics       extra Gaussian blur on top of the renderer's own edge softness (focus, lens,
               demosaicing), measured as edge width real vs render.
  noise        a measured noise level function (NLF): variance as a function of the output level.
               A raw sensor has var = a + k*I (read + shot noise). A webcam outputs gamma-encoded,
               denoised values, so the measured curve has a different shape - it is stored as a
               curve, not forced into a formula. The noise is correlated: horizontally and
               vertically by different amounts (YUY2 shares the colour of two neighbouring pixels)
               and between R, G and B (they are computed from the same Y, U, V).

Estimators: burst_stats + noise_level_function (photon-transfer style, from a burst of a static
scene), noise_correlation, edge_blur_sigma, fit_tone_curve; identify() pools several bursts.
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import curve_fit
from scipy.special import erf

LEVELS = np.arange(4.0, 256.0, 8.0)          # where the noise level function is stored [DN]


def _identity_tone():
    return [[0.0, 255.0] for _ in range(3)]


# --------------------------------------------------------------------------------- the model
@dataclass
class CameraModel:
    name: str = "ideal"
    tone_in: list = field(default_factory=_identity_tone)   # per channel: rendered levels (knots)
    tone_out: list = field(default_factory=_identity_tone)  # per channel: camera output at the knots
    blur_px: float = 0.0
    noise_levels: np.ndarray = field(default_factory=lambda: np.zeros(0))  # output level [DN]
    noise_var: np.ndarray = field(default_factory=lambda: np.zeros((3, 0)))  # variance [DN^2]
    noise_corr_x: float = 0.0       # spatial noise correlation, as Gaussian sigma [px]
    noise_corr_y: float = 0.0
    noise_corr_rgb: float = 0.0     # correlation of the noise between colour channels

    @classmethod
    def poisson_gaussian(cls, a, k, **kw) -> "CameraModel":
        """A raw-sensor-like model: var = a + k * I per channel (for tests and comparison)."""
        a, k = np.broadcast_to(a, 3), np.broadcast_to(k, 3)
        return cls(noise_levels=LEVELS.copy(), noise_var=np.array([a[c] + k[c] * LEVELS for c in range(3)]), **kw)

    PARTS = ("tone", "blur", "noise")

    def restricted(self, parts) -> "CameraModel":
        """The same camera with only some parts switched on (for ablation studies):
        'tone' = tone curve, 'blur' = extra blur, 'noise' = noise level function + correlation."""
        parts = set(parts)
        unknown = parts - set(self.PARTS)
        if unknown:
            raise ValueError(f"unknown model parts {sorted(unknown)}, choose from {self.PARTS}")
        m = CameraModel(f"{self.name}[{'+'.join(p for p in self.PARTS if p in parts) or 'none'}]")
        if "tone" in parts:
            m.tone_in, m.tone_out = self.tone_in, self.tone_out
        if "blur" in parts:
            m.blur_px = self.blur_px
        if "noise" in parts:
            m.noise_levels, m.noise_var = self.noise_levels, self.noise_var
            m.noise_corr_x, m.noise_corr_y, m.noise_corr_rgb = self.noise_corr_x, self.noise_corr_y, self.noise_corr_rgb
        return m

    def tone(self, img: np.ndarray) -> np.ndarray:
        img = np.asarray(img, np.float64)
        return np.stack([np.interp(img[..., c], self.tone_in[c], self.tone_out[c]) for c in range(3)], axis=-1)

    def variance(self, img: np.ndarray) -> np.ndarray:
        """Noise variance per pixel and channel at the given output levels."""
        if self.noise_levels.size == 0:
            return np.zeros_like(img, dtype=np.float64)
        return np.stack([np.interp(img[..., c], self.noise_levels, self.noise_var[c]) for c in range(3)], axis=-1)

    def noise_std(self, level: float) -> np.ndarray:
        return np.sqrt(self.variance(np.full((1, 1, 3), float(level)))[0, 0])

    def apply(self, rgb: np.ndarray, rng: np.random.Generator, tone: bool = True) -> np.ndarray:
        """Turn a clean rendered RGB image (0-255) into what this camera delivers (uint8)."""
        img = self.tone(rgb) if tone else np.asarray(rgb, np.float64)
        img = np.clip(img, 0, 255)                           # the sensor saturates
        if self.blur_px > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.blur_px)
        var = self.variance(img)
        if np.any(var > 0):
            n = correlated_noise(img.shape, self.noise_corr_x, self.noise_corr_y, self.noise_corr_rgb, rng)
            img = img + n * np.sqrt(var)
        return np.clip(np.round(img), 0, 255).astype(np.uint8)

    def to_dict(self) -> dict:
        r = lambda x, d: np.round(np.asarray(x, float), d).tolist()
        return {"name": self.name,
                "tone_in": [r(t, 2) for t in self.tone_in], "tone_out": [r(t, 2) for t in self.tone_out],
                "blur_px": round(float(self.blur_px), 4),
                "noise_levels": r(self.noise_levels, 2), "noise_var": r(self.noise_var, 4),
                "noise_corr_x": round(float(self.noise_corr_x), 4),
                "noise_corr_y": round(float(self.noise_corr_y), 4),
                "noise_corr_rgb": round(float(self.noise_corr_rgb), 4)}

    @classmethod
    def from_dict(cls, d: dict) -> "CameraModel":
        return cls(name=d.get("name", "camera"), tone_in=d["tone_in"], tone_out=d["tone_out"],
                   blur_px=float(d["blur_px"]), noise_levels=np.array(d["noise_levels"], float),
                   noise_var=np.array(d["noise_var"], float).reshape(3, -1),
                   noise_corr_x=float(d["noise_corr_x"]), noise_corr_y=float(d["noise_corr_y"]),
                   noise_corr_rgb=float(d["noise_corr_rgb"]))

    def save(self, path: Path, report: dict | None = None):
        out = {"camera_model": self.to_dict()}
        if report:
            out["measurement"] = report
        Path(path).write_text(yaml.safe_dump(out, sort_keys=False))

    @classmethod
    def load(cls, path: Path) -> "CameraModel":
        return cls.from_dict(yaml.safe_load(Path(path).read_text())["camera_model"])


# --------------------------------------------------------------------------------- correlated noise
def _kernel(sigma: float) -> np.ndarray:
    """The 1-D Gaussian kernel cv2.GaussianBlur uses for float images (sigma 0 = no blur)."""
    if sigma <= 0:
        return np.ones(1)
    ksize = int(round(sigma * 4 * 2 + 1)) | 1
    return cv2.getGaussianKernel(ksize, sigma, cv2.CV_64F).ravel()


def correlated_noise(shape, corr_x: float, corr_y: float, corr_rgb: float, rng) -> np.ndarray:
    """Unit-variance Gaussian noise. corr_x / corr_y: spatial correlation like a Gaussian blur of
    that sigma along x / y; corr_rgb: correlation between the channels of one pixel."""
    n = rng.standard_normal(shape)
    if len(shape) == 3 and corr_rgb > 0:            # shared part + independent part per channel
        n = np.sqrt(corr_rgb) * rng.standard_normal(shape[:2] + (1,)) + np.sqrt(1 - corr_rgb) * n
    if corr_x > 0 or corr_y > 0:
        kx, ky = _kernel(corr_x), _kernel(corr_y)
        n = cv2.sepFilter2D(n, -1, kx, ky, borderType=cv2.BORDER_REFLECT)
        n /= np.sqrt(np.sum(kx ** 2) * np.sum(ky ** 2))   # a filter scales the variance by sum k^2
    return n


def lag1_correlation(sigma: float) -> float:
    """Correlation of adjacent pixels after a Gaussian blur of sigma (along that axis)."""
    k = _kernel(sigma)
    return float(np.sum(k[:-1] * k[1:]) / np.sum(k ** 2)) if len(k) > 1 else 0.0


def corr_px_from_lag1(rho: float) -> float:
    """Inverse of lag1_correlation by bisection (rho <= ~0.01 means white noise)."""
    if rho <= 0.01:
        return 0.0
    lo, hi = 0.05, 8.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if lag1_correlation(mid) < rho else (lo, mid)
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------------- burst statistics
def flat_mask(rgb_mean: np.ndarray, max_grad: float = 1.5, erode_px: int = 3) -> np.ndarray:
    """Pixels in smooth regions: there the temporal variance is noise, not edge jitter."""
    g = cv2.cvtColor(np.clip(rgb_mean, 0, 255).astype(np.float32), cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8
    m = (grad < max_grad).astype(np.uint8)
    if erode_px:
        m = cv2.erode(m, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8))
    return m.astype(bool)


def normalise_exposure(frames: np.ndarray, mask: np.ndarray):
    """Remove frame-to-frame brightness changes (auto exposure, flicker) before measuring noise.
    Returns (corrected frames as float32, relative gain per frame)."""
    f = frames.astype(np.float32)                           # float32: a 30-frame HD burst is 330 MB
    ref = f.mean(axis=0)[mask].mean(axis=-1)
    gains = np.array([np.median(fr[mask].mean(axis=-1) / np.maximum(ref, 1)) for fr in f])
    return f / gains[:, None, None, None].astype(np.float32), gains


def burst_stats(frames: np.ndarray) -> dict:
    """Per-pixel temporal mean and variance of a burst of a static scene."""
    mean0 = frames.astype(np.float32).mean(axis=0, dtype=np.float64)
    flat = flat_mask(mean0)
    f, gains = normalise_exposure(frames, flat)
    return {"mean": f.mean(axis=0, dtype=np.float64), "var": f.var(axis=0, ddof=1, dtype=np.float64),
            "clipped": (frames.max(axis=0) >= 254) | (frames.min(axis=0) <= 1),
            "flat": flat, "gains": gains, "n": len(frames),
            "drift_percent": float(100 * (gains.max() - gains.min())),
            "residual": f - f.mean(axis=0)}


def noise_level_function(stats: list, bin_width: float = 8.0, min_pixels: int = 300) -> dict:
    """Noise variance vs mean level per channel, pooled over bursts.

    Each pixel's variance from N frames scatters like sigma^2 * chi2(nu) / nu (nu = N - 1). The
    median per bin is robust against edges and vibration, but lower than the mean by
    (1 - 2 / (9 nu))^3 (Wilson-Hilferty) - that factor is divided out. Levels where +-3 sigma
    reach 0 or 255 are dropped (clipping removes exactly the large fluctuations)."""
    edges = np.arange(0, 256 + bin_width, bin_width)
    out = {"levels": [], "variances": [], "counts": [], "curve": np.zeros((3, len(LEVELS)))}
    for c in range(3):
        mu = np.concatenate([s["mean"][..., c][s["flat"] & ~s["clipped"][..., c]] for s in stats])
        v = np.concatenate([(s["var"][..., c] / (1 - 2 / (9 * (s["n"] - 1))) ** 3)
                            [s["flat"] & ~s["clipped"][..., c]] for s in stats])
        lv, vv, nn = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            b = (mu >= lo) & (mu < hi)
            if b.sum() >= min_pixels:
                lv.append(mu[b].mean())
                vv.append(np.median(v[b]))
                nn.append(int(b.sum()))
        lv, vv, nn = np.array(lv), np.array(vv), np.array(nn)
        inside = (lv + 3 * np.sqrt(vv) < 254) & (lv - 3 * np.sqrt(vv) > 1)
        lv, vv, nn = lv[inside], vv[inside], nn[inside]
        out["levels"].append(lv)
        out["variances"].append(vv)
        out["counts"].append(nn)
        # stored on a fixed grid; outside the measured range the nearest measured value is kept
        out["curve"][c] = np.interp(LEVELS, lv, vv) if len(lv) else 0.0
    return out


def noise_correlation(stats: dict) -> dict:
    """Correlation of the temporal noise: horizontal / vertical neighbours, and R-G-B channels."""
    r, m = stats["residual"], stats["flat"]
    mx, my = m[:, :-1] & m[:, 1:], m[:-1, :] & m[1:, :]
    idx = range(0, len(r), max(1, len(r) // 10))          # 10 frames are plenty

    def corr(a, b):
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    rx = np.mean([corr(r[i, :, :-1, c][mx], r[i, :, 1:, c][mx]) for i in idx for c in range(3)])
    ry = np.mean([corr(r[i, :-1, :, c][my], r[i, 1:, :, c][my]) for i in idx for c in range(3)])
    rc = np.mean([corr(r[i, ..., a][m], r[i, ..., b][m]) for i in idx for a, b in ((0, 1), (1, 2), (0, 2))])
    return {"rho_x": float(rx), "rho_y": float(ry), "rho_rgb": float(max(rc, 0.0))}


# --------------------------------------------------------------------------------- blur and tone
def _erf_edge(x, lo, hi, x0, sigma):
    return lo + (hi - lo) * 0.5 * (1 + erf((x - x0) / (np.sqrt(2) * sigma)))


def edge_blur_sigma(gray: np.ndarray, corners: np.ndarray, rows: int, cols: int,
                    min_contrast: float = 30.0) -> dict:
    """Edge width of the checkerboard: between neighbouring inner corners runs an edge between a
    black and a white square. Sample the grey profile across it (perpendicular, sub-pixel) and fit
    an error function: a Gaussian blur of sigma turns a step into erf(x / (sqrt(2) sigma))."""
    g = np.asarray(gray, np.float32)
    c = np.asarray(corners, np.float64).reshape(rows, cols, 2)
    pairs = [(c[r, j], c[r, j + 1]) for r in range(rows) for j in range(cols - 1)]
    pairs += [(c[r, j], c[r + 1, j]) for r in range(rows - 1) for j in range(cols)]
    sigmas, profiles = [], []
    for p, q in pairs:
        d = q - p
        length = np.linalg.norm(d)
        u = d / length
        n = np.array([-u[1], u[0]])                          # across the edge
        half = 0.35 * length                                 # stay inside the two squares
        t = np.arange(-half, half + 1e-9, 0.25)
        for frac in (0.35, 0.5, 0.65):                       # away from the corners
            pts = p + frac * d + t[:, None] * n
            prof = cv2.remap(g, pts[:, 0].astype(np.float32).reshape(1, -1),
                             pts[:, 1].astype(np.float32).reshape(1, -1), cv2.INTER_CUBIC).ravel()
            lo, hi = prof[: len(t) // 6].mean(), prof[-len(t) // 6:].mean()
            if abs(hi - lo) < min_contrast:
                continue
            try:
                popt, _ = curve_fit(_erf_edge, t, prof, p0=[lo, hi, 0.0, 1.0], maxfev=2000)
            except RuntimeError:
                continue
            s = abs(popt[3])
            if 0.1 < s < 6 and abs(popt[2]) < 2:
                sigmas.append(s)
                profiles.append((t, prof, popt))
    s = np.array(sigmas)
    return {"sigma": float(np.median(s)) if len(s) else float("nan"), "sigmas": s,
            "n_edges": len(s), "profiles": profiles}


def colour_spread(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Singular values of the colours (centred), relative to the largest. A 3x3 colour matrix needs
    colours in all three directions; a sheet of greys plus one blue has about [1, 0.13, 0.01]."""
    X = rgb[mask].astype(np.float64)
    X = X - X.mean(axis=0)
    s = np.linalg.svd(X[:: max(1, len(X) // 20000)], compute_uv=False)
    return s / s[0]


def _increasing(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted isotonic regression (pool adjacent violators): the closest increasing sequence."""
    blocks = [[float(yi), float(wi), 1] for yi, wi in zip(y, w)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            w_ = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / w_, w_, a[2] + b[2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[v] * n for v, _, n in blocks])


def fit_tone_curve(pairs: list, grey_tol: float = 12.0, min_pixels: int = 200) -> dict:
    """Per channel: camera output as a monotone function of the rendered level.

    pairs: list of (render, real, mask) from one or more bursts. Only grey rendered pixels are
    used (channels within grey_tol): on a grey the three channels are independent measurements of
    the same curve. Each distinct rendered level gives one knot = median real value."""
    tone_in, tone_out, counts = [], [], []
    for c in range(3):
        xs, ys = [], []
        for render, real, mask in pairs:
            r = render.astype(np.float64)
            grey = mask & (r.max(axis=-1) - r.min(axis=-1) <= grey_tol)
            xs.append(np.round(r[..., c][grey]))
            ys.append(real[..., c][grey])
        x, y = np.concatenate(xs), np.concatenate(ys)
        knots, outs, ns = [], [], []
        for level in np.unique(x):
            sel = x == level
            if sel.sum() >= min_pixels:
                knots.append(level)
                outs.append(np.median(y[sel]))
                ns.append(int(sel.sum()))
        if len(knots) < 2:
            knots, outs, ns = [0.0, 255.0], [0.0, 255.0], [0, 0]
        tone_in.append(np.array(knots))
        tone_out.append(_increasing(np.array(outs), np.array(ns, float)))
        counts.append(ns)
    return {"tone_in": tone_in, "tone_out": tone_out, "counts": counts}


# --------------------------------------------------------------------------------- identification
def check_burst(stats: dict, edges_real: dict, max_drift_percent: float = 5.0, min_edges: int = 20) -> str:
    """Empty string if the burst can be used, otherwise the reason."""
    if stats["drift_percent"] > max_drift_percent:
        return f"brightness changed by {stats['drift_percent']:.0f} % during the burst (exposure not stable)"
    if edges_real["n_edges"] < min_edges:
        return f"only {edges_real['n_edges']} checkerboard edges measurable (too dark, blurred or clipped)"
    if stats["flat"].mean() < 0.05:
        return "almost no flat image area"
    return ""


def identify(captures: list, rows: int, cols: int, name: str = "camera") -> tuple:
    """Measure a CameraModel from one or more bursts of the printed sheet.

    captures: list of dicts with frames (N, H, W, 3 RGB), render (clean rendering of the same view),
    sheet_mask (pixels where the rendering is meaningful), corners (checkerboard, rows x cols).
    Noise and tone are pooled over all bursts; blur and correlation are averaged, and their
    spread over the bursts is reported as the measurement uncertainty.
    Returns (CameraModel, report, details)."""
    per = []
    for cap in captures:
        st = burst_stats(cap["frames"])
        gray_real = cv2.cvtColor(st["mean"].astype(np.float32), cv2.COLOR_RGB2GRAY)
        gray_render = cv2.cvtColor(cap["render"].astype(np.float32), cv2.COLOR_RGB2GRAY)
        e_real = edge_blur_sigma(gray_real, cap["corners"], rows, cols)
        e_render = edge_blur_sigma(gray_render, cap["corners"], rows, cols)
        corr = noise_correlation(st)
        del st["residual"]                                   # 330 MB per burst, no longer needed
        per.append({"stats": st, "edge_real": e_real, "edge_render": e_render,
                    "blur": float(np.sqrt(max(e_real["sigma"] ** 2 - e_render["sigma"] ** 2, 0.0))),
                    "corr": corr,
                    "colour_mask": cap["sheet_mask"] & st["flat"] & flat_mask(cap["render"].astype(np.float64)),
                    "problem": check_burst(st, e_real)})
    bad = [i for i, p in enumerate(per) if p["problem"]]
    if len(bad) == len(per):
        raise ValueError("no usable burst: " + "; ".join(p["problem"] for p in per))
    use = [i for i in range(len(per)) if i not in bad]

    nlf = noise_level_function([per[i]["stats"] for i in use])
    tone = fit_tone_curve([(captures[i]["render"], per[i]["stats"]["mean"], per[i]["colour_mask"]) for i in use])
    blur = np.array([per[i]["blur"] for i in use])
    rho = {k: np.array([per[i]["corr"][k] for i in use]) for k in ("rho_x", "rho_y", "rho_rgb")}
    model = CameraModel(name=name, tone_in=tone["tone_in"], tone_out=tone["tone_out"],
                        blur_px=float(blur.mean()), noise_levels=LEVELS.copy(), noise_var=nlf["curve"],
                        noise_corr_x=corr_px_from_lag1(rho["rho_x"].mean()),
                        noise_corr_y=corr_px_from_lag1(rho["rho_y"].mean()),
                        noise_corr_rgb=float(rho["rho_rgb"].mean()))
    sd = lambda x: round(float(x.std(ddof=1)), 4) if len(x) > 1 else 0.0
    report = {
        "bursts_used": len(use), "bursts_rejected": {i: per[i]["problem"] for i in bad},
        "blur_px_per_burst": np.round(blur, 3).tolist(), "blur_px_spread": sd(blur),
        "neighbour_correlation_x_per_burst": np.round(rho["rho_x"], 3).tolist(),
        "neighbour_correlation_y_per_burst": np.round(rho["rho_y"], 3).tolist(),
        "channel_correlation_per_burst": np.round(rho["rho_rgb"], 3).tolist(),
        "exposure_drift_percent_per_burst": [round(per[i]["stats"]["drift_percent"], 3) for i in use],
        "noise_std_at_dn": {int(l): np.round(model.noise_std(l), 2).tolist() for l in (60, 128, 200)},
        "measured_level_range_dn": [[round(float(lv.min()), 1), round(float(lv.max()), 1)] if len(lv) else []
                                    for lv in nlf["levels"]],
    }
    details = {"per": per, "use": use, "nlf": nlf, "tone": tone}
    return model, report, details
