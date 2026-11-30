"""Every estimator of the camera model must recover parameters that we put in ourselves."""
import cv2
import numpy as np
import pytest

from so101_perception.calibration import find_corners
from so101_perception.camera_model import (LEVELS, CameraModel, _increasing, burst_stats,
                                           check_burst, colour_spread, corr_px_from_lag1,
                                           correlated_noise, edge_blur_sigma, fit_tone_curve,
                                           flat_mask, identify, lag1_correlation,
                                           noise_correlation, noise_level_function)
from so101_perception.print_sheet import (SHEET_BOARD, look_at_sheet, rasterize_sheet,
                                          render_sheet_view)

K = np.array([[967.5, 0, 635.6], [0, 967.4, 368.7], [0, 0, 1.0]])
SIZE = (1280, 720)

# a webcam like the measured one: printed black at ~58, paper at ~218, mid-greys darker than a
# straight line (dot gain), and a noise curve that peaks in the dark-mid levels (gamma + denoising)
WEBCAM_TONE_IN = [[0, 76, 140, 204, 255], [0, 76, 140, 204, 255], [0, 76, 140, 194, 255]]
WEBCAM_TONE_OUT = [[58, 75, 110, 150, 218], [60, 78, 112, 150, 222], [62, 80, 108, 142, 214]]
WEBCAM_VAR = np.array([4 + 22 * np.exp(-((LEVELS - 60) / 30) ** 2) for _ in range(3)])


def webcam(**kw):
    return CameraModel("webcam", WEBCAM_TONE_IN, WEBCAM_TONE_OUT, kw.get("blur", 0.6), LEVELS.copy(),
                       WEBCAM_VAR.copy(), kw.get("cx", 1.4), kw.get("cy", 0.7), kw.get("crgb", 0.5))


@pytest.fixture(scope="module")
def sheet():
    return rasterize_sheet(8.0)


def sheet_view(sheet, distance=0.36, tilt=(8, -6, 3)):
    return render_sheet_view(*sheet, K, np.zeros(5), look_at_sheet(distance, *tilt), SIZE, noise=0, blur=0)


def gradient_scene(h=240, w=320, lo=10, hi=240):
    """Smooth horizontal ramp: every grey level, no edges."""
    return np.repeat(np.tile(np.linspace(lo, hi, w), (h, 1))[..., None], 3, axis=2)


def burst(model, scene, n, seed, gains=None):
    rng = np.random.default_rng(seed)
    gains = np.ones(n) if gains is None else gains
    return np.stack([model.apply(np.clip(scene * g, 0, 255), rng, tone=False) for g in gains])


# ------------------------------------------------------------------------------------------ model
def test_ideal_model_changes_nothing():
    img = np.random.default_rng(0).integers(0, 256, (60, 80, 3)).astype(np.uint8)
    assert np.array_equal(CameraModel().apply(img, np.random.default_rng(1)), img)


def test_tone_curve_is_piecewise_linear_per_channel():
    m = webcam()
    out = m.tone(np.array([[[0, 0, 0], [38, 38, 38], [255, 255, 255]]], float))[0]
    assert np.allclose(out[0], [58, 60, 62]) and np.allclose(out[2], [218, 222, 214])
    assert np.allclose(out[1], [(58 + 75) / 2, (60 + 78) / 2, (62 + 80) / 2])


@pytest.mark.parametrize("cx,cy", [(0.0, 0.0), (1.2, 0.5)])
def test_correlated_noise_has_unit_variance_and_the_predicted_correlation(cx, cy):
    n = correlated_noise((400, 400, 3), cx, cy, 0.4, np.random.default_rng(2))
    assert abs(n.std() - 1.0) < 0.03
    rx = np.corrcoef(n[:, :-1, 0].ravel(), n[:, 1:, 0].ravel())[0, 1]
    ry = np.corrcoef(n[:-1, :, 0].ravel(), n[1:, :, 0].ravel())[0, 1]
    rc = np.corrcoef(n[..., 0].ravel(), n[..., 1].ravel())[0, 1]
    assert abs(rx - lag1_correlation(cx)) < 0.02 and abs(ry - lag1_correlation(cy)) < 0.02
    assert abs(rc - 0.4) < 0.02
    assert abs(corr_px_from_lag1(lag1_correlation(1.2)) - 1.2) < 0.02


# ------------------------------------------------------------------------------------------ noise
def test_noise_level_function_recovers_a_raw_sensor():
    true = CameraModel.poisson_gaussian([4.0, 3.0, 6.0], [0.15, 0.10, 0.25])
    st = burst_stats(burst(true, gradient_scene(), 30, 3))
    nlf = noise_level_function([st])
    for c in range(3):
        lv, vv = nlf["levels"][c], nlf["variances"][c]
        expected = np.interp(lv, true.noise_levels, true.noise_var[c]) + 1 / 12   # + 8-bit rounding
        assert np.allclose(vv, expected, rtol=0.08)


def test_noise_level_function_recovers_a_webcam_shaped_curve():
    """The real webcam's curve is not a + k * I: it peaks at dark-mid levels. Must be found as is."""
    st = burst_stats(burst(webcam(cx=0, cy=0, crgb=0), gradient_scene(lo=20, hi=230), 30, 4))
    nlf = noise_level_function([st])
    lv, vv = nlf["levels"][1], nlf["variances"][1]
    assert np.allclose(vv, np.interp(lv, LEVELS, WEBCAM_VAR[1]) + 1 / 12, rtol=0.1)
    assert lv[np.argmax(vv)] == pytest.approx(60, abs=10)


def test_noise_level_function_pools_bursts_and_ignores_exposure_changes():
    true = CameraModel.poisson_gaussian(4.0, 0.15)
    gains = 1 + 0.03 * np.sin(np.arange(30))                          # +-3 % auto exposure
    stats = [burst_stats(burst(true, gradient_scene(), 30, s, gains)) for s in (5, 6)]
    assert stats[0]["drift_percent"] == pytest.approx(100 * (gains.max() - gains.min()) / gains.mean(), abs=0.5)
    nlf = noise_level_function(stats)
    assert nlf["counts"][0].sum() > 1.5 * noise_level_function(stats[:1])["counts"][0].sum()
    assert np.allclose(nlf["variances"][0], 4 + 0.15 * nlf["levels"][0] + 1 / 12, rtol=0.1)


def test_noise_correlation_is_recovered_per_direction_and_between_channels():
    true = CameraModel.poisson_gaussian(9.0, 0.0, noise_corr_x=1.3, noise_corr_y=0.6, noise_corr_rgb=0.5)
    est = noise_correlation(burst_stats(burst(true, gradient_scene(), 12, 7)))
    assert abs(corr_px_from_lag1(est["rho_x"]) - 1.3) < 0.12
    assert abs(corr_px_from_lag1(est["rho_y"]) - 0.6) < 0.12
    assert abs(est["rho_rgb"] - 0.5) < 0.05


# ------------------------------------------------------------------------------------------ blur, tone
def test_edge_blur_measures_added_blur(sheet):
    view = sheet_view(sheet)
    corners = find_corners(cv2.cvtColor(view, cv2.COLOR_RGB2GRAY), SHEET_BOARD)
    rows, cols = SHEET_BOARD.rows, SHEET_BOARD.cols
    s0 = edge_blur_sigma(cv2.cvtColor(view, cv2.COLOR_RGB2GRAY), corners, rows, cols)
    blurred = cv2.GaussianBlur(view.astype(np.float32), (0, 0), 1.0)
    s1 = edge_blur_sigma(cv2.cvtColor(blurred, cv2.COLOR_RGB2GRAY), corners, rows, cols)
    assert s0["n_edges"] > 40 and s1["n_edges"] > 40
    # Gaussian blurs add in quadrature: sigma_total^2 = sigma_render^2 + sigma_added^2
    assert abs(np.sqrt(s1["sigma"] ** 2 - s0["sigma"] ** 2) - 1.0) < 0.08


def test_increasing_fit_pools_violators():
    assert np.allclose(_increasing(np.array([1.0, 3.0, 2.0, 4.0]), np.ones(4)), [1, 2.5, 2.5, 4])
    assert np.allclose(_increasing(np.array([1.0, 2.0, 3.0]), np.ones(3)), [1, 2, 3])


def test_tone_curve_is_recovered_from_the_sheet(sheet):
    view = sheet_view(sheet)
    real = webcam().tone(view)
    mask = flat_mask(view.astype(float))     # the desk around the page is not grey: ignored by the fit
    fit = fit_tone_curve([(view, real, mask)])
    for c in range(3):
        assert np.allclose(np.interp(WEBCAM_TONE_IN[c], fit["tone_in"][c], fit["tone_out"][c]),
                           WEBCAM_TONE_OUT[c], atol=2.0)


def test_sheet_colours_do_not_determine_a_colour_matrix(sheet):
    """Why the model has a tone curve per channel and no 3x3 colour matrix."""
    view = sheet_view(sheet).astype(float)
    assert colour_spread(view, flat_mask(view))[2] < 0.05


def test_restricted_model_switches_parts_off():
    full = webcam()
    img = np.full((40, 40, 3), 100.0)
    tone_only = full.restricted(["tone"])
    assert np.array_equal(tone_only.apply(img, np.random.default_rng(0)),
                          np.round(full.tone(img)).astype(np.uint8))          # no noise, no blur
    noise_only = full.restricted(["noise"])
    out = noise_only.apply(img, np.random.default_rng(0)).astype(float)
    assert abs(out.mean() - 100) < 0.5 and out.std() > 1                     # tone off, noise on
    assert full.restricted([]).apply(img, np.random.default_rng(0)).mean() == 100
    with pytest.raises(ValueError):
        full.restricted(["colour"])


# ------------------------------------------------------------------------------------------ io
def test_yaml_round_trip(tmp_path):
    m = webcam()
    m.save(tmp_path / "m.yaml", {"bursts_used": 4})
    back = CameraModel.load(tmp_path / "m.yaml")
    assert back.name == "webcam" and back.noise_corr_x == 1.4 and back.noise_corr_rgb == 0.5
    assert np.allclose(back.noise_var, m.noise_var, atol=1e-3)
    assert np.allclose(back.tone_out[2], WEBCAM_TONE_OUT[2])


# ------------------------------------------------------------------------------------------ closed loop
def test_identify_recovers_a_known_webcam_and_rejects_a_broken_burst(sheet):
    """Invent a webcam, fake bursts of the sheet, measure it back. The third burst has the exposure
    jumping in the middle (like a failed exposure lock) and must be rejected."""
    true = webcam(blur=0.6, cx=1.4, cy=0.7, crgb=0.5)
    rng = np.random.default_rng(8)
    caps = []
    for k, (dist, tilt) in enumerate([(0.36, (8, -6, 3)), (0.37, (-5, 7, -2)), (0.36, (8, -6, 3))]):
        view = sheet_view(sheet, dist, tilt)
        gains = np.where(np.arange(16) < 8, 1.0, 0.3) if k == 2 else np.ones(16)
        frames = np.stack([true.apply(np.clip(view * g, 0, 255), rng) for g in gains])
        corners = find_corners(cv2.cvtColor(frames.mean(axis=0).astype(np.uint8), cv2.COLOR_RGB2GRAY),
                               SHEET_BOARD)
        caps.append({"frames": frames, "render": view, "corners": corners,
                     "sheet_mask": np.ones(view.shape[:2], bool)})
    model, report, _ = identify(caps, SHEET_BOARD.rows, SHEET_BOARD.cols)
    assert report["bursts_used"] == 2 and 2 in report["bursts_rejected"]
    assert "exposure" in report["bursts_rejected"][2]
    assert abs(model.blur_px - 0.6) < 0.15
    assert abs(model.noise_corr_x - 1.4) < 0.2 and abs(model.noise_corr_y - 0.7) < 0.2
    assert abs(model.noise_corr_rgb - 0.5) < 0.08
    for c in range(3):
        assert np.allclose(np.interp(WEBCAM_TONE_IN[c], model.tone_in[c], model.tone_out[c]),
                           WEBCAM_TONE_OUT[c], atol=4.0)
    # noise at the levels the sheet shows (black ~60, background ~78, greys, paper ~220)
    for level in (60, 110, 150):
        assert model.noise_std(level)[1] == pytest.approx(true.noise_std(level)[1], rel=0.15)


def test_check_burst_reasons():
    ok = {"drift_percent": 0.5, "flat": np.ones((4, 4), bool)}
    assert check_burst(ok, {"n_edges": 100}) == ""
    assert "exposure" in check_burst({**ok, "drift_percent": 500}, {"n_edges": 100})
    assert "edges" in check_burst(ok, {"n_edges": 3})
