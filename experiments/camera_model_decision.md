# Camera model acceptance test (step R.1)

**Question:** is the measured camera model of the laptop webcam good enough to stand in for the
real camera in simulation (realistic sim, Phase R)?

**Test, fixed before the run:** the synthetic dry run of the printed test sheet (4.2b) is repeated
with the measured camera model instead of the guessed sensor (noise 1-4 DN, blur 0.4-1.0 px).
Guessed sensor: 90.3 % graspable; real laptop photos: 51.5 %; gap 38.8 points.
The model passes if the dry run with it gives **<= 71 % graspable** (at least half of the gap closed).

**Measurement:** 4 bursts x 30 frames of the static sheet at 36 cm (YUY2 stream, 1280 x 720), two pairs
(14:24, 14:28). Not used: 3 later bursts (different distance and light; one aborted; one with a
failed exposure lock - 500 % brightness jump).

| Model part | Result |
|---|---|
| Tone curve per channel | black ink and the printed dark background both -> 63-71 DN, paper -> 214-222 DN; mid-greys printed darker (dot gain) |
| Noise level function | variance 25-31 DN^2 at 40-75 DN, 3-8 DN^2 above 150 DN (gamma-encoded, denoised output); green lowest, blue highest |
| Noise correlation | x 1.46 px, y 1.18 px (sigma), between R/G/B 0.66 (YUY2) |
| Extra blur | 0.60 px (per burst 0.69 / 0.73 / 0.49 / 0.47, spread 0.13) |
| Check, model vs real per region | noise ratio 1.01-1.03 in all 4 bursts; grey colour error <= 11 DN (pair 1), <= 55 DN (pair 2: light or pose differed) |
| Blue ink | 29-35 DN colour error: printed blue is darker than designed (not a camera property) |

**Result:**

| | Dry run, guessed sensor | Dry run, measured model | Real laptop photos |
|---|---|---|---|
| Found | 90.3 % | 49.4 % | 54.8 % |
| Detector class correct | 86.8 % | 41.0 % | 46.7 % |
| Fused class | 100 % | 100 % | 100 % |
| xy error median | 0.36 mm | 0.58 mm | 1.15 mm |
| **Graspable** | 90.3 % | **49.2 %** | **51.5 %** |

**Decision: passed.** The model closes 41.1 of the 38.8 points (the 2.3-point overshoot is within the
~+-5 points of a 95 % interval for 360 blocks) and reproduces the detector's failure pattern (found,
class bias). Not modelled, and visible in the xy error: the printer's scale error (~0.77 mm, 4.2b).

**Limitations:** one camera, one light condition per pair; the tone curve mixes print, light and camera,
so for MuJoCo scenes (not prints) only noise, correlation and blur transfer directly; blur estimator
reads ~0.05-0.08 px low in tests.
