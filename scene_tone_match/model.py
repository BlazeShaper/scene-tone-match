"""scene-tone-match: fog-aware scene tone estimation and safe step-wise tone correction.

Pipeline
1. DINOv2-small patch features (layers 5, 9, 12) on a 30 x 48 grid plus simple tile statistics.
2. A small convolutional head predicts, per tile, the surface class (ground / prop / structure)
   and the depth band (near / mid / far).
3. Tone features: global log colour ratios plus colour ratios inside each depth band
   (far tiles carry the fog colour, which depends on the scene tone but not on the material palette).
4. A ridge regressor maps the features to a tone value (-1 cold blue, 0 neutral, +1 warm amber).
5. A conservative controller compares a reference frame with the current frame and takes at most
   two single-level steps, reverting if the distance to the reference does not shrink.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

PKG = Path(__file__).resolve().parent
WEIGHTS = PKG / "weights"
FRAME = (960, 600)
MEAN = np.array([.485, .456, .406], "f4")
STD = np.array([.229, .224, .225], "f4")
LUMA = np.array([.213, .715, .072], "f4")
_LUMA_709 = np.array([0.2126, 0.7152, 0.0722], "f4")
_TEX_CACHE: dict[Path, dict] = {}


def load_frame(path_or_image) -> Image.Image:
    """Open an image and bring it to the 960 x 600 frame the models were trained on."""
    im = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image)
    im = ImageOps.exif_transpose(im).convert("RGB")
    if im.size != FRAME:
        im = im.resize(FRAME, Image.Resampling.LANCZOS)
    return im


def grade_frame(path_or_image, g: float) -> Image.Image:
    """Apply one tone step of the training engine to a finished frame (g=-1 cold, +1 warm).

    Same channel factors as the godot_world grade, applied in linear light. Used only to measure
    how far one step moves the tone value in a new game (calibrate); it does not stand in for
    changing the game's own lights or colour grading.
    """
    im = load_frame(path_or_image)
    a = np.asarray(im, "f8") / 255.
    lin = np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)
    lin = np.clip(lin * np.array([1 + .36 * g, 1 + .018 * g, 1 - .35 * g]), 0, 1)
    out = np.where(lin <= .0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - .055)
    return Image.fromarray((out * 255 + .5).astype("u1"))


def _fog_raw_delta(pil1: Image.Image, pil2: Image.Image, *, patch: int = 12, r_min: float = 0.95,
                   sd_min: float = 0.003, min_patches: int = 20, clip_lo: float = 0.015,
                   clip_hi: float = 0.985) -> tuple[float, bool]:
    im1 = np.asarray(pil1, "f4") / 255.0
    im2 = np.asarray(pil2, "f4") / 255.0
    h, w = FRAME[1], FRAME[0]
    ny, nx = h // patch, w // patch
    ds, ns = [], []
    for c in range(3):
        a = im1[:ny * patch, :nx * patch, c].reshape(ny, patch, nx, patch).transpose(0, 2, 1, 3).reshape(-1, patch * patch)
        b = im2[:ny * patch, :nx * patch, c].reshape(ny, patch, nx, patch).transpose(0, 2, 1, 3).reshape(-1, patch * patch)
        unclip = (a.min(1) > clip_lo) & (a.max(1) < clip_hi) & (b.min(1) > clip_lo) & (b.max(1) < clip_hi)
        ac = a - a.mean(axis=1, keepdims=True)
        bc = b - b.mean(axis=1, keepdims=True)
        sa = np.sqrt(np.maximum((ac * ac).mean(axis=1), 0.0))
        sb = np.sqrt(np.maximum((bc * bc).mean(axis=1), 0.0))
        r = (ac * bc).mean(axis=1) / (sa * sb + 1e-12)
        ok = unclip & (r >= r_min) & (sa >= sd_min) & (sb >= sd_min)
        n = int(ok.sum())
        ns.append(n)
        if n < min_patches:
            ds.append(0.0)
            continue
        lr = np.sort(np.log(sa[ok] / sb[ok]))
        k = max(1, len(lr) // 10)
        ds.append(float(np.mean(lr[k:-k] if len(lr) > 2 * k else lr)))
    valid = [(d, n) for d, n in zip(ds, ns) if n >= min_patches]
    if len(valid) < 2:
        return 0.0, False
    vd = [d for d, _ in valid]
    if min(vd) < 0.0 < max(vd) and (min(abs(min(vd)), abs(max(vd))) > 0.02 or (ds[0] * ds[2] < 0.0 and abs(ds[1]) < 0.025)):
        return 0.0, True
    return float(sum(d * n for d, n in valid) / sum(n for _, n in valid)), True


def fog_delta(before, after, *, patch: int = 12, r_min: float = 0.95, sd_min: float = 0.003,
              min_patches: int = 20, clip_lo: float = 0.015, clip_hi: float = 0.985) -> tuple[float, bool]:
    """Compare fog density between two same-camera frames without weights or calibration.

    Uses the Koschmieder patch contrast ratio: inside an unclipped, constant-depth patch where
    `after` and `before` are strongly correlated (r >= r_min), `log(sd_before / sd_after)` measures
    the change in optical depth independently of airlight brightness.

    Returns `(delta, aligned)`. Positive `delta` means `after` is foggier than `before`.
    Returns `(0.0, False)` when fewer than two RGB channels have enough aligned patches (e.g.
    different cameras or moved geometry), and `(0.0, True)` when channels move in opposite
    directions (a colour/tone shift) or under pure global exposure/contrast shifts.
    """
    pil1, pil2 = load_frame(before), load_frame(after)
    delta, aligned = _fog_raw_delta(pil1, pil2, patch=patch, r_min=r_min, sd_min=sd_min,
                                    min_patches=min_patches, clip_lo=clip_lo, clip_hi=clip_hi)
    if aligned and abs(delta) > 0.0:
        ch = _patch_light_stats(pil1, pil2, patch=patch, r_min=r_min, sd_min=sd_min,
                                min_patches=min_patches, clip_lo=clip_lo, clip_hi=clip_hi)
        if abs(_exposure_from_ch(ch)[0]) >= 0.12 or abs(_contrast_from_ch(ch, min_patches)[0]) >= 0.07:
            return 0.0, True
    return float(delta), aligned


def recommend_fog(reference, current, tau: float = 0.035, **fog_kw) -> dict:
    """One-shot fog advice for a same-camera reference and current frame (no calibration needed)."""
    d, aligned = fog_delta(current, reference, **fog_kw)
    step = 0 if (not aligned or abs(d) < tau) else (1 if d > 0 else -1)
    return dict(delta=round(d, 4), aligned=aligned, step=step,
                action={0: "keep", 1: "one step foggier", -1: "one step clearer"}[step])


def correct_fog(reference, render, start: int, levels=(0, 1, 2), preserved=None,
                tau: float = 0.035, max_steps: int = 2, **fog_kw) -> dict:
    """Closed-loop fog correction for same-camera frames.

    render(level) -> image of the same camera and geometry at a fog level (ordered clearer to foggier).
    preserved(level) -> optional bool check that lights and geometry are untouched.
    Takes at most `max_steps` single-level steps, reverting to `start` if alignment fails, the
    fog distance does not shrink, or `preserved` returns False.
    """
    ref = load_frame(reference)
    cache = {}

    def frame(level):
        if level not in cache:
            cache[level] = load_frame(render(level))
        return cache[level]

    g, steps, deltas = start, [], {}
    d, aligned = fog_delta(frame(g), ref, **fog_kw)
    deltas[g] = round(d, 4)
    for _ in range(max_steps):
        if not aligned or abs(d) < tau:
            break
        s = 1 if d > 0 else -1
        if g + s not in levels:
            return dict(level=start, steps=[], status="stop: boundary", aligned=aligned, deltas=deltas)
        if preserved is not None and not preserved(g + s):
            return dict(level=start, steps=[], status="reverted", aligned=aligned, deltas=deltas)
        d_nxt, aligned = fog_delta(frame(g + s), ref, **fog_kw)
        deltas[g + s] = round(d_nxt, 4)
        if not aligned or abs(d_nxt) >= abs(d):
            return dict(level=start, steps=[], status="reverted", aligned=aligned, deltas=deltas)
        steps.append(s)
        g, d = g + s, d_nxt
    return dict(level=g, steps=steps, status="done", aligned=aligned, deltas=deltas)


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _patch_light_stats(before, after, *, patch: int = 12, r_min: float = 0.95, sd_min: float = 0.003,
                       min_patches: int = 20, clip_lo: float = 0.015, clip_hi: float = 0.985,
                       min_align_ratio: float = 0.10) -> list[dict]:
    im1 = np.asarray(load_frame(before), "f4") / 255.0
    im2 = np.asarray(load_frame(after), "f4") / 255.0
    h, w = FRAME[1] // patch, FRAME[0] // patch
    out = []
    for c in range(3):
        a = im1[:h * patch, :w * patch, c].reshape(h, patch, w, patch).transpose(0, 2, 1, 3).reshape(h * w, patch * patch)
        b = im2[:h * patch, :w * patch, c].reshape(h, patch, w, patch).transpose(0, 2, 1, 3).reshape(h * w, patch * patch)
        unclip = (a.min(1) > clip_lo) & (a.max(1) < clip_hi) & (b.min(1) > clip_lo) & (b.max(1) < clip_hi)
        am, bm = a.mean(1), b.mean(1)
        da, db = a - am[:, None], b - bm[:, None]
        sa = np.sqrt(np.einsum("ij,ij->i", da, da) / a.shape[1])
        sb = np.sqrt(np.einsum("ij,ij->i", db, db) / b.shape[1])
        cov = np.einsum("ij,ij->i", da, db) / a.shape[1]
        cand = unclip & (sa >= sd_min) & (sb >= sd_min)
        ok = cand & (cov >= r_min * sa * sb)
        n, n_cand = int(ok.sum()), int(cand.sum())
        if n < min_patches or n < min_align_ratio * n_cand:
            out.append(dict(valid=False, n=n, n_cand=n_cand))
            continue
        am, bm = am[ok], bm[ok]
        lo, ls, hi = np.percentile(np.log2(sb[ok] / sa[ok]), [25, 50, 75])
        slope = 2.0 ** ls
        beta = np.median(bm - slope * am)
        f05 = np.clip(slope * 0.5 + beta, 0.005, 0.995)
        e05 = np.log2(_srgb_to_linear(f05) / _srgb_to_linear(0.5))
        resid = np.median(np.abs(bm - (slope * am + beta)))
        la, lb = _srgb_to_linear(a[ok]), _srgb_to_linear(b[ok])
        ml = np.log2((lb.mean(1) + 1e-6) / (la.mean(1) + 1e-6))
        sl = np.log2((lb.std(1) + 1e-6) / (la.std(1) + 1e-6))
        out.append(dict(valid=True, n=n, n_cand=n_cand, ls=float(ls), ls_iqr=float(hi - lo),
                        e05=float(e05), resid=float(resid), ml=float(np.median(ml)),
                        sl=float(np.median(sl)), sl_ml=float(np.median(sl - ml))))
    return out


def _channel_tone_opposing(ch: list[dict], key: str, limit: float, green: float) -> bool:
    values = [s[key] for s in ch if s["valid"]]
    lo, hi = min(values), max(values)
    red, mid, blue = ch
    return lo < 0.0 < hi and (min(-lo, hi) > limit or (
        red["valid"] and blue["valid"] and red[key] * blue[key] < 0.0
        and (not mid["valid"] or abs(mid[key]) < green)))


def _channel_weighted(ch: list[dict], *keys: str) -> list[float]:
    valid = [s for s in ch if s["valid"]]
    n = sum(s["n"] for s in valid)
    return [sum(float(s[k]) * s["n"] for s in valid) / n for k in keys]


def _exposure_from_ch(ch: list[dict]) -> tuple[float, bool]:
    if sum(s["valid"] for s in ch) < 2:
        return 0.0, False
    if _channel_tone_opposing(ch, "ml", 0.05, 0.08):
        return 0.0, True
    ml, sl, sl_ml, e05, iqr, resid = _channel_weighted(ch, "ml", "sl", "sl_ml", "e05", "ls_iqr", "resid")
    if ml * e05 <= 0.0 or iqr > 0.55 * max(abs(ml), 0.12):
        return 0.0, True
    classic = (ml * sl > 0.0 and abs(sl_ml) <= 0.45 * max(abs(ml), abs(sl), 0.12)
               and iqr <= 0.50 * abs(ml))
    # Bright-daylight AgX/Filmic highlight-shoulder compression: uniform 1D curve (tiny resid),
    # strong mid-gray shift e05, and contrast roll-off opposite to brightness sign (sl_ml * ml <= 0).
    agx_shoulder = (
        resid <= 0.006
        and abs(e05) >= 0.40 * abs(ml)
        and (sl_ml * ml <= 0.0)
        and abs(sl_ml) <= 1.15 * max(abs(ml), 0.15)
    )
    if not (classic or agx_shoulder):
        return 0.0, True
    return float(ml), True


def _contrast_from_ch(ch: list[dict], min_patches: int = 20) -> tuple[float, bool]:
    valid = [s for s in ch if s["valid"]]
    if not valid:
        return 0.0, False
    if len(valid) == 1:
        v = valid[0]
        others = [s for s in ch if not s["valid"]]
        ok_fallback = (v["n"] >= 2 * min_patches and v["n"] >= 0.25 * max(v["n_cand"], 1) and
                       all(o["n_cand"] < min_patches or o["n"] >= 0.20 * o["n_cand"] for o in others))
        if not ok_fallback:
            return 0.0, False
    elif _channel_tone_opposing(ch, "ls", 0.03, 0.04):
        return 0.0, True
    ls, iqr, sl_ml, resid = _channel_weighted(ch, "ls", "ls_iqr", "sl_ml", "resid")
    if (ls * sl_ml <= 0.0 or abs(sl_ml) < 0.30 * abs(ls) or iqr > 0.45 * max(abs(ls), 0.10)
            or resid > 0.012):
        return 0.0, True
    return float(ls), True


def exposure_delta(before, after, *, patch: int = 12, r_min: float = 0.95, sd_min: float = 0.003,
                   min_patches: int = 20, clip_lo: float = 0.015, clip_hi: float = 0.985,
                   min_align_ratio: float = 0.10) -> tuple[float, bool]:
    """Compare linear-light exposure (in EV) between two same-camera frames without calibration.

    Positive `delta` means `after` is brighter than `before`. Supports linear, ACES, Filmic,
    and bright-daylight AgX tonemapping while staying immune to tone, fog, and contrast shifts.
    """
    ch = _patch_light_stats(before, after, patch=patch, r_min=r_min, sd_min=sd_min,
                            min_patches=min_patches, clip_lo=clip_lo, clip_hi=clip_hi,
                            min_align_ratio=min_align_ratio)
    return _exposure_from_ch(ch)


def contrast_delta(before, after, *, patch: int = 12, r_min: float = 0.95, sd_min: float = 0.003,
                   min_patches: int = 20, clip_lo: float = 0.015, clip_hi: float = 0.985,
                   min_align_ratio: float = 0.10) -> tuple[float, bool]:
    """Compare global contrast (`log2` slope ratio) between two same-camera frames without calibration.

    Positive `delta` means `after` has higher contrast than `before`. Immune to exposure, fog,
    and colour-tone shifts, and handles dark-clipped channels when one unclipped channel aligns.
    """
    ch = _patch_light_stats(before, after, patch=patch, r_min=r_min, sd_min=sd_min,
                            min_patches=min_patches, clip_lo=clip_lo, clip_hi=clip_hi,
                            min_align_ratio=min_align_ratio)
    return _contrast_from_ch(ch, min_patches)


def recommend_exposure(reference, current, tau: float = 0.15, **kw) -> dict:
    """One-shot exposure advice for a same-camera reference and current frame (no calibration needed)."""
    d, aligned = exposure_delta(current, reference, **kw)
    step = 0 if (not aligned or abs(d) < tau) else (1 if d > 0 else -1)
    return dict(delta=round(d, 4), aligned=aligned, step=step,
                action={0: "keep", 1: "one step brighter", -1: "one step darker"}[step])


def recommend_contrast(reference, current, tau: float = 0.08, **kw) -> dict:
    """One-shot contrast advice for a same-camera reference and current frame (no calibration needed)."""
    d, aligned = contrast_delta(current, reference, **kw)
    step = 0 if (not aligned or abs(d) < tau) else (1 if d > 0 else -1)
    return dict(delta=round(d, 4), aligned=aligned, step=step,
                action={0: "keep", 1: "one step higher contrast", -1: "one step lower contrast"}[step])


def _correct_pairwise(delta_fn, reference, render, start: int, levels=(0, 1, 2), preserved=None,
                      tau: float = 0.15, max_steps: int = 2, **kw) -> dict:
    ref = load_frame(reference)
    cache = {}

    def frame(level):
        if level not in cache:
            cache[level] = load_frame(render(level))
        return cache[level]

    g, steps, deltas = start, [], {}
    d, aligned = delta_fn(frame(g), ref, **kw)
    deltas[g] = round(d, 4)
    for _ in range(max_steps):
        if not aligned or abs(d) < tau:
            break
        s = 1 if d > 0 else -1
        if g + s not in levels:
            return dict(level=start, steps=[], status="stop: boundary", aligned=aligned, deltas=deltas)
        if preserved is not None and not preserved(g + s):
            return dict(level=start, steps=[], status="reverted", aligned=aligned, deltas=deltas)
        d_nxt, aligned = delta_fn(frame(g + s), ref, **kw)
        deltas[g + s] = round(d_nxt, 4)
        if not aligned or abs(d_nxt) >= abs(d):
            return dict(level=start, steps=[], status="reverted", aligned=aligned, deltas=deltas)
        steps.append(s)
        g, d = g + s, d_nxt
    return dict(level=g, steps=steps, status="done", aligned=aligned, deltas=deltas)


def correct_exposure(reference, render, start: int, levels=(0, 1, 2), preserved=None,
                     tau: float = 0.15, max_steps: int = 2, **kw) -> dict:
    """Closed-loop exposure correction for same-camera frames."""
    return _correct_pairwise(exposure_delta, reference, render, start, levels=levels,
                             preserved=preserved, tau=tau, max_steps=max_steps, **kw)


def correct_contrast(reference, render, start: int, levels=(0, 1, 2), preserved=None,
                     tau: float = 0.08, max_steps: int = 2, **kw) -> dict:
    """Closed-loop contrast correction for same-camera frames."""
    return _correct_pairwise(contrast_delta, reference, render, start, levels=levels,
                             preserved=preserved, tau=tau, max_steps=max_steps, **kw)


def tone_delta(before, after, *, patch: int = 12, r_min: float = 0.95, sd_min: float = 0.003,
               min_patches: int = 20, clip_lo: float = 0.015, clip_hi: float = 0.985,
               min_align_ratio: float = 0.10) -> tuple[float, bool]:
    """Compare colour-temperature tone (linear R minus B in EV) between two same-camera frames on CPU.

    Requires zero weights and zero per-game calibration across Linear, ACES, Filmic, and AgX
    tonemappers. Positive `delta` means `after` is warmer than `before`. Stays immune to global
    exposure, contrast, and tinted-fog shifts (using the Koschmieder `sl_ml * fd <= 0` gate).
    """
    pil1, pil2 = load_frame(before), load_frame(after)
    ch = _patch_light_stats(pil1, pil2, patch=patch, r_min=r_min, sd_min=sd_min,
                            min_patches=min_patches, clip_lo=clip_lo, clip_hi=clip_hi,
                            min_align_ratio=min_align_ratio)
    r, _, b = ch
    if not (r["valid"] and b["valid"]):
        return 0.0, False
    if abs(_exposure_from_ch(ch)[0]) >= 0.12 or abs(_contrast_from_ch(ch, min_patches)[0]) >= 0.07:
        return 0.0, True
    fd, _ = _fog_raw_delta(pil1, pil2, patch=patch, r_min=r_min, sd_min=sd_min,
                           min_patches=min_patches, clip_lo=clip_lo, clip_hi=clip_hi)
    if abs(fd) >= 0.05 and r["sl_ml"] * fd <= 0.0 and b["sl_ml"] * fd <= 0.0:
        return 0.0, True
    return float(r["ml"] - b["ml"]), True


def recommend_tone(reference, current, tau: float = 0.08, **kw) -> dict:
    """One-shot calibration-free tone advice for a same-camera reference and current frame on CPU."""
    d, aligned = tone_delta(current, reference, **kw)
    step = 0 if (not aligned or abs(d) < tau) else (1 if d > 0 else -1)
    return dict(delta=round(d, 4), aligned=aligned, step=step,
                action={0: "keep", 1: "one step warmer", -1: "one step cooler"}[step])


def correct_tone(reference, render, start: int, levels=(0, 1, 2), preserved=None,
                 tau: float = 0.08, max_steps: int = 2, **kw) -> dict:
    """Closed-loop calibration-free tone correction for same-camera frames on CPU."""
    return _correct_pairwise(tone_delta, reference, render, start, levels=levels,
                             preserved=preserved, tau=tau, max_steps=max_steps, **kw)


def light_health(image) -> dict:
    """Reference-free single-frame lighting diagnostics on CPU (~2 ms)."""
    im = np.asarray(load_frame(image), "f4") / 255.0
    lum = im @ _LUMA_709
    lin = _srgb_to_linear(im) @ _LUMA_709
    median = float(np.median(lum))
    shadows = float((lum < 0.02).mean())
    highlights = float((lum > 0.98).mean())
    low, mid, high = np.percentile(lin, [5, 50, 95])
    black_floor = float(np.percentile(lum, 5))
    std = float(lum.std())
    flags = [name for name, active in (
        ("crushed_shadows", shadows >= 0.25),
        ("blown_highlights", highlights >= 0.10),
        ("underexposed", median < 0.06),
        ("overexposed", median > 0.82),
        ("flat_contrast", std < 0.05),
    ) if active]
    return dict(
        median_luma=round(median, 4),
        median_ev=round(math.log2((float(mid) + 1e-4) / 0.18), 4),
        black_floor=round(black_floor, 4),
        shadow_crush=round(shadows, 4),
        highlight_clip=round(highlights, 4),
        dynamic_range_ev=round(math.log2((float(high) + 1e-4) / (float(low) + 1e-4)), 4),
        contrast_std=round(std, 4),
        flags=flags,
        status="warning" if flags else "ok",
    )


def _defect_blocks(plane: np.ndarray, patch: int = 12) -> np.ndarray:
    h, w = FRAME[1] // patch, FRAME[0] // patch
    return plane[:h * patch, :w * patch].reshape(h, patch, w, patch).transpose(0, 2, 1, 3).reshape(h * w, patch * patch)


def _defect_regions(mask: np.ndarray, minimum: int, correlations: np.ndarray | None = None,
                    patch: int = 12) -> list[dict]:
    h, w = FRAME[1] // patch, FRAME[0] // patch
    remaining = mask.reshape(h, w).copy()
    regions = []
    for start in np.flatnonzero(mask).tolist():
        row, col = divmod(start, w)
        if not remaining[row, col]:
            continue
        remaining[row, col] = False
        stack = [(row, col)]
        cells = []
        x0 = x1 = col
        y0 = y1 = row
        while stack:
            y, x = stack.pop()
            cells.append(y * w + x)
            x0, x1 = min(x0, x), max(x1, x)
            y0, y1 = min(y0, y), max(y1, y)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and remaining[ny, nx]:
                    remaining[ny, nx] = False
                    stack.append((ny, nx))
        if len(cells) < minimum:
            continue
        region = dict(size=len(cells), bbox=[x0 * patch, y0 * patch, (x1 + 1) * patch, (y1 + 1) * patch])
        if correlations is not None:
            mean_r = float(correlations[cells].mean())
            if mean_r >= 0.55:
                continue
            region["mean_r"] = mean_r
        regions.append(region)
    return sorted(regions, key=lambda r: -r["size"])


def _defect_finding(kind: str, regions: list[dict] | None = None, patch: int = 12) -> dict:
    grid_n = (FRAME[1] // patch) * (FRAME[0] // patch)
    if regions is None:
        bbox, pct, regions = [0, 0, FRAME[0], FRAME[1]], 100.0, []
    elif regions:
        left, top, right, bottom = zip(*(r["bbox"] for r in regions))
        bbox = [min(left), min(top), max(right), max(bottom)]
        pct = 100.0 * sum(r["size"] for r in regions) / grid_n
    else:
        bbox, pct = None, 0.0
    return dict(status="ok" if kind == "clean" else "defect", defect_type=kind,
                bbox=bbox, affected_pct=pct, regions=regions)


def detect_defects(reference, current, *, tau_exp: float = 0.15, tau_cont: float = 0.08,
                   tau_fog: float = 0.15, min_geo_patches: int = 20,
                   min_light_patches: int = 64) -> dict:
    """Detect 3D scene defects between two same-camera frames on CPU (~8 ms, 0 KB weights).

    Distinguishes `broken_frame`, `camera_shift`, `geometry_defect` (missing/moved 3D objects
    with exact pixel `bbox` and `regions`), and `local_light_defect` (dead local light) while
    staying immune to global exposure, contrast, fog, and colour-tone shifts.
    """
    ref_pil, cur_pil = load_frame(reference), load_frame(current)
    ref_im = np.asarray(ref_pil, "f4") / 255.0
    cur_im = np.asarray(cur_pil, "f4") / 255.0
    lum = cur_im @ _LUMA_709
    median_luma = float(np.median(lum))
    std = float(lum.std())
    highlight_clip = float((lum > 0.98).mean())
    if (median_luma < 0.015 and std < 0.025) or highlight_clip > 0.70 or std < 0.020:
        return _defect_finding("broken_frame")

    ch = _patch_light_stats(ref_pil, cur_pil)
    if sum(s["valid"] for s in ch) < 2:
        return _defect_finding("camera_shift")

    a, b = _defect_blocks(ref_im @ _LUMA_709), _defect_blocks(cur_im @ _LUMA_709)
    unclip = (a.max(1) > 0.04) & (a.min(1) < 0.96) & (b.max(1) > 0.04) & (b.min(1) < 0.96)
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    sa = np.sqrt(np.einsum("ij,ij->i", a, a) / a.shape[1])
    sb = np.sqrt(np.einsum("ij,ij->i", b, b) / b.shape[1])
    cov = np.einsum("ij,ij->i", a, b) / a.shape[1]
    r = np.divide(cov, sa * sb, out=np.zeros_like(cov), where=(sa * sb > 0))
    tex = unclip & (np.maximum(sa, sb) >= 0.025)
    broken = tex & (r < 0.65)
    n_tex = int(tex.sum())
    luma_aligned = float((tex & (r >= 0.85)).sum()) / max(n_tex, 1)
    if n_tex >= 40 and float(broken.sum()) / n_tex >= 0.45 and luma_aligned < 0.40:
        return _defect_finding("camera_shift")

    fd, _ = fog_delta(ref_pil, cur_pil)
    if abs(fd) >= 0.20:
        # Heavy global fog: ignore fog-faded low-contrast distant sky silhouettes.
        broken_geo = unclip & (np.maximum(sa, sb) >= 0.05) & (np.minimum(sa, sb) >= 0.015) & (r < 0.55)
    else:
        broken_geo = broken
    regions = _defect_regions(broken_geo, min_geo_patches, r)
    if regions:
        return _defect_finding("geometry_defect", regions)

    # Global exposure, contrast, and fog gates before flagging a local light outage.
    exp_val, _ = _exposure_from_ch(ch)
    cnt_val, _ = _contrast_from_ch(ch)
    if abs(exp_val) < tau_exp and abs(cnt_val) < tau_cont and abs(fd) < tau_fog:
        m_ref = _defect_blocks(_srgb_to_linear(ref_im) @ _LUMA_709).mean(1)
        m_cur = _defect_blocks(_srgb_to_linear(cur_im) @ _LUMA_709).mean(1)
        ml_p = np.log2((m_cur + 1e-4) / (m_ref + 1e-4))
        ml_bg = float(np.percentile(ml_p, 90))
        if abs(ml_bg) < 0.25:
            dark_crater = (m_ref > 0.005) & (ml_p < -0.75) & ((ml_p - ml_bg) < -0.75)
            regions = _defect_regions(dark_crater, min_light_patches)
            if regions:
                return _defect_finding("local_light_defect", regions)
    return _defect_finding("clean", [])


def composition_audit(image, seg: dict) -> dict:
    """Reference-free framing and depth-layering audit on top of `segment()` (0 KB extra weights)."""
    im = np.asarray(load_frame(image), "f4") / 255.0
    classes, depth = np.asarray(seg["classes"]), np.asarray(seg["depth"])
    if classes.shape != (30, 48) or depth.shape != (30, 48):
        raise ValueError("Expected 30x48 segmentation classes and depth maps")
    near, mid, far = (float((depth == k).mean()) for k in range(3))
    ground, prop, structure = (float((classes == k).mean()) for k in range(3))
    entropy = -sum(p * math.log(p) for p in (near, mid, far) if p > 0.0) / math.log(3.0)
    entropy = min(1.0, max(0.0, entropy))

    luma = im @ _LUMA_709
    dy, dx = np.gradient(luma)
    g = np.hypot(dx, dy)
    density = float(g.mean())
    total = float(g.sum()) + 1e-8
    top = float(g[:300].sum()) / total
    left = float(g[:, :480].sum()) / total

    flags = []
    if near >= 0.72 or (density < 0.015 and far < 0.05):
        flags.append("blocked_camera")
    if ((far >= 0.78 and top < 0.25) or (ground < 0.05 and far >= 0.75)
            or (ground < 0.10 and prop < 0.04 and near < 0.72)):
        flags.append("sky_heavy")
    if (ground >= 0.65 and (far < 0.12 or structure < 0.25)) or (near + mid >= 0.92 and ground >= 0.58):
        flags.append("floor_heavy")
    if entropy < 0.45:
        flags.append("flat_depth")
    penalties = {"blocked_camera": 45, "sky_heavy": 35, "floor_heavy": 35, "flat_depth": 20}
    score = 100.0 - sum(penalties[f] for f in flags)
    if abs(left - 0.5) > 0.25:
        score -= 10.0
    critical = any(f in flags for f in ("blocked_camera", "sky_heavy", "floor_heavy"))
    return dict(
        near_share=near, mid_share=mid, far_share=far,
        ground_share=ground, prop_share=prop, structure_share=structure,
        depth_entropy=entropy, edge_density=density,
        top_edge_share=top, left_edge_share=left,
        flags=flags, score=float(np.clip(score, 0.0, 100.0)),
        critical=critical, status="warning" if critical else "ok",
    )


def texture_features(image) -> np.ndarray:
    """Extract 12 domain-invariant texture & chromaticity features on CPU (~12 ms)."""
    im = np.asarray(load_frame(image), "f4") / 255.0
    r, g, b = im.transpose(2, 0, 1)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    excess = np.minimum(r, b) - g
    mag = ((r > 0.45) & (b > 0.40) & (excess > 0.18)).mean()
    mag_strong = ((r > 0.65) & (b > 0.60) & (g < 0.35)).mean()
    mag_p95 = np.percentile(np.maximum(0.0, excess), 95)

    dx2, dy2 = y[:, 2:] - y[:, :-2], y[2:] - y[:-2]
    dx4, dy4 = y[:, 4:] - y[:, :-4], y[4:] - y[:-4]
    rev2 = 0.5 * ((dx2[:, 2:] * dx2[:, :-2] < -0.008).mean()
                  + (dy2[2:] * dy2[:-2] < -0.008).mean())
    rev4 = 0.5 * ((dx4[:, 4:] * dx4[:, :-4] < -0.012).mean()
                  + (dy4[4:] * dy4[:-4] < -0.012).mean())
    t16 = y[:592, :].reshape(37, 16, 60, 16).transpose(0, 2, 1, 3).reshape(-1, 256)
    lo, hi = np.percentile(t16, (15, 85), axis=1, keepdims=True)
    span = hi - lo
    near = ((t16 <= lo + 0.25 * span) | (t16 >= hi - 0.25 * span)).mean(axis=1)
    bimodal = ((span[:, 0] > 0.18) & (near > 0.78)).mean()
    t4 = y.reshape(150, 4, 240, 4).std(axis=(1, 3))
    t4_med, t4_p25 = np.percentile(t4, (50, 25))

    s = r + g + b + 1e-4
    rn, bn = r / s, b / s
    lit = (y[:-1, :-1] > 0.04) & (y[:-1, 1:] > 0.04) & (y[1:, :-1] > 0.04)
    cg = (np.hypot(rn[:-1, 1:] - rn[:-1, :-1], rn[1:, :-1] - rn[:-1, :-1])
          + np.hypot(bn[:-1, 1:] - bn[:-1, :-1], bn[1:, :-1] - bn[:-1, :-1]))
    gradients = cg[lit]
    cg_mean = gradients.mean() if gradients.size else 0.0
    cg_p90 = np.percentile(gradients, 90) if gradients.size else 0.0
    rn_lit, bn_lit = rn[:-1, :-1][lit], bn[:-1, :-1][lit]
    chr_e1 = chr_e2 = 0.0
    if rn_lit.size >= 2:
        eig = np.linalg.eigvalsh(np.cov(rn_lit, bn_lit))
        chr_e1, chr_e2 = np.sqrt(np.maximum(eig[::-1], 0.0))
    return np.array([mag, mag_strong, mag_p95, rev2, rev4, bimodal, t4_med, t4_p25,
                     cg_mean, cg_p90, chr_e1, chr_e2], dtype=np.float32)


def _load_texture_head(weights: str | Path = WEIGHTS) -> dict:
    path = Path(weights)
    if path.is_dir():
        path = path / "texture_head.npz"
    key = path.resolve()
    if key not in _TEX_CACHE:
        z = np.load(key, allow_pickle=False)
        _TEX_CACHE[key] = dict(
            W=z["W"].astype("f4"), b=z["b"].astype("f4"),
            mu=z["mu"].astype("f4"), sd=z["sd"].astype("f4"),
            classes=[str(c) for c in z["classes"].tolist()],
        )
    return _TEX_CACHE[key]


def _largest_tile_component(mask2d: np.ndarray, tile: int = 24) -> tuple[int, list[int] | None]:
    h, w = mask2d.shape
    rem = mask2d.copy()
    best_n, best_box = 0, None
    for idx in np.flatnonzero(mask2d).tolist():
        r0, c0 = divmod(idx, w)
        if not rem[r0, c0]:
            continue
        rem[r0, c0] = False
        stack = [(r0, c0)]
        n = 0
        x0 = x1 = c0
        y0 = y1 = r0
        while stack:
            y, x = stack.pop()
            n += 1
            x0, x1 = min(x0, x), max(x1, x)
            y0, y1 = min(y0, y), max(y1, y)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and rem[ny, nx]:
                    rem[ny, nx] = False
                    stack.append((ny, nx))
        if n > best_n:
            best_n = n
            best_box = [x0 * tile, y0 * tile, (x1 + 1) * tile, (y1 + 1) * tile]
    return best_n, best_box


_FFT_GEOM_CACHE: dict[tuple[int, int, int], tuple] = {}


def _rfft_geom(ws: int, r2_p3: int, r2_pk: int) -> tuple:
    """Precomputed frequency-grid geometry for right half-plane `rfft2` (`ws x (ws//2+1)`)."""
    key = (ws, r2_p3, r2_pk)
    geom = _FFT_GEOM_CACHE.get(key)
    if geom is None:
        w1 = np.hanning(ws).astype("f4")
        hann = (w1[:, None] * w1[None, :]).astype("f4")
        mid = ws // 2
        yy, xx = np.mgrid[0:ws, 0:mid + 1]
        fy = (yy - mid).astype("f4")
        fx = xx.astype("f4")
        rad2 = fy * fy + fx * fx
        rad = np.sqrt(rad2)
        half_all = (fx > 0) | ((fx == 0) & (fy > 0))
        half_p3 = half_all & (rad2 >= r2_p3)
        half_pk = half_all & (rad2 >= r2_pk)
        geom = (hann, mid, fy, fx, rad, half_all, half_p3, half_pk)
        _FFT_GEOM_CACHE[key] = geom
    return geom


def _fft_checker_tiles(y: np.ndarray, ws: int = 64, stride: int = 24,
                       r2_p3: int = 10, r2_pk: int = 13,
                       peak_frac_thr: float = 0.36, ratio_thr: float = 0.58) -> np.ndarray:
    """2D Fourier checkerboard theorem on sliding `ws x ws` windows.

    Any 2D checkerboard (arbitrary rotation, aspect ratio, perspective tilt, or scale) concentrates
    two equal, non-collinear spectral peaks (`50..130 deg`, non-overlapping `3x3` boxes) while
    suppressing even harmonics and cross-peaks (`2*p1`, `2*p2`, `p1+/-p2`), rejecting 1D stripes,
    masonry/brick walls, and thin window grids.
    """
    h, w = y.shape
    ny = (h - ws) // stride + 1
    nx = (w - ws) // stride + 1
    sh = y.strides
    tiles = np.lib.stride_tricks.as_strided(
        y, shape=(ny, nx, ws, ws),
        strides=(stride * sh[0], stride * sh[1], sh[0], sh[1]),
    )
    y_sub = np.ascontiguousarray(y[::2, ::2])
    shs = y_sub.strides
    ws2, st2 = ws // 2, stride // 2
    sub = np.lib.stride_tricks.as_strided(
        y_sub, shape=(ny, nx, ws2, ws2),
        strides=(st2 * shs[0], st2 * shs[1], shs[0], shs[1]),
    )
    mu = sub.mean((2, 3))
    var = sub.var((2, 3))
    mask = np.zeros((ny, nx), dtype=bool)
    hi_m = sub >= mu[:, :, None, None]
    w1 = hi_m.mean((2, 3))
    w0 = 1.0 - w1
    s1 = np.where(hi_m, sub, 0.0).mean((2, 3))
    mu1 = s1 / (w1 + 1e-6)
    mu0 = (mu - s1) / (w0 + 1e-6)
    gap = mu1 - mu0
    otsu = (w0 * w1 * gap * gap) / (var + 1e-8)
    cand = (var >= 0.0036) & (gap >= 0.16) & (otsu >= 0.62)
    if not cand.any():
        return mask

    cand_idx = np.argwhere(cand)
    t = tiles[cand_idx[:, 0], cand_idx[:, 1]]
    hann, mid, fy, fx, rad, half_all, half_p3, half_pk = _rfft_geom(ws, r2_p3, r2_pk)
    tw = (t - t.mean((1, 2), keepdims=True)) * hann[None]
    spec = np.fft.fftshift(np.fft.rfft2(tw), axes=1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype("f4")

    tot_ac = np.where(half_all[None], power, 0.0).sum((1, 2)) + 1e-12
    p_p3 = np.where(half_p3[None], power, 0.0)
    pp = np.pad(p_p3, ((0, 0), (1, 1), (1, 1)))
    p3 = (pp[:, :-2, :-2] + pp[:, :-2, 1:-1] + pp[:, :-2, 2:]
          + pp[:, 1:-1, :-2] + pp[:, 1:-1, 1:-1] + pp[:, 1:-1, 2:]
          + pp[:, 2:, :-2] + pp[:, 2:, 1:-1] + pp[:, 2:, 2:])
    p3_pk = np.where(half_pk[None], p3, 0.0)

    n = len(t)
    w_half = mid + 1
    flat = p3_pk.reshape(n, -1)
    idx1 = np.argmax(flat, axis=1)
    e1 = flat[np.arange(n), idx1]
    keep = (2.0 * e1) >= (peak_frac_thr * tot_ac)
    if not keep.any():
        return mask

    p3_k = p3_pk[keep]
    idx1_k = idx1[keep]
    e1_k = e1[keep]
    tot_k = tot_ac[keep]
    cidx_k = cand_idx[keep]
    nk = len(e1_k)

    y1, x1 = np.divmod(idx1_k, w_half)
    fy1 = (y1 - mid).astype("f4")
    fx1 = x1.astype("f4")
    n1 = np.hypot(fy1, fx1) + 1e-6

    dfy = fy[None] - fy1[:, None, None]
    dfx = fx[None] - fx1[:, None, None]
    dist2 = dfy * dfy + dfx * dfx
    cos_ang = np.abs(fy[None] * fy1[:, None, None] + fx[None] * fx1[:, None, None]) / (rad[None] * n1[:, None, None] + 1e-6)
    valid2 = half_pk[None] & (dist2 >= 12.25) & (cos_ang <= 0.65)
    flat2 = np.where(valid2, p3_k, 0.0).reshape(nk, -1)
    idx2 = np.argmax(flat2, axis=1)
    e2 = flat2[np.arange(nk), idx2]

    y2, x2 = np.divmod(idx2, w_half)
    fy2 = (y2 - mid).astype("f4")
    fx2 = x2.astype("f4")
    n2 = np.hypot(fy2, fx2) + 1e-6
    freq_bal = (n2 >= 0.45 * n1) & (n2 <= 2.25 * n1)

    frac = (e1_k + e2) / tot_k
    bal = e2 / (e1_k + 1e-12)
    hit = (frac >= peak_frac_thr) & (bal >= ratio_thr) & freq_bal
    if hit.any():
        p_k = power[keep]
        for j in np.flatnonzero(hit):
            pf = p_k[j]
            dy1, dx1 = int(fy1[j]), int(fx1[j])
            dy2, dx2 = int(fy2[j]), int(fx2[j])
            eh = 0.0
            for cy, cx in ((dy1 + dy2, dx1 + dx2), (dy1 - dy2, dx1 - dx2), (2 * dy1, 2 * dx1), (2 * dy2, 2 * dx2)):
                if cx < 0:
                    cy, cx = -cy, -cx
                r_c, c_c = mid + cy, cx
                if 0 <= r_c < ws and 0 <= c_c < w_half:
                    r0, r1 = max(0, r_c - 1), min(ws, r_c + 2)
                    c0, c1 = max(0, c_c - 1), min(w_half, c_c + 2)
                    eh += float(pf[r0:r1, c0:c1].sum())
            if eh / (float(e1_k[j] + e2[j]) + 1e-12) > 0.25:
                hit[j] = False
    for r, c in cidx_k[hit]:
        mask[r, c] = True
    return mask


def _checker_fft_mask(y: np.ndarray) -> np.ndarray:
    """3-scale (`1x / 2x / 4x`) 2D Fourier checkerboard detector mapped onto the `25 x 40` tile grid."""
    y1 = np.ascontiguousarray(y, dtype="f4")
    out = np.zeros((25, 40), dtype=bool)
    m1 = _fft_checker_tiles(y1, 64, 24, r2_p3=10, r2_pk=13, peak_frac_thr=0.36, ratio_thr=0.58)
    for r, c in np.argwhere(m1):
        out[min(24, r + 1), min(39, c + 1)] = True
    y2 = np.ascontiguousarray(y1.reshape(300, 2, 480, 2).mean((1, 3)), dtype="f4")
    m2 = _fft_checker_tiles(y2, 64, 12, r2_p3=10, r2_pk=13, peak_frac_thr=0.36, ratio_thr=0.58)
    for r, c in np.argwhere(m2):
        out[min(24, r + 2), min(39, c + 2)] = True
    y4 = np.ascontiguousarray(y2.reshape(150, 2, 240, 2).mean((1, 3)), dtype="f4")
    m3 = _fft_checker_tiles(y4, 64, 6, r2_p3=8, r2_pk=12, peak_frac_thr=0.42, ratio_thr=0.70)
    for r, c in np.argwhere(m3):
        tr = min(24, int(round((r * 6 + 32) * 4 / 24)))
        tc = min(39, int(round((c * 6 + 32) * 4 / 24)))
        out[tr, tc] = True
    return out


def _localize_texture_defect(im: np.ndarray) -> tuple[str | None, list[int] | None, int, int, list[int] | None]:
    """Detect localized single-prop `missing_magenta` (shadow + AgX aware, neon-pink safe)
    or rotation/scale/perspective-invariant 2D Fourier `checkerboard_uv` on a 25x40 tile grid.
    """
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    chk_mask = _checker_fft_mask(y)
    n_chk, box_chk = _largest_tile_component(chk_mask)
    mx = np.maximum(r, b)
    mn = np.minimum(r, b)
    mag_pure = (r > 0.28) & (b > 0.24) & (mn >= 0.76 * mx) & (g <= 0.52 * mn) & ((mn - g) >= 0.18)
    mag_agx = (r > 0.86) & (b > 0.75) & (b >= 0.76 * r) & ((r - g) > 0.20) & ((b - g) > 0.09)
    t_mag = (mag_pure | mag_agx).reshape(25, 24, 40, 24).mean((1, 3))
    n_mag, box_mag = _largest_tile_component((t_mag >= 0.65) & (~chk_mask))
    if n_mag >= 6:
        return "missing_magenta", box_mag, n_mag, n_chk, box_chk
    if n_chk >= 3:
        return "checkerboard_uv", box_chk, n_chk, n_chk, box_chk
    return None, None, 0, n_chk, box_chk


def texture_audit(image, weights: str | Path = WEIGHTS) -> dict:
    """Reference-free material/texture defect audit on CPU (1.7 KB trained head).

    Classifies full-scene and single-prop `clean`, `missing_magenta` (shadowed non-emissive
    & AgX bright, neon-pink safe), `checkerboard_uv` (3-scale 2D Fourier theorem with
    even-harmonic guard against masonry, brick, railings, and window grids), and
    `untextured_clay`, with `0..100` `quality_score` and pixel `bbox`.
    """
    pil = load_frame(image)
    im = np.asarray(pil, "f4") / 255.0
    head = _load_texture_head(weights)
    x = texture_features(pil)
    logits = ((x - head["mu"]) / head["sd"]) @ head["W"] + head["b"]
    exp = np.exp(logits - logits.max())
    probs = exp / exp.sum()
    classes = head["classes"]
    order = np.argsort(-logits, kind="stable")
    pred = classes[int(order[0])]
    clean_idx = classes.index("clean") if "clean" in classes else 0
    q_score = round(float(100.0 * probs[clean_idx]), 2)
    loc_cls, bbox, _, n_chk, box_chk = _localize_texture_defect(im)
    if pred == "checkerboard_uv" and n_chk < 2:
        pred = classes[int(order[1])]
    if loc_cls is not None and pred in ("clean", "untextured_clay"):
        return dict(
            status="defect",
            predicted=loc_cls,
            localized=True,
            bbox=bbox,
            quality_score=round(min(q_score, 15.0), 2),
            probabilities={c: round(float(p), 4) for c, p in zip(classes, probs)},
        )
    return dict(
        status="ok" if pred == "clean" else "defect",
        predicted=pred,
        localized=False,
        bbox=box_chk if pred == "checkerboard_uv" else (bbox if pred == loc_cls else None),
        quality_score=q_score,
        probabilities={c: round(float(p), 4) for c, p in zip(classes, probs)},
    )


def audit_frame(frame, reference=None, *, fog_tau: float = 0.035, exp_tau: float = 0.15,
                contrast_tau: float = 0.08, tone_tau: float = 0.08,
                weights: str | Path = WEIGHTS) -> dict:
    """CPU-only multi-layer scene audit (lighting health + texture; + defects/exposure/contrast/fog/tone with reference)."""
    cur = load_frame(frame)
    health = light_health(cur)
    tex = texture_audit(cur, weights=weights)
    issues = []
    out = dict(light_health=health, texture=tex)
    if health["status"] != "ok":
        issues.append("light_health")
    if tex["status"] != "ok":
        issues.append(f"texture:{tex['predicted']}")
    if reference is not None:
        ref = load_frame(reference)
        defects = detect_defects(ref, cur)
        exp = recommend_exposure(ref, cur, tau=exp_tau)
        cnt = recommend_contrast(ref, cur, tau=contrast_tau)
        fog = recommend_fog(ref, cur, tau=fog_tau)
        tone_r = recommend_tone(ref, cur, tau=tone_tau)
        out.update(defects=defects, exposure=exp, contrast=cnt, fog=fog, tone=tone_r)
        if defects["status"] != "ok":
            issues.insert(0, f"defect:{defects['defect_type']}")
        if exp["step"] != 0:
            issues.append("exposure")
        if cnt["step"] != 0:
            issues.append("contrast")
        if fog["step"] != 0:
            issues.append("fog")
        if tone_r["step"] != 0:
            issues.append("tone")
    has_defect = any(i.startswith(("defect:", "texture:")) for i in issues)
    out["issues"] = issues
    out["status"] = "defect" if has_defect else ("warning" if issues else "ok")
    return out


def _head_module():
    import torch.nn as nn

    class Head(nn.Module):
        def __init__(self, cin=1167, hidden=256, context=True):
            super().__init__()
            self.context = context
            self.a = nn.Sequential(nn.Conv2d(cin, hidden, 1), nn.GELU(), nn.Dropout2d(.1))
            if context:
                self.b1 = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU())
                self.b2 = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2), nn.GELU())
            else:
                self.b1 = nn.Sequential(nn.Conv2d(hidden, hidden, 1), nn.GELU())
            self.o = nn.Conv2d(hidden, 6, 1)

        def forward(self, x):
            x = self.a(x)
            x = x + self.b1(x)
            if self.context:
                x = x + self.b2(x)
            return self.o(x)

    return Head


class SceneToneMatch:
    def __init__(self, weights: str | Path = WEIGHTS, dino: str | None = None, device: str | None = None):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoModel

        self.torch = torch
        w = Path(weights)
        self.cfg = json.loads((w / "config.json").read_text())
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dino = AutoModel.from_pretrained(dino or self.cfg["dino_model"], attn_implementation="eager").eval().to(self.device)
        hc = self.cfg["head"]
        self.head = _head_module()(hc["in_channels"], hc["hidden"], hc["context"])
        self.head.load_state_dict(load_file(str(w / "head.safetensors")))
        self.head.eval().to(self.device)
        n = np.load(w / "head_norm.npz")
        self.mu, self.sd = n["mu"], n["sd"]
        self.weights_dir = w
        t = np.load(w / "tone.npz")
        self.tone_w = {k: t[k].astype("f8") for k in t.files}

    # ---------- features
    def _dino(self, im: Image.Image) -> np.ndarray:
        torch = self.torch
        a = (np.asarray(im.resize(tuple(self.cfg["dino_input"]), Image.Resampling.BICUBIC), "f4") / 255. - MEAN) / STD
        x = torch.from_numpy(a[None]).permute(0, 3, 1, 2).contiguous().to(self.device)
        with torch.inference_mode():
            hs = self.dino(pixel_values=x, output_hidden_states=True).hidden_states
            f = torch.cat([hs[i][:, 1:] for i in self.cfg["dino_layers"]], dim=2)
        return f[0].float().cpu().numpy().astype("f2").astype("f4")      # (1440, 1152)

    @staticmethod
    def _tile_stats(im: Image.Image) -> np.ndarray:
        a = np.asarray(im.resize(FRAME, Image.Resampling.LANCZOS), "f4") / 255.
        t = a.reshape(30, 20, 48, 20, 3)
        mean = t.mean((1, 3))
        std = np.sqrt(np.maximum(0, (t ** 2).mean((1, 3)) - mean ** 2))
        y, x = np.mgrid[-1:1:30j, -1:1:48j].astype("f4")
        g = mean @ LUMA
        dx, dy = np.gradient(g)
        return np.dstack([mean, std, y, x, np.abs(x), x ** 2, y ** 2, x * y, abs(dx), abs(dy), g]).reshape(1440, -1)

    def segment(self, image) -> dict:
        """Per-tile surface class and depth band on the 30 x 48 grid."""
        torch = self.torch
        im = load_frame(image)
        z = np.concatenate([self._dino(im), self._tile_stats(im)], 1)
        z = (z - self.mu) / self.sd
        x = torch.from_numpy(z.reshape(1, 30, 48, -1).transpose(0, 3, 1, 2).copy()).to(self.device)
        with torch.inference_mode():
            out = self.head(x)[0].float().cpu().numpy()
        return dict(classes=out[:3].argmax(0), depth=out[3:].argmax(0), logits=out)

    @staticmethod
    def _tiles(a):
        lum = a @ LUMA
        ok = (lum > .03) & (lum < .85) & ~((a[..., 0] > .9) & (a[..., 1] > .7))
        n = ok.reshape(30, 20, 48, 20).sum((1, 3))
        s = (a * ok[..., None]).reshape(30, 20, 48, 20, 3).sum((1, 3))
        return (s / np.maximum(n, 1)[..., None]).reshape(1440, 3), (n >= 40).reshape(1440)

    @staticmethod
    def _global(a, e=.02):
        lum = a @ LUMA
        ok = (lum > .03) & (lum < .85) & ~((a[..., 0] > .9) & (a[..., 1] > .7))
        if not ok.any():
            return np.zeros(27, "f4")
        r, g, b = [a[..., i][ok] + e for i in range(3)]
        l = lum[ok]
        rows = []
        for q in (np.log(r / b), np.log(g / b), np.log(r / g)):
            rows += [q.mean(), *np.percentile(q, [10, 25, 50, 75, 90])]
            for lo, hi in ((0, .25), (.25, .5), (.5, 1)):
                k = (l >= lo) & (l < hi)
                rows.append(q[k].mean() if k.sum() > 20 else q.mean())
        return np.array(rows, "f4")

    def _bands(self, a, band, e=.02):
        m, v = self._tiles(a)
        q = np.column_stack([np.log((m[:, 0] + e) / (m[:, 2] + e)), np.log((m[:, 1] + e) / (m[:, 2] + e)),
                             np.log((m[:, 0] + e) / (m[:, 1] + e)), m @ LUMA])
        allm = q[v].mean(0) if v.any() else np.zeros(4, "f4")
        per = [q[v & (band == b)].mean(0) if (v & (band == b)).sum() >= 3 else allm for b in range(3)]
        frac = [float((v & (band == b)).mean()) for b in range(3)]
        return np.concatenate([*per, per[2] - per[0], per[1] - per[0], frac]).astype("f4")

    def _base_tone(self, a: np.ndarray, band: np.ndarray) -> float:
        x = np.concatenate([self._global(a), self._bands(a, band)]).astype("f8")
        w = self.tone_w
        return float(((x - w["mu"]) / w["sd"]) @ w["w"] + w["b"])

    @staticmethod
    def _dark_lower_ratio(a: np.ndarray) -> tuple[float, float]:
        lower = a[240:, :, ::2]
        valid = (lower.min(2) > .025) & (lower.max(2) < .95)
        rb = lower[valid].astype("f8")
        if len(rb):
            lin = np.where(rb <= .04045, rb / 12.92, ((rb + .055) / 1.055) ** 2.4)
            ratio = float(np.median(np.log(lin[:, 0] / lin[:, 1])) / .742)
        else:
            ratio = 0.0
        return ratio, float(np.mean(a[240:]))

    def tone(self, image, depth: np.ndarray | None = None) -> float:
        """Tone value: about -1 cold blue, 0 neutral, +1 warm amber."""
        im = load_frame(image)
        band = (self.segment(im)["depth"] if depth is None else depth).reshape(1440)
        a = np.asarray(im, "f4") / 255.
        base = self._base_tone(a, band)
        tc = self.cfg["tone"]
        mix_max = float(tc.get("dark_mix", 0.0))
        if mix_max <= 0.0:
            return base
        ratio, a_mean = self._dark_lower_ratio(a)
        dark = float(np.clip((float(tc.get("dark_thresh", 0.25)) - a_mean) / float(tc.get("dark_span", 0.15)), 0.0, 1.0))
        mix = mix_max * dark
        return float((1.0 - mix) * base + mix * ratio)

    # ---------- calibration for a new game
    def calibrate(self, frames) -> dict:
        """Measure the tone step of a new game and scale the decision threshold to it.

        frames: 10 to 15 ordinary frames of the game from different cameras (not used again for testing).
        Each frame gets one synthetic step colder and warmer (grade_frame); the median shift of the
        tone value is the game's step size s. The threshold becomes tau * s. Call set_tau(result["tau"])
        to use it. Only valid when the reference comes from the same camera and geometry.
        """
        d = []
        for f in frames:
            b = load_frame(f)
            t0 = self.tone(b)
            d += [abs(self.tone(grade_frame(b, 1)) - t0), abs(t0 - self.tone(grade_frame(b, -1)))]
        if not d:
            raise ValueError("calibrate needs at least one frame")
        s = float(np.median(d))
        base = self.cfg["tone"].get("tau_package", self.cfg["tone"]["tau"])
        return dict(step=round(s, 4), tau_package=base, tau=round(base * s, 4), frames=len(d) // 2,
                    step_p10_p90=[round(float(np.percentile(d, 10)), 4), round(float(np.percentile(d, 90)), 4)])

    def set_tau(self, tau: float) -> None:
        """Use a calibrated threshold in recommend and correct (same-camera references only)."""
        self.cfg["tone"].setdefault("tau_package", self.cfg["tone"]["tau"])
        self.cfg["tone"]["tau"] = float(tau)

    def _fog_kw(self) -> dict:
        fc = self.cfg.get("fog", {})
        return dict(
            patch=int(fc.get("patch", 12)),
            r_min=float(fc.get("r_min", 0.95)),
            sd_min=float(fc.get("sd_min", 0.003)),
            min_patches=int(fc.get("min_patches", 20)),
            clip_lo=float(fc.get("clip_lo", 0.015)),
            clip_hi=float(fc.get("clip_hi", 0.985)),
        )

    def set_fog_tau(self, tau: float) -> None:
        """Override the decision threshold used by recommend_fog and correct_fog."""
        self.cfg.setdefault("fog", {})["tau"] = float(tau)

    def recommend_fog(self, reference, current) -> dict:
        """One-shot fog advice for a same-camera reference and current frame."""
        tau = float(self.cfg.get("fog", {}).get("tau", 0.035))
        return recommend_fog(reference, current, tau=tau, **self._fog_kw())

    def correct_fog(self, reference, render, start: int, levels=(0, 1, 2), preserved=None) -> dict:
        """Closed-loop fog correction for same-camera frames."""
        fc = self.cfg.get("fog", {})
        tau = float(fc.get("tau", 0.035))
        max_steps = int(fc.get("max_steps", 2))
        return correct_fog(reference, render, start, levels=levels, preserved=preserved,
                           tau=tau, max_steps=max_steps, **self._fog_kw())

    def _light_kw(self, section: str) -> dict:
        lc = self.cfg.get(section, {})
        return dict(
            patch=int(lc.get("patch", 12)),
            r_min=float(lc.get("r_min", 0.95)),
            sd_min=float(lc.get("sd_min", 0.003)),
            min_patches=int(lc.get("min_patches", 20)),
            clip_lo=float(lc.get("clip_lo", 0.015)),
            clip_hi=float(lc.get("clip_hi", 0.985)),
            min_align_ratio=float(lc.get("min_align_ratio", 0.10)),
        )

    def set_exposure_tau(self, tau: float) -> None:
        """Override the decision threshold used by recommend_exposure and correct_exposure."""
        self.cfg.setdefault("exposure", {})["tau"] = float(tau)

    def recommend_exposure(self, reference, current) -> dict:
        """One-shot exposure advice for a same-camera reference and current frame."""
        tau = float(self.cfg.get("exposure", {}).get("tau", 0.15))
        return recommend_exposure(reference, current, tau=tau, **self._light_kw("exposure"))

    def correct_exposure(self, reference, render, start: int, levels=(0, 1, 2), preserved=None) -> dict:
        """Closed-loop exposure correction for same-camera frames."""
        ec = self.cfg.get("exposure", {})
        return correct_exposure(reference, render, start, levels=levels, preserved=preserved,
                                tau=float(ec.get("tau", 0.15)), max_steps=int(ec.get("max_steps", 2)),
                                **self._light_kw("exposure"))

    def set_contrast_tau(self, tau: float) -> None:
        """Override the decision threshold used by recommend_contrast and correct_contrast."""
        self.cfg.setdefault("contrast", {})["tau"] = float(tau)

    def recommend_contrast(self, reference, current) -> dict:
        """One-shot contrast advice for a same-camera reference and current frame."""
        tau = float(self.cfg.get("contrast", {}).get("tau", 0.08))
        return recommend_contrast(reference, current, tau=tau, **self._light_kw("contrast"))

    def correct_contrast(self, reference, render, start: int, levels=(0, 1, 2), preserved=None) -> dict:
        """Closed-loop contrast correction for same-camera frames."""
        cc = self.cfg.get("contrast", {})
        return correct_contrast(reference, render, start, levels=levels, preserved=preserved,
                                tau=float(cc.get("tau", 0.08)), max_steps=int(cc.get("max_steps", 2)),
                                **self._light_kw("contrast"))

    def set_pairwise_tone_tau(self, tau: float) -> None:
        """Override the decision threshold used by calibration-free recommend_tone and correct_tone."""
        self.cfg.setdefault("tone_pairwise", {})["tau"] = float(tau)

    def recommend_tone(self, reference, current) -> dict:
        """One-shot calibration-free tone advice for a same-camera reference and current frame."""
        tau = float(self.cfg.get("tone_pairwise", {}).get("tau", 0.08))
        return recommend_tone(reference, current, tau=tau, **self._light_kw("tone_pairwise"))

    def correct_tone(self, reference, render, start: int, levels=(0, 1, 2), preserved=None) -> dict:
        """Closed-loop calibration-free tone correction for same-camera frames."""
        tc = self.cfg.get("tone_pairwise", {})
        return correct_tone(reference, render, start, levels=levels, preserved=preserved,
                            tau=float(tc.get("tau", 0.08)), max_steps=int(tc.get("max_steps", 2)),
                            **self._light_kw("tone_pairwise"))

    @staticmethod
    def light_health(image) -> dict:
        """Reference-free single-frame lighting diagnostics on CPU (~2 ms)."""
        return light_health(image)

    @staticmethod
    def detect_defects(reference, current, **kw) -> dict:
        """Detect 3D geometry, local light, camera shift, and broken-frame defects on CPU (~8 ms)."""
        return detect_defects(reference, current, **kw)

    def composition_audit(self, image, seg: dict | None = None) -> dict:
        """Reference-free framing and depth-layering audit reusing `segment()` (0 KB extra weights)."""
        im = load_frame(image)
        return composition_audit(im, self.segment(im) if seg is None else seg)

    def texture_audit(self, image) -> dict:
        """Reference-free material/texture defect audit on CPU (~15 ms, 1.7 KB head)."""
        return texture_audit(image, weights=self.weights_dir)

    def _l12(self, im: Image.Image) -> np.ndarray:
        f = self._dino(im)[:, 768:]
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)

    @staticmethod
    def _dominant_labels(seg: dict, block) -> dict:
        c_lbls = ("ground", "prop", "structure")
        d_lbls = ("near", "mid", "far")
        return {
            "class": c_lbls[int(np.bincount(seg["classes"][block].ravel()).argmax())],
            "depth": d_lbls[int(np.bincount(seg["depth"][block].ravel()).argmax())],
        }

    def visual_match(self, reference, current) -> dict:
        """Cross-domain 3D geometry & layout fidelity between a reference concept/render and a frame (0 KB extra weights).

        Returns a `0..100` `match_score`, `3x3` regional scores, and the 2 `weakest_regions`
        with exact pixel `bbox` and dominant surface/depth differences (`ref_dominant` vs `cur_dominant`).
        """
        ref, cur = load_frame(reference), load_frame(current)
        f_ref, f_cur = self._l12(ref), self._l12(cur)
        seg_ref, seg_cur = self.segment(ref), self.segment(cur)
        sim = (f_ref * f_cur).sum(1).reshape(30, 48)
        cls_eq = seg_ref["classes"] == seg_cur["classes"]
        dep_eq = seg_ref["depth"] == seg_cur["depth"]

        def measure(block) -> dict:
            sp = float(sim[block].mean())
            cm = float(cls_eq[block].mean())
            dm = float(dep_eq[block].mean())
            score = min(100.0, 100.0 * (0.55 * max(0.0, sp) + 0.25 * cm + 0.20 * dm))
            return dict(score=round(score, 2), sp=round(sp, 4), cls_m=round(cm, 4), dep_m=round(dm, 4))

        regions = []
        for i, row in enumerate(("top", "mid", "bot")):
            for j, col in enumerate(("left", "center", "right")):
                block = np.s_[i * 10:(i + 1) * 10, j * 16:(j + 1) * 16]
                regions.append(dict(
                    name=f"{row}-{col}",
                    **measure(block),
                    bbox=[320 * j, 200 * i, 320 * (j + 1), 200 * (i + 1)],
                    ref_dominant=self._dominant_labels(seg_ref, block),
                    cur_dominant=self._dominant_labels(seg_cur, block),
                ))
        overall = measure(np.s_[:, :])
        return dict(
            match_score=overall["score"],
            spatial_similarity=overall["sp"],
            layout_class_match=overall["cls_m"],
            layout_depth_match=overall["dep_m"],
            regions=regions,
            weakest_regions=sorted(regions, key=lambda r: r["score"])[:2],
        )

    def camera_diversity(self, frames, names: list[str] | None = None, threshold: float | None = None) -> dict:
        """Check viewpoint diversity across multiple showcase cameras (0 KB extra weights).

        Flags near-duplicate camera angles (`redundancy = 0.5 * dino_l12 + 0.5 * luma48x30 >= threshold`).
        """
        thr = float(self.cfg.get("camera_diversity", {}).get("threshold", 0.72) if threshold is None else threshold)
        items = list(frames)
        if names is None:
            names = [Path(f).name if isinstance(f, (str, Path)) else f"frame_{i}" for i, f in enumerate(items)]
        loaded = [load_frame(f) for f in items]
        feats = [self._l12(im) for im in loaded]
        lumas = []
        for im in loaded:
            x = np.asarray(im.convert("L").resize((48, 30), Image.Resampling.BILINEAR), dtype="f8").ravel()
            u = x - x.mean()
            lumas.append((x, u, float(np.linalg.norm(u))))
        pairs = []
        for i in range(len(loaded)):
            for j in range(i + 1, len(loaded)):
                s12 = float((feats[i] * feats[j]).sum(1).mean())
                xi, ui, ni = lumas[i]
                xj, uj, nj = lumas[j]
                denom = ni * nj
                sl = float(ui @ uj / denom) if denom else float(np.array_equal(xi, xj))
                red = 0.5 * s12 + 0.5 * sl
                pairs.append(dict(
                    a=names[i], b=names[j],
                    s12=round(s12, 4), luma_corr=round(sl, 4),
                    redundancy=round(red, 4), redundant=bool(red >= thr),
                ))
        pairs.sort(key=lambda r: -r["redundancy"])
        redundant_pairs = [p for p in pairs if p["redundant"]]
        max_red = pairs[0]["redundancy"] if pairs else 0.0
        div_score = round(100.0 * max(0.0, 1.0 - max_red), 2)
        return dict(
            cameras=len(loaded),
            threshold=thr,
            max_redundancy=max_red,
            diversity_score=div_score,
            redundant_pairs=redundant_pairs,
            pairs=pairs,
            status="warning" if redundant_pairs else "ok",
        )

    def audit(self, frame, reference=None) -> dict:
        """Full 4-layer scene audit (lighting health + composition + texture; + defects/exposure/contrast/fog/tone with reference)."""
        cur = load_frame(frame)
        seg = self.segment(cur)
        fc = self.cfg.get("fog", {})
        ec = self.cfg.get("exposure", {})
        cc = self.cfg.get("contrast", {})
        tc = self.cfg.get("tone_pairwise", {})
        out = audit_frame(
            cur, reference,
            fog_tau=float(fc.get("tau", 0.035)),
            exp_tau=float(ec.get("tau", 0.15)),
            contrast_tau=float(cc.get("tau", 0.08)),
            tone_tau=float(tc.get("tau", 0.08)),
            weights=self.weights_dir,
        )
        comp = composition_audit(cur, seg)
        out["composition"] = comp
        if comp["status"] != "ok":
            out["issues"].append("composition")
        has_defect = any(i.startswith(("defect:", "texture:")) for i in out["issues"])
        out["status"] = "defect" if has_defect else ("warning" if out["issues"] else "ok")
        return out

    # ---------- decisions
    def recommend(self, reference, current) -> dict:
        """One-shot advice. Reference should come from the same game world as the current frame."""
        ref, cur = self.tone(reference), self.tone(current)
        d = ref - cur
        tau = self.cfg["tone"]["tau"]
        step = 0 if abs(d) < tau else (1 if d > 0 else -1)
        return dict(reference=round(ref, 3), current=round(cur, 3), difference=round(d, 3),
                    step=step, action={0: "keep", 1: "one step warmer", -1: "one step cooler"}[step])

    def correct(self, reference, render, start: int, levels=(0, 1, 2), preserved=None) -> dict:
        """Closed-loop correction.

        render(level) -> image of the same camera and geometry at a tone level (levels ordered cold to warm).
        preserved(level) -> optional bool check that lights and geometry are untouched.
        Takes at most `max_steps` single-level steps. A step is kept only if the tone distance to the
        reference shrinks and `preserved` passes; otherwise everything is reverted to `start`.
        """
        tau = self.cfg["tone"]["tau"]
        ref = self.tone(reference)
        cache = {}

        def est(level):
            if level not in cache:
                cache[level] = self.tone(render(level))
            return cache[level]

        g, steps = start, []
        for _ in range(self.cfg["tone"]["max_steps"]):
            d = ref - est(g)
            if abs(d) < tau:
                break
            s = 1 if d > 0 else -1
            if g + s not in levels:
                return dict(level=start, steps=[], status="stop: boundary", reference=round(ref, 3))
            if (preserved is not None and not preserved(g + s)) or abs(ref - est(g + s)) >= abs(d):
                return dict(level=start, steps=[], status="reverted", reference=round(ref, 3))
            steps.append(s)
            g += s
        return dict(level=g, steps=steps, status="done", reference=round(ref, 3),
                    estimates={k: round(v, 3) for k, v in cache.items()})
