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


def fog_delta(before, after, *, patch: int = 12, r_min: float = 0.95, sd_min: float = 0.003,
              min_patches: int = 20, clip_lo: float = 0.015, clip_hi: float = 0.985) -> tuple[float, bool]:
    """Compare fog density between two same-camera frames without weights or calibration.

    Uses the Koschmieder patch contrast ratio: inside an unclipped, constant-depth patch where
    `after` and `before` are strongly correlated (r >= r_min), `log(sd_before / sd_after)` measures
    the change in optical depth independently of airlight brightness.

    Returns `(delta, aligned)`. Positive `delta` means `after` is foggier than `before`.
    Returns `(0.0, False)` when fewer than two RGB channels have enough aligned patches (e.g.
    different cameras or moved geometry), and `(0.0, True)` when channels move in opposite
    directions (a colour/tone shift rather than fog). Runs on CPU in a few milliseconds.
    """
    im1 = np.asarray(load_frame(before), "f4") / 255.0
    im2 = np.asarray(load_frame(after), "f4") / 255.0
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
    delta = sum(d * n for d, n in valid) / sum(n for _, n in valid)
    return float(delta), True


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


def exposure_delta(before, after, *, patch: int = 12, r_min: float = 0.95, sd_min: float = 0.003,
                   min_patches: int = 20, clip_lo: float = 0.015, clip_hi: float = 0.985,
                   min_align_ratio: float = 0.10) -> tuple[float, bool]:
    """Compare linear-light exposure (in EV) between two same-camera frames without calibration.

    Positive `delta` means `after` is brighter than `before`. Immune to colour-tone, fog, and
    global-contrast shifts. Returns `(0.0, False)` when fewer than two RGB channels align.
    """
    ch = _patch_light_stats(before, after, patch=patch, r_min=r_min, sd_min=sd_min,
                            min_patches=min_patches, clip_lo=clip_lo, clip_hi=clip_hi,
                            min_align_ratio=min_align_ratio)
    if sum(s["valid"] for s in ch) < 2:
        return 0.0, False
    if _channel_tone_opposing(ch, "ml", 0.05, 0.08):
        return 0.0, True
    ml, sl, sl_ml, e05, iqr = _channel_weighted(ch, "ml", "sl", "sl_ml", "e05", "ls_iqr")
    if (ml * sl <= 0.0 or ml * e05 <= 0.0 or abs(sl_ml) > 0.45 * max(abs(ml), abs(sl), 0.12)
            or iqr > 0.50 * abs(ml)):
        return 0.0, True
    return float(ml), True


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


def light_health(image) -> dict:
    """Reference-free single-frame lighting diagnostics on CPU (~2 ms)."""
    im = np.asarray(load_frame(image), "f4") / 255.0
    weights = np.array([0.2126, 0.7152, 0.0722], "f4")
    lum = im @ weights
    lin = _srgb_to_linear(im) @ weights
    median = float(np.median(lum))
    shadows = float((lum < 0.02).mean())
    highlights = float((lum > 0.98).mean())
    low, mid, high = np.percentile(lin, [5, 50, 95])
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
        shadow_crush=round(shadows, 4),
        highlight_clip=round(highlights, 4),
        dynamic_range_ev=round(math.log2((float(high) + 1e-4) / (float(low) + 1e-4)), 4),
        contrast_std=round(std, 4),
        flags=flags,
        status="warning" if flags else "ok",
    )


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

    @staticmethod
    def light_health(image) -> dict:
        """Reference-free single-frame lighting diagnostics on CPU (~2 ms)."""
        return light_health(image)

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
