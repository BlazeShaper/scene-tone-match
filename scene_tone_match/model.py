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


_SHIFT_HANN_2X: np.ndarray | None = None


def _bilinear_shift(im: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Shift `H x W` or `H x W x C` array so `out[y, x] = im[y + dy, x + dx]` using fast edge-padded slices."""
    h, w = im.shape[:2]
    iy = int(math.floor(dy))
    ix = int(math.floor(dx))
    fy = float(dy - iy)
    fx = float(dx - ix)
    pad = max(abs(iy), abs(ix)) + 2
    if im.ndim == 2:
        p = np.pad(im, ((pad, pad), (pad, pad)), mode="edge")
        y0, x0 = pad + iy, pad + ix
        return ((1.0 - fy) * (1.0 - fx) * p[y0:y0 + h, x0:x0 + w]
                + (1.0 - fy) * fx * p[y0:y0 + h, x0 + 1:x0 + 1 + w]
                + fy * (1.0 - fx) * p[y0 + 1:y0 + 1 + h, x0:x0 + w]
                + fy * fx * p[y0 + 1:y0 + 1 + h, x0 + 1:x0 + 1 + w]).astype("f4")
    p = np.pad(im, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    y0, x0 = pad + iy, pad + ix
    return ((1.0 - fy) * (1.0 - fx) * p[y0:y0 + h, x0:x0 + w, :]
            + (1.0 - fy) * fx * p[y0:y0 + h, x0 + 1:x0 + 1 + w, :]
            + fy * (1.0 - fx) * p[y0 + 1:y0 + 1 + h, x0:x0 + w, :]
            + fy * fx * p[y0 + 1:y0 + 1 + h, x0 + 1:x0 + 1 + w, :]).astype("f4")


def _estimate_micro_shift(l1: np.ndarray, l2: np.ndarray, max_shift: int = 6) -> tuple[float, float, float]:
    """Estimate subpixel camera translation `(dy, dx)` of `l2` relative to `l1` within `+/-max_shift` px.

    Uses 2x-decimated Hann-windowed 2D phase correlation (immune to global exposure/contrast/fog scale)
    followed by 1D parabolic subpixel refinement on the interior crop.
    """
    global _SHIFT_HANN_2X
    if _SHIFT_HANN_2X is None:
        _SHIFT_HANN_2X = (np.hanning(300).astype("f4")[:, None] * np.hanning(480).astype("f4")[None, :])
    a = (l1.reshape(300, 2, 480, 2).mean((1, 3)) - float(l1.mean())) * _SHIFT_HANN_2X
    b = (l2.reshape(300, 2, 480, 2).mean((1, 3)) - float(l2.mean())) * _SHIFT_HANN_2X
    cross = np.fft.rfft2(b) * np.conj(np.fft.rfft2(a))
    cross /= np.abs(cross) + 1e-8
    cc = np.fft.fftshift(np.fft.irfft2(cross, s=(300, 480)).astype("f4"))
    rad = (max_shift + 1) // 2 + 1
    win = cc[150 - rad:150 + rad + 1, 240 - rad:240 + rad + 1]
    iy, ix = np.unravel_index(int(np.argmax(win)), win.shape)
    pk = float(win[iy, ix])
    sy, sx = float(iy - rad), float(ix - rad)
    if 0 < iy < win.shape[0] - 1:
        v0, v1, v2 = float(win[iy - 1, ix]), pk, float(win[iy + 1, ix])
        den = v0 - 2.0 * v1 + v2
        if abs(den) > 1e-8:
            sy += 0.5 * (v0 - v2) / den
    if 0 < ix < win.shape[1] - 1:
        v0, v1, v2 = float(win[iy, ix - 1]), pk, float(win[iy, ix + 1])
        den = v0 - 2.0 * v1 + v2
        if abs(den) > 1e-8:
            sx += 0.5 * (v0 - v2) / den
    dy, dx = 2.0 * sy, 2.0 * sx
    if abs(dy) > max_shift + 0.5 or abs(dx) > max_shift + 0.5 or pk < 0.06:
        return 0.0, 0.0, 0.0
    dy = float(np.clip(dy, -max_shift, max_shift))
    dx = float(np.clip(dx, -max_shift, max_shift))

    # Fast full-res parabolic refinement on 2x-strided interior slice (~2 ms)
    m = max_shift + 4
    h, w = l1.shape
    ref_c = l1[m:h - m:2, m:w - m:2]
    rc = ref_c - float(ref_c.mean())
    rn = float(np.sqrt((rc * rc).sum())) + 1e-12
    pad = max_shift + 2
    p2 = np.pad(l2, ((pad, pad), (pad, pad)), mode="edge")

    def score(ty: float, tx: float) -> float:
        i_y, i_x = int(math.floor(ty)), int(math.floor(tx))
        f_y, f_x = float(ty - i_y), float(tx - i_x)
        y0, y1 = pad + m + i_y, pad + h - m + i_y
        x0, x1 = pad + m + i_x, pad + w - m + i_x
        s = ((1.0 - f_y) * (1.0 - f_x) * p2[y0:y1:2, x0:x1:2]
             + (1.0 - f_y) * f_x * p2[y0:y1:2, x0 + 1:x1 + 1:2]
             + f_y * (1.0 - f_x) * p2[y0 + 1:y1 + 1:2, x0:x1:2]
             + f_y * f_x * p2[y0 + 1:y1 + 1:2, x0 + 1:x1 + 1:2])
        sc = s - float(s.mean())
        return float((rc * sc).sum()) / (rn * (float(np.sqrt((sc * sc).sum())) + 1e-12))

    c0 = score(dy, dx)
    for step in (0.5, 0.2):
        cxm, cxp = score(dy, dx - step), score(dy, dx + step)
        den = cxm - 2.0 * c0 + cxp
        if den < -1e-8:
            dx = float(np.clip(dx + step * float(np.clip(0.5 * (cxm - cxp) / den, -1.0, 1.0)), -max_shift, max_shift))
            c0 = score(dy, dx)
        cym, cyp = score(dy - step, dx), score(dy + step, dx)
        den = cym - 2.0 * c0 + cyp
        if den < -1e-8:
            dy = float(np.clip(dy + step * float(np.clip(0.5 * (cym - cyp) / den, -1.0, 1.0)), -max_shift, max_shift))
            c0 = score(dy, dx)
    return dy, dx, pk


def _luma_align_ratio(l1: np.ndarray, l2: np.ndarray, margin: int = 12, patch: int = 12) -> float:
    """Fraction of interior textured `patch x patch` blocks with Pearson `r >= 0.85`."""
    c1 = l1[margin:FRAME[1] - margin, margin:FRAME[0] - margin]
    c2 = l2[margin:FRAME[1] - margin, margin:FRAME[0] - margin]
    ny, nx = c1.shape[0] // patch, c1.shape[1] // patch
    a = c1[:ny * patch, :nx * patch].reshape(ny, patch, nx, patch).transpose(0, 2, 1, 3).reshape(-1, patch * patch)
    b = c2[:ny * patch, :nx * patch].reshape(ny, patch, nx, patch).transpose(0, 2, 1, 3).reshape(-1, patch * patch)
    unclip = (a.max(1) > 0.04) & (a.min(1) < 0.96) & (b.max(1) > 0.04) & (b.min(1) < 0.96)
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    sa = np.sqrt(np.einsum("ij,ij->i", a, a) / a.shape[1])
    sb = np.sqrt(np.einsum("ij,ij->i", b, b) / b.shape[1])
    cov = np.einsum("ij,ij->i", a, b) / a.shape[1]
    r = np.divide(cov, sa * sb, out=np.zeros_like(cov), where=(sa * sb > 0))
    tex = unclip & (np.maximum(sa, sb) >= 0.025)
    n_tex = int(tex.sum())
    return float((tex & (r >= 0.85)).sum()) / max(n_tex, 1)


_HOMOG_GRIDS: tuple | None = None


def _get_homog_grids() -> tuple:
    global _HOMOG_GRIDS
    if _HOMOG_GRIDS is None:
        h, w = FRAME[1], FRAME[0]
        fx, fy = np.meshgrid(
            (np.arange(w, dtype="f4") - w * 0.5) / (w * 0.5),
            (np.arange(h, dtype="f4") - h * 0.5) / (w * 0.5),
        )
        m = 6
        dx, dy = np.meshgrid(
            (np.arange(m, 240 - m, dtype="f4") - 120.0) / 120.0,
            (np.arange(m, 150 - m, dtype="f4") - 75.0) / 120.0,
        )
        _HOMOG_GRIDS = (fx, fy, dx.ravel(), dy.ravel())
    return _HOMOG_GRIDS


def _warp_homography(im: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Bilinearly warp `H x W x C` frame using normalized-coordinate 8-DOF homography `p`."""
    h, w = FRAME[1], FRAME[0]
    fx_g, fy_g, _, _ = _get_homog_grids()
    tx, ty, a00, a01, a10, a11, px, py = [float(v) for v in p]
    den = 1.0 + px * fx_g + py * fy_g
    den = np.where(np.abs(den) < 0.25, 0.25, den)
    inv_d = (w * 0.5) / den
    xs = ((1.0 + a00) * fx_g + a01 * fy_g + tx) * inv_d + w * 0.5
    ys = (a10 * fx_g + (1.0 + a11) * fy_g + ty) * inv_d + h * 0.5
    np.clip(xs, 0.0, w - 1.0001, out=xs)
    np.clip(ys, 0.0, h - 1.0001, out=ys)
    x0 = xs.astype("i4")
    y0 = ys.astype("i4")
    fx = (xs - x0)[..., None]
    fy = (ys - y0)[..., None]
    w00 = (1.0 - fy) * (1.0 - fx)
    w01 = (1.0 - fy) * fx
    w10 = fy * (1.0 - fx)
    w11 = fy * fx
    return (w00 * im[y0, x0] + w01 * im[y0, x0 + 1] + w10 * im[y0 + 1, x0] + w11 * im[y0 + 1, x0 + 1]).astype("f4")


def _try_micro_align(im1: np.ndarray, im2: np.ndarray, max_shift: int = 6) -> tuple[np.ndarray | None, float, float]:
    """Attempt safe subpixel micro-shift or small 3D-rotation homography alignment (`<= max_shift` px).

    Initializes from 2D phase correlation, refines a Huber-robust 8-DOF log-luma homography on
    unclipped pixels (`H = K R K^-1`, exact for pure 3D camera rotations regardless of scene depth),
    keeps the higher-alignment candidate between homography and pure translation, and accepts only
    when corner displacement stays bounded and interior patch alignment rises by at least `+0.15`
    to `>= 0.45` — ensuring fixed-camera moved props and large camera shifts are never absorbed.
    """
    l1 = im1 @ _LUMA_709
    l2 = im2 @ _LUMA_709
    dy0, dx0, pk = _estimate_micro_shift(l1, l2, max_shift=max_shift)
    if max(abs(dy0), abs(dx0)) < 0.35 or pk < 0.10:
        return None, 0.0, 0.0

    # 4x downsampled log-luma Huber Gauss-Newton 8-DOF homography + gain/bias
    _, _, ds_xf, ds_yf = _get_homog_grids()
    m = 6
    a = l1.reshape(150, 4, 240, 4).mean((1, 3)).astype("f4")
    b = l2.reshape(150, 4, 240, 4).mean((1, 3)).astype("f4")
    la = np.log(a + 0.05).astype("f4")
    lb = np.log(b + 0.05).astype("f4")
    p = np.array([dx0 / 480.0, dy0 / 480.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype="f8")
    af = la[m:150 - m, m:240 - m].ravel()
    a_raw = a[m:150 - m, m:240 - m].ravel()
    unclip_a = (a_raw > 0.03) & (a_raw < 0.94)
    gain = 1.0
    bias = (float(np.median(af[unclip_a]) - np.median(lb[m:150 - m, m:240 - m].ravel()[unclip_a]))
            if unclip_a.any() else 0.0)
    bx = np.zeros_like(lb)
    by = np.zeros_like(lb)
    bx[:, 1:-1] = 60.0 * (lb[:, 2:] - lb[:, :-2])
    by[1:-1, :] = 60.0 * (lb[2:, :] - lb[:-2, :])
    jac = np.empty((ds_xf.size, 10), dtype="f4")
    jac[:, 9] = 1.0
    for _ in range(5):
        tx, ty, a00, a01, a10, a11, px, py = p
        den = 1.0 + px * ds_xf + py * ds_yf
        den = np.where(np.abs(den) < 0.25, 0.25, den)
        u = ((1.0 + a00) * ds_xf + a01 * ds_yf + tx) / den
        v = (a10 * ds_xf + (1.0 + a11) * ds_yf + ty) / den
        xs = np.clip(u * 120.0 + 120.0, 0.0, 238.999)
        ys = np.clip(v * 120.0 + 75.0, 0.0, 148.999)
        x0 = xs.astype("i4")
        y0 = ys.astype("i4")
        fx = xs - x0
        fy = ys - y0
        w00 = (1.0 - fy) * (1.0 - fx)
        w01 = (1.0 - fy) * fx
        w10 = fy * (1.0 - fx)
        w11 = fy * fx
        bv_raw = w00 * b[y0, x0] + w01 * b[y0, x0 + 1] + w10 * b[y0 + 1, x0] + w11 * b[y0 + 1, x0 + 1]
        bv = w00 * lb[y0, x0] + w01 * lb[y0, x0 + 1] + w10 * lb[y0 + 1, x0] + w11 * lb[y0 + 1, x0 + 1]
        gx = (w00 * bx[y0, x0] + w01 * bx[y0, x0 + 1] + w10 * bx[y0 + 1, x0] + w11 * bx[y0 + 1, x0 + 1]) * (gain / den)
        gy = (w00 * by[y0, x0] + w01 * by[y0, x0 + 1] + w10 * by[y0 + 1, x0] + w11 * by[y0 + 1, x0 + 1]) * (gain / den)
        res = (gain * bv + bias) - af
        valid = unclip_a & (bv_raw > 0.03) & (bv_raw < 0.94)
        if int(valid.sum()) < 200:
            break
        mad = float(np.median(np.abs(res[valid]))) * 1.4826 + 0.01
        delta = 1.5 * mad
        abs_r = np.abs(res)
        wt = np.where(valid, np.where(abs_r <= delta, 1.0, delta / (abs_r + 1e-8)), 0.0).astype("f4")
        jac[:, 0] = gx
        jac[:, 1] = gy
        jac[:, 2] = gx * ds_xf
        jac[:, 3] = gx * ds_yf
        jac[:, 4] = gy * ds_xf
        jac[:, 5] = gy * ds_yf
        guv = -(gx * u + gy * v)
        jac[:, 6] = guv * ds_xf
        jac[:, 7] = guv * ds_yf
        jac[:, 8] = bv
        jw = jac * wt[:, None]
        hess = (jw.T @ jac).astype("f8")
        hess[np.arange(10), np.arange(10)] += 1e-3
        try:
            dp = np.linalg.solve(hess, -(jw.T @ res).astype("f8"))
        except np.linalg.LinAlgError:
            break
        p += dp[:8]
        gain = float(np.clip(gain + dp[8], 0.35, 2.8))
        bias = float(np.clip(bias + dp[9], -2.0, 2.0))
        if float(np.max(np.abs(dp[:8]))) < 1e-5:
            break

    r0 = _luma_align_ratio(l1, l2)
    im_t = _bilinear_shift(im2, dy0, dx0)
    rt = _luma_align_ratio(l1, im_t @ _LUMA_709)

    tx, ty, a00, a01, a10, a11, px, py = p
    ok_h = True
    max_corner = 0.0
    for cxn, cyn in ((-1.0, -0.625), (1.0, -0.625), (-1.0, 0.625), (1.0, 0.625)):
        den = 1.0 + px * cxn + py * cyn
        if den < 0.5:
            ok_h = False
            break
        max_corner = max(
            max_corner,
            math.hypot(
                (((1.0 + a00) * cxn + a01 * cyn + tx) / den - cxn) * 480.0,
                ((a10 * cxn + (1.0 + a11) * cyn + ty) / den - cyn) * 480.0,
            ),
        )
    if ok_h and max_corner <= max_shift + 4.5:
        im_h = _warp_homography(im2, p)
        rh = _luma_align_ratio(l1, im_h @ _LUMA_709)
    else:
        im_h, rh = None, -1.0

    thr = max(0.45, r0 + 0.15)
    if rh >= rt and rh >= thr:
        return im_h, float(p[1] * 480.0), float(p[0] * 480.0)
    if rt >= thr:
        return im_t, float(dy0), float(dx0)
    return None, 0.0, 0.0


def _fog_raw_delta_arrays(im1: np.ndarray, im2: np.ndarray, *, patch: int = 12, r_min: float = 0.95,
                          sd_min: float = 0.003, min_patches: int = 20, clip_lo: float = 0.015,
                          clip_hi: float = 0.985, margin: int = 0) -> tuple[float, bool]:
    c1 = im1[margin:FRAME[1] - margin, margin:FRAME[0] - margin] if margin else im1
    c2 = im2[margin:FRAME[1] - margin, margin:FRAME[0] - margin] if margin else im2
    ny, nx = c1.shape[0] // patch, c1.shape[1] // patch
    ds, ns = [], []
    for c in range(3):
        a = c1[:ny * patch, :nx * patch, c].reshape(ny, patch, nx, patch).transpose(0, 2, 1, 3).reshape(-1, patch * patch)
        b = c2[:ny * patch, :nx * patch, c].reshape(ny, patch, nx, patch).transpose(0, 2, 1, 3).reshape(-1, patch * patch)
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


def _fog_raw_delta(pil1: Image.Image, pil2: Image.Image, *, patch: int = 12, r_min: float = 0.95,
                   sd_min: float = 0.003, min_patches: int = 20, clip_lo: float = 0.015,
                   clip_hi: float = 0.985) -> tuple[float, bool]:
    im1 = np.asarray(pil1, "f4") / 255.0
    im2 = np.asarray(pil2, "f4") / 255.0
    d, ok = _fog_raw_delta_arrays(im1, im2, patch=patch, r_min=r_min, sd_min=sd_min,
                                  min_patches=min_patches, clip_lo=clip_lo, clip_hi=clip_hi)
    if not ok:
        im2_al, _, _ = _try_micro_align(im1, im2)
        if im2_al is not None:
            return _fog_raw_delta_arrays(im1, im2_al, patch=patch, r_min=r_min, sd_min=sd_min,
                                         min_patches=min_patches, clip_lo=clip_lo, clip_hi=clip_hi, margin=patch)
    return d, ok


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


def _patch_light_stats_arrays(im1: np.ndarray, im2: np.ndarray, *, patch: int = 12, r_min: float = 0.95,
                              sd_min: float = 0.003, min_patches: int = 20, clip_lo: float = 0.015,
                              clip_hi: float = 0.985, min_align_ratio: float = 0.10,
                              margin: int = 0) -> list[dict]:
    c1 = im1[margin:FRAME[1] - margin, margin:FRAME[0] - margin] if margin else im1
    c2 = im2[margin:FRAME[1] - margin, margin:FRAME[0] - margin] if margin else im2
    h, w = c1.shape[0] // patch, c1.shape[1] // patch
    out = []
    for c in range(3):
        a = c1[:h * patch, :w * patch, c].reshape(h, patch, w, patch).transpose(0, 2, 1, 3).reshape(h * w, patch * patch)
        b = c2[:h * patch, :w * patch, c].reshape(h, patch, w, patch).transpose(0, 2, 1, 3).reshape(h * w, patch * patch)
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


def _patch_light_stats(before, after, *, patch: int = 12, r_min: float = 0.95, sd_min: float = 0.003,
                       min_patches: int = 20, clip_lo: float = 0.015, clip_hi: float = 0.985,
                       min_align_ratio: float = 0.10) -> list[dict]:
    im1 = np.asarray(load_frame(before), "f4") / 255.0
    im2 = np.asarray(load_frame(after), "f4") / 255.0
    out = _patch_light_stats_arrays(im1, im2, patch=patch, r_min=r_min, sd_min=sd_min,
                                    min_patches=min_patches, clip_lo=clip_lo, clip_hi=clip_hi,
                                    min_align_ratio=min_align_ratio)
    if sum(s["valid"] for s in out) < 2:
        im2_al, _, _ = _try_micro_align(im1, im2)
        if im2_al is not None:
            return _patch_light_stats_arrays(im1, im2_al, patch=patch, r_min=r_min, sd_min=sd_min,
                                             min_patches=min_patches, clip_lo=clip_lo, clip_hi=clip_hi,
                                             min_align_ratio=min_align_ratio, margin=patch)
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
    if ml * e05 <= 0.0:
        return 0.0, True
    classic = (ml * sl > 0.0 and abs(sl_ml) <= 0.45 * max(abs(ml), abs(sl), 0.12)
               and iqr <= 0.50 * max(abs(ml), 0.12))
    # Bright-daylight AgX/Filmic highlight-shoulder compression: uniform 1D curve (tiny resid),
    # strong mid-gray shift e05, contrast roll-off opposite to brightness sign (sl_ml * ml <= 0),
    # and either tight iqr (moderate exposure) or strictly positive contrast-sign agreement (ml * sl > 0,
    # ruling out depth-dependent fog which always attenuates sl negatively).
    agx_shoulder = (
        resid <= 0.007
        and abs(e05) >= 0.40 * abs(ml)
        and (sl_ml * ml <= 0.0)
        and abs(sl_ml) <= 1.15 * max(abs(ml), 0.15)
        and (iqr <= 0.55 * max(abs(ml), 0.12) or (ml * sl > 0.0 and iqr <= 1.25 * max(abs(ml), 0.12)))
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
    low, mid, p90_l, high, p99_l = np.percentile(lin, [5, 50, 90, 95, 99])
    black_floor = float(np.percentile(lum, 5))
    p90_y = float(np.percentile(lum, 90))
    d95_ev = math.log2((float(high) + 1e-4) / (float(p90_l) + 1e-4))
    d99_ev = math.log2((float(p99_l) + 1e-4) / (float(p90_l) + 1e-4))
    hl_compressed = (p90_y >= 0.74 and d95_ev <= 0.035 and d99_ev <= 0.22)
    std = float(lum.std())
    flags = [name for name, active in (
        ("crushed_shadows", shadows >= 0.25),
        ("blown_highlights", highlights >= 0.10),
        ("highlight_compression", hl_compressed and highlights < 0.10),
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
        highlight_headroom_ev=round(d95_ev, 4),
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


def _detect_defects_pair(ref_im: np.ndarray, cur_im: np.ndarray, *, tau_exp: float = 0.15,
                         tau_cont: float = 0.08, tau_fog: float = 0.15, min_geo_patches: int = 20,
                         min_light_patches: int = 64, border_mask: bool = False) -> dict:
    margin = 12 if border_mask else 0
    ch = _patch_light_stats_arrays(ref_im, cur_im, margin=margin)
    if sum(s["valid"] for s in ch) < 2:
        return _defect_finding("camera_shift")

    l1 = ref_im @ _LUMA_709
    l2 = cur_im @ _LUMA_709
    if border_mask:
        # 2x2 anti-aliased block correlation (6x6 sub-cells per 12x12 patch): suppresses 1-px Nyquist
        # moire / TAA shimmer after micro-alignment while keeping solid 3D geometry defects intact.
        l1_aa = l1.reshape(300, 2, 480, 2).mean((1, 3))
        l2_aa = l2.reshape(300, 2, 480, 2).mean((1, 3))
        a = l1_aa.reshape(50, 6, 80, 6).transpose(0, 2, 1, 3).reshape(4000, 36)
        b = l2_aa.reshape(50, 6, 80, 6).transpose(0, 2, 1, 3).reshape(4000, 36)
    else:
        a, b = _defect_blocks(l1), _defect_blocks(l2)
    unclip = (a.max(1) > 0.04) & (a.min(1) < 0.96) & (b.max(1) > 0.04) & (b.min(1) < 0.96)
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    sa = np.sqrt(np.einsum("ij,ij->i", a, a) / a.shape[1])
    sb = np.sqrt(np.einsum("ij,ij->i", b, b) / b.shape[1])
    cov = np.einsum("ij,ij->i", a, b) / a.shape[1]
    r = np.divide(cov, sa * sb, out=np.zeros_like(cov), where=(sa * sb > 0))
    if border_mask:
        gh, gw = FRAME[1] // 12, FRAME[0] // 12
        interior = np.zeros((gh, gw), dtype=bool)
        interior[2:-2, 2:-2] = True
        unclip &= interior.ravel()
    tex = unclip & (np.maximum(sa, sb) >= 0.025)
    r_thr = 0.55 if border_mask else 0.65
    broken = tex & (r < r_thr)
    n_tex = int(tex.sum())
    luma_aligned = float((tex & (r >= 0.85)).sum()) / max(n_tex, 1)
    if n_tex >= 40 and float(broken.sum()) / n_tex >= 0.45 and luma_aligned < 0.40:
        return _defect_finding("camera_shift")

    fd, fd_al = _fog_raw_delta_arrays(ref_im, cur_im, margin=margin)
    exp_val, _ = _exposure_from_ch(ch)
    cnt_val, _ = _contrast_from_ch(ch)
    if fd_al and abs(fd) > 0.0 and (abs(exp_val) >= 0.12 or abs(cnt_val) >= 0.07):
        fd = 0.0
    if abs(fd) >= 0.20:
        # Heavy global fog: ignore fog-faded low-contrast distant sky silhouettes.
        broken_geo = unclip & (np.maximum(sa, sb) >= 0.05) & (np.minimum(sa, sb) >= 0.015) & (r < 0.55)
    else:
        broken_geo = broken
    regions = _defect_regions(broken_geo, min_geo_patches, r)
    if regions:
        return _defect_finding("geometry_defect", regions)

    # Global exposure, contrast, and fog gates before flagging a local light outage.
    if abs(exp_val) < tau_exp and abs(cnt_val) < tau_cont and abs(fd) < tau_fog:
        m_ref = _defect_blocks(_srgb_to_linear(ref_im) @ _LUMA_709).mean(1)
        m_cur = _defect_blocks(_srgb_to_linear(cur_im) @ _LUMA_709).mean(1)
        ml_p = np.log2((m_cur + 1e-4) / (m_ref + 1e-4))
        if border_mask:
            ml_bg = float(np.percentile(ml_p[interior.ravel()], 90))
        else:
            ml_bg = float(np.percentile(ml_p, 90))
        if abs(ml_bg) < 0.25:
            dark_crater = (m_ref > 0.005) & (ml_p < -0.75) & ((ml_p - ml_bg) < -0.75)
            if border_mask:
                dark_crater &= interior.ravel()
            regions = _defect_regions(dark_crater, min_light_patches)
            if regions:
                return _defect_finding("local_light_defect", regions)
    return _defect_finding("clean", [])


def detect_defects(reference, current, *, tau_exp: float = 0.15, tau_cont: float = 0.08,
                   tau_fog: float = 0.15, min_geo_patches: int = 20,
                   min_light_patches: int = 64) -> dict:
    """Detect 3D scene defects between two same-camera frames on CPU (~8 ms, 0 KB weights).

    Distinguishes `broken_frame`, `camera_shift`, `geometry_defect` (missing/moved 3D objects
    with exact pixel `bbox` and `regions`), and `local_light_defect` (dead local light) while
    staying immune to global exposure, contrast, fog, colour-tone shifts, and subpixel-to-6 px
    camera breathing / TAA micro-shifts.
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

    res = _detect_defects_pair(ref_im, cur_im, tau_exp=tau_exp, tau_cont=tau_cont, tau_fog=tau_fog,
                               min_geo_patches=min_geo_patches, min_light_patches=min_light_patches)
    if res["defect_type"] in ("camera_shift", "geometry_defect"):
        cur_al, dy, dx = _try_micro_align(ref_im, cur_im)
        if cur_al is not None:
            res = _detect_defects_pair(ref_im, cur_al, tau_exp=tau_exp, tau_cont=tau_cont, tau_fog=tau_fog,
                                       min_geo_patches=min_geo_patches, min_light_patches=min_light_patches,
                                       border_mask=True)
            res["micro_shift_px"] = [round(dx, 2), round(dy, 2)]
    return res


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
                       peak_frac_thr: float = 0.36, ratio_thr: float = 0.58) -> tuple[np.ndarray, np.ndarray]:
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
        return mask, w1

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
        return mask, w1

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
    return mask, w1


def _checker_fft_mask(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """3-scale (`1x / 2x / 4x`) 2D Fourier checkerboard detector mapped onto the `25 x 40` tile grid."""
    y1 = np.ascontiguousarray(y, dtype="f4")
    out = np.zeros((25, 40), dtype=bool)
    w_sum = np.zeros((25, 40), dtype="f4")
    w_cnt = np.zeros((25, 40), dtype="f4")
    m1, w1_1 = _fft_checker_tiles(y1, 64, 24, r2_p3=10, r2_pk=13, peak_frac_thr=0.36, ratio_thr=0.58)
    for r, c in np.argwhere(m1):
        tr, tc = min(24, r + 1), min(39, c + 1)
        out[tr, tc] = True
        w_sum[tr, tc] += float(w1_1[r, c])
        w_cnt[tr, tc] += 1.0
    y2 = np.ascontiguousarray(y1.reshape(300, 2, 480, 2).mean((1, 3)), dtype="f4")
    m2, w1_2 = _fft_checker_tiles(y2, 64, 12, r2_p3=10, r2_pk=13, peak_frac_thr=0.36, ratio_thr=0.58)
    for r, c in np.argwhere(m2):
        tr, tc = min(24, r + 2), min(39, c + 2)
        out[tr, tc] = True
        w_sum[tr, tc] += float(w1_2[r, c])
        w_cnt[tr, tc] += 1.0
    y4 = np.ascontiguousarray(y2.reshape(150, 2, 240, 2).mean((1, 3)), dtype="f4")
    m3, w1_3 = _fft_checker_tiles(y4, 64, 6, r2_p3=8, r2_pk=12, peak_frac_thr=0.42, ratio_thr=0.70)
    for r, c in np.argwhere(m3):
        tr = min(24, int(round((r * 6 + 32) * 4 / 24)))
        tc = min(39, int(round((c * 6 + 32) * 4 / 24)))
        out[tr, tc] = True
        w_sum[tr, tc] += float(w1_3[r, c])
        w_cnt[tr, tc] += 1.0
    w_mean = np.divide(w_sum, w_cnt, out=np.full_like(w_sum, 0.5), where=(w_cnt > 0))
    return out, w_mean


def _largest_balanced_checker_component(mask2d: np.ndarray, w1_map: np.ndarray, tile: int = 24,
                                        w_lo: float = 0.40, w_hi: float = 0.60,
                                        min_balanced: int = 2) -> tuple[int, list[int] | None]:
    """Largest 4-connected checkerboard component containing at least `min_balanced` interior
    50/50 duty-cycle tiles (`w_lo <= w1 <= w_hi`).

    Rejects asymmetric 2D periodic grids such as ceramic grout tiles (`w1 ~ 0.65`) and hollow
    window frames (`w1 ~ 0.35`) while preserving tilted/rotated checkerboards whose outer edge
    tiles may partially overlap bright sky or dark background.
    """
    h, w = mask2d.shape
    rem = mask2d.copy()
    best_n, best_box = 0, None
    for idx in np.flatnonzero(mask2d).tolist():
        r0, c0 = divmod(idx, w)
        if not rem[r0, c0]:
            continue
        rem[r0, c0] = False
        stack = [(r0, c0)]
        cells = []
        x0 = x1 = c0
        y0 = y1 = r0
        while stack:
            y, x = stack.pop()
            cells.append((y, x))
            x0, x1 = min(x0, x), max(x1, x)
            y0, y1 = min(y0, y), max(y1, y)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and rem[ny, nx]:
                    rem[ny, nx] = False
                    stack.append((ny, nx))
        n_bal = sum(1 for cy, cx in cells if w_lo <= float(w1_map[cy, cx]) <= w_hi)
        if n_bal < min_balanced:
            continue
        if len(cells) > best_n:
            best_n = len(cells)
            best_box = [x0 * tile, y0 * tile, (x1 + 1) * tile, (y1 + 1) * tile]
    return best_n, best_box


def _localize_thin_magenta(im: np.ndarray, min_pixels: int = 60) -> tuple[int, list[int] | None]:
    """Pixel-level 2x-downsampled (`300x480`) connected-component detector for thin or distant
    single-prop `missing_magenta` (e.g. a narrow fence post or small missing prop too thin to fill
    two 24x24 tiles) while staying strictly immune to neon-pink signage (`R >> B` or lifted green).
    """
    im2 = im.reshape(300, 2, 480, 2, 3).mean((1, 3))
    r, g, b = im2[..., 0], im2[..., 1], im2[..., 2]
    mn, mx = np.minimum(r, b), np.maximum(r, b)
    pure = (mn >= 0.42) & (g <= 0.18 * mn) & (mn >= 0.78 * mx) & ((mn - g) >= 0.34)
    bright = (r >= 0.78) & (b >= 0.72) & (mn >= 0.82 * mx) & ((mn - g) >= 0.30) & (g <= 0.58 * mn)
    mask = pure | bright
    if int(mask.sum()) < min_pixels:
        return 0, None
    ys, xs = np.nonzero(mask)
    vis = np.zeros_like(mask, dtype=bool)
    best_n, best_box = 0, None
    h, w = mask.shape
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if vis[y0, x0]:
            continue
        stack = [(y0, x0)]
        vis[y0, x0] = True
        cnt = 0
        min_y = max_y = y0
        min_x = max_x = x0
        while stack:
            cy, cx = stack.pop()
            cnt += 1
            if cy < min_y: min_y = cy
            if cy > max_y: max_y = cy
            if cx < min_x: min_x = cx
            if cx > max_x: max_x = cx
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not vis[ny, nx]:
                    vis[ny, nx] = True
                    stack.append((ny, nx))
        if cnt > best_n:
            best_n = cnt
            best_box = [min_x * 2, min_y * 2, (max_x + 1) * 2, (max_y + 1) * 2]
    if best_n >= min_pixels:
        return best_n, best_box
    return 0, None


def _localize_texture_defect(im: np.ndarray) -> tuple[str | None, list[int] | None, int, int, list[int] | None, int, float]:
    """Detect localized single-prop `missing_magenta` (zero-green, symmetric shadow/mid, AgX
    highlight, and thin/distant pixel-blob aware; neon-pink safe) or rotation/scale/perspective-
    invariant 2D Fourier `checkerboard_uv` (with 50/50 duty-cycle symmetry guard).
    """
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    chk_mask, chk_w1 = _checker_fft_mask(y)
    n_chk, box_chk = _largest_balanced_checker_component(chk_mask, chk_w1)
    mx = np.maximum(r, b)
    mn = np.minimum(r, b)
    mag_zero_g = (r > 0.35) & (b > 0.30) & (g <= 0.15 * mn) & ((mn - g) >= 0.25)
    mag_sym = (r > 0.28) & (b > 0.24) & (mn >= 0.85 * mx) & ((mn - g) >= 0.18)
    mag_pure = (r > 0.28) & (b > 0.24) & (mn >= 0.82 * mx) & (g <= 0.68 * mn) & ((mn - g) >= 0.18)
    mag_agx = (r > 0.80) & (b > 0.75) & (b >= 0.80 * r) & ((r - g) > 0.20) & ((b - g) > 0.09)
    mag_pix = mag_zero_g | mag_sym | mag_pure | mag_agx
    mag_frac = float(mag_pix.mean())
    t_mag = mag_pix.reshape(25, 24, 40, 24).mean((1, 3))
    n_mag, box_mag = _largest_tile_component((t_mag >= 0.65) & (~chk_mask))
    if n_mag >= 6:
        return "missing_magenta", box_mag, n_mag, n_chk, box_chk, n_mag, mag_frac
    thin_n, thin_box = _localize_thin_magenta(im)
    if thin_n >= 60:
        return "missing_magenta", thin_box, thin_n, n_chk, box_chk, max(n_mag, 2), mag_frac
    if n_chk >= 3:
        return "checkerboard_uv", box_chk, n_chk, n_chk, box_chk, n_mag, mag_frac
    return None, None, 0, n_chk, box_chk, n_mag, mag_frac


def texture_audit(image, weights: str | Path = WEIGHTS) -> dict:
    """Reference-free material/texture defect audit on CPU (1.7 KB trained head).

    Classifies full-scene and single-prop `clean`, `missing_magenta` (shadowed, mid-tone,
    warm-lit, and AgX bright, neon-pink safe), `checkerboard_uv` (3-scale 2D Fourier theorem
    with even-harmonic and 50/50 duty-cycle guards against masonry, brick, ceramic tiles,
    railings, and window grids), and `untextured_clay`, with `0..100` `quality_score` and pixel `bbox`.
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
    loc_cls, bbox, _, n_chk, box_chk, n_mag, mag_frac = _localize_texture_defect(im)
    clay_veto_checked = False
    clay_is_detailed = False
    vetoed: list[str] = []
    pred = classes[int(order[0])]
    for idx in order:
        cand = classes[int(idx)]
        if cand == "checkerboard_uv" and n_chk < 2:
            vetoed.append(cand)
            continue
        if cand == "missing_magenta" and n_mag < 2 and mag_frac < 0.005:
            vetoed.append(cand)
            continue
        if cand == "untextured_clay":
            if not clay_veto_checked:
                y_l = im @ _LUMA_709
                t4_p90 = float(np.percentile(y_l.reshape(150, 4, 240, 4).std(axis=(1, 3)), 90))
                lap_p95 = float(np.percentile(
                    np.abs(4.0 * y_l[1:-1, 1:-1] - y_l[:-2, 1:-1] - y_l[2:, 1:-1] - y_l[1:-1, :-2] - y_l[1:-1, 2:]), 95
                ))
                clay_is_detailed = (t4_p90 >= 0.055 and lap_p95 >= 0.16)
                clay_veto_checked = True
            if clay_is_detailed:
                vetoed.append(cand)
                continue
        pred = cand
        break
    gate_vetoed = vetoed[0] if vetoed else None
    if vetoed:
        adj = probs.copy()
        for vc in vetoed:
            adj[classes.index(vc)] = 0.0
        s_adj = float(adj.sum())
        if s_adj > 1e-8:
            probs = adj / s_adj
    q_score = round(float(100.0 * probs[clean_idx]), 2)
    if loc_cls is not None and pred in ("clean", "untextured_clay"):
        return dict(
            status="defect",
            predicted=loc_cls,
            localized=True,
            bbox=bbox,
            quality_score=round(min(q_score, 15.0), 2),
            probabilities={c: round(float(p), 4) for c, p in zip(classes, probs)},
        )
    res = dict(
        status="ok" if pred == "clean" else "defect",
        predicted=pred,
        localized=False,
        bbox=box_chk if pred == "checkerboard_uv" else (bbox if pred == loc_cls else None),
        quality_score=q_score,
        probabilities={c: round(float(p), 4) for c, p in zip(classes, probs)},
    )
    if gate_vetoed is not None:
        res["gate_vetoed"] = gate_vetoed
    return res


def optics_audit(image) -> dict:
    """Reference-free optical, focus, noise, and signal integrity audit on CPU (~15 ms, 0 B weights).

    Distinguishes full-frame `defocus_blur` from intentional shallow depth-of-field bokeh using
    peak-tile focus sharpness, detects `high_noise` (Immerkaer 3x3 quiet-tile estimator),
    path-tracing `fireflies` (isolated 1x1 bright spikes), 8-bit gradient `banding`, and
    architectural `horizon_tilt`.
    """
    im = np.asarray(load_frame(image), "f4") / 255.0
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    y = im @ _LUMA_709

    y4 = y.reshape(150, 4, 240, 4).mean((1, 3))
    g4 = np.hypot(np.abs(y4[:, 2:] - y4[:, :-2])[1:-1, :], np.abs(y4[2:, :] - y4[:-2, :])[:, 1:-1])
    lap = np.abs(4.0 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:])
    t_lap = lap[:576, :912].reshape(12, 48, 19, 48).mean((1, 3))
    t_g4 = g4[:144, :228].reshape(12, 12, 19, 12).mean((1, 3))
    active = t_g4 >= 0.04
    if int(active.sum()) >= 3:
        sharp_ratio = float(np.percentile(t_lap[active] / (t_g4[active] + 1e-4), 90))
        lap_p95 = float(np.percentile(t_lap[active], 95))
    else:
        sharp_ratio = float(np.percentile(t_lap / (t_g4 + 1e-4), 90))
        lap_p95 = float(np.percentile(t_lap, 95))

    k_scale = math.sqrt(math.pi / 2.0) / 6.0
    sigmas = []
    for ch in (r, g, b):
        imm = np.abs(
            ch[:-2, :-2] - 2.0 * ch[:-2, 1:-1] + ch[:-2, 2:]
            - 2.0 * ch[1:-1, :-2] + 4.0 * ch[1:-1, 1:-1] - 2.0 * ch[1:-1, 2:]
            + ch[2:, :-2] - 2.0 * ch[2:, 1:-1] + ch[2:, 2:]
        )
        t_imm = imm[:576, :936].reshape(24, 24, 39, 24).mean((1, 3)) * k_scale
        t_mu = ch[1:577, 1:937].reshape(24, 24, 39, 24).mean((1, 3))
        valid_t = (t_mu > 0.04) & (t_mu < 0.96)
        vals = t_imm[valid_t] if int(valid_t.sum()) >= 10 else t_imm.ravel()
        sigmas.append(float(np.percentile(vals, 20)))
    noise_sigma = float(np.median(sigmas))

    nb_max = np.maximum.reduce([
        y[:-2, :-2], y[:-2, 1:-1], y[:-2, 2:],
        y[1:-1, :-2],              y[1:-1, 2:],
        y[2:, :-2],  y[2:, 1:-1],  y[2:, 2:],
    ])
    yc = y[1:-1, 1:-1]
    ff_frac = float(((yc >= 0.70) & ((yc - nb_max) >= 0.22)).mean())

    y8 = np.rint(y[:576, :960] * 255.0).astype("i2")
    blks = y8.reshape(18, 32, 30, 32).transpose(0, 2, 1, 3).reshape(540, 32, 32)
    d_adj = np.abs(blks[:, :, 1:] - blks[:, :, :-1])
    zero_f = (d_adj == 0).mean((1, 2))
    big_f = (d_adj >= 8).mean((1, 2))
    small_f = ((d_adj >= 1) & (d_adj <= 3)).mean((1, 2))
    flat_b = blks.reshape(540, 1024)
    sd_b = flat_b.std(axis=1) / 255.0
    cand = (sd_b >= 0.018) & (sd_b <= 0.14) & (zero_f >= 0.55) & (big_f >= 0.015)
    uniq_dens, small_step = 1.0, 0.25
    if int(cand.sum()) >= 6:
        sub_b = np.sort(flat_b[cand], axis=1)
        span = (sub_b[:, 972] - sub_b[:, 51]).astype("f4")
        ok_s = span >= 18.0
        if int(ok_s.sum()) >= 6:
            sb = sub_b[ok_s, 51:973]
            uniq = 1 + (sb[:, 1:] != sb[:, :-1]).sum(axis=1)
            uniq_dens = float(np.percentile(uniq.astype("f4") / span[ok_s], 20))
            small_step = float(np.percentile(small_f[cand][ok_s], 20))

    y2 = y.reshape(300, 2, 480, 2).mean((1, 3))
    gx2 = y2[1:-1, 2:] - y2[1:-1, :-2]
    gy2 = y2[2:, 1:-1] - y2[:-2, 1:-1]
    mag2 = np.hypot(gx2, gy2)
    thr2 = float(np.percentile(mag2, 92))
    strong = mag2 >= max(thr2, 0.06)
    roll_deg, roll_prom, roll_vs0 = 0.0, 1.0, 1.0
    if int(strong.sum()) >= 200:
        ang = np.degrees(np.arctan2(gy2[strong], gx2[strong]))
        folded = ((ang + 45.0) % 90.0) - 45.0
        near_hv = np.abs(folded) <= 26.0
        if int(near_hv.sum()) >= 120:
            hist, edges = np.histogram(folded[near_hv], bins=52, range=(-26.0, 26.0), weights=mag2[strong][near_hv])
            hs = np.convolve(np.pad(hist, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
            pk_i = int(np.argmax(hs))
            roll_deg = float(edges[pk_i] + 0.5)
            roll_prom = float(hs[pk_i] / (np.median(hs) + 1e-8))
            zero_pk = float(hs[24:29].max())
            roll_vs0 = float(hs[pk_i] / (zero_pk + 1e-8))

    # CPU-only left-right visual weight balance (0..100, 100 = 50/50 balanced)
    gx_b = np.abs(y[:, 2:] - y[:, :-2])[1:-1, :]
    gy_b = np.abs(y[2:, :] - y[:-2, :])[:, 1:-1]
    g_b = np.hypot(gx_b, gy_b)
    left_share = float(g_b[:, :479].sum()) / (float(g_b.sum()) + 1e-8)
    lr_balance = round(100.0 * max(0.0, 1.0 - abs(left_share - 0.5) * 2.0), 1)

    flags = []
    if sharp_ratio < 0.25 and lap_p95 < 0.025:
        flags.append("defocus_blur")
    if noise_sigma >= 0.028:
        flags.append("high_noise")
    if ff_frac >= 0.0005:
        flags.append("fireflies")
    if uniq_dens <= 0.42 and small_step <= 0.10:
        flags.append("banding")
    if 5.5 <= abs(roll_deg) <= 22.0 and roll_prom >= 1.8 and roll_vs0 >= 1.55:
        flags.append("horizon_tilt")

    penalties = {"defocus_blur": 40, "high_noise": 35, "fireflies": 30, "banding": 25, "horizon_tilt": 20}
    score = float(np.clip(100.0 - sum(penalties[f] for f in flags), 0.0, 100.0))
    defect = any(f in flags for f in ("defocus_blur", "high_noise", "fireflies", "banding"))
    return dict(
        sharpness_ratio=round(sharp_ratio, 3),
        focus_peak=round(lap_p95, 4),
        noise_sigma=round(noise_sigma, 4),
        firefly_frac=round(ff_frac, 5),
        banding_density=round(uniq_dens, 3),
        roll_deg=round(roll_deg, 1),
        flags=flags,
        score=score,
        status="defect" if defect else ("warning" if flags else "ok"),
    )


def color_audit(image) -> dict:
    """Reference-free color grading, white-balance tint, and tonal modeling audit on CPU (~5 ms, 0 B weights).

    Uses linear-light Planckian green-magenta tint `log2(G / sqrt(R*B))` to flag unnatural
    `green_cast` / `purple_cast` while staying immune to intentional golden-hour warm and
    moonlight cool grading, plus `flat_lighting`, `lifted_blacks`, `oversaturated`, and `desaturated`.
    """
    im = np.asarray(load_frame(image), "f4") / 255.0
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    y = im @ _LUMA_709
    lin = _srgb_to_linear(im)
    lr, lg, lb = lin[..., 0], lin[..., 1], lin[..., 2]
    ly = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb

    mid = (y > 0.12) & (y < 0.88) & (r > 0.04) & (g > 0.04) & (b > 0.04)
    if int(mid.sum()) >= 500:
        tint = float(np.median(np.log2((lg[mid] + 1e-4) / (np.sqrt(lr[mid] * lb[mid]) + 1e-4))))
    else:
        tint = 0.0

    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = np.divide(mx - mn, mx + 1e-6)
    lit = mx > 0.12
    sat_med = float(np.median(sat[lit])) if lit.any() else 0.0
    sat_p90 = float(np.percentile(sat[lit], 90)) if lit.any() else 0.0
    hi_sat = float(((sat >= 0.85) & (mx >= 0.20)).mean())
    gamut_clip = float(((mx >= 0.96) & (mn <= 0.04) & ((mx - mn) >= 0.90)).mean())

    p01, p05, p50, p95, p99 = [float(v) for v in np.percentile(y, [1, 5, 50, 95, 99])]
    span = p95 - p05
    lin_lo, lin_p25, lin_p90, lin_hi = [float(v) for v in np.percentile(ly, [5, 25, 90, 95])]
    dr_ev = math.log2((lin_hi + 1e-4) / (lin_lo + 1e-4))
    key_to_fill_ev = math.log2((lin_p90 + 1e-4) / (lin_p25 + 1e-4))
    y_std = float(y.std())

    if key_to_fill_ev < 1.8 or span < 0.30:
        lighting_key = "flat"
    elif p50 >= 0.52 and p05 >= 0.10:
        lighting_key = "high_key"
    elif p50 <= 0.22 and key_to_fill_ev >= 2.5:
        lighting_key = "low_key"
    else:
        lighting_key = "balanced"

    # Director-of-Photography figure-ground subject separation (focal 48x48 high-saliency tiles vs surround)
    lap = np.abs(4.0 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:])
    t_edge = lap[:576, :912].reshape(12, 48, 19, 48).mean((1, 3))
    t_y = y[1:577, 1:913].reshape(12, 48, 19, 48).mean((1, 3))
    t_rg = (r[1:577, 1:913] - g[1:577, 1:913]).reshape(12, 48, 19, 48).mean((1, 3))
    t_by = (0.5 * (r[1:577, 1:913] + g[1:577, 1:913]) - b[1:577, 1:913]).reshape(12, 48, 19, 48).mean((1, 3))
    e_thr = float(np.percentile(t_edge, 75))
    focal = t_edge >= max(e_thr, 1e-4)
    bg = ~focal
    if focal.any() and bg.any():
        lum_sep = abs(float(t_y[focal].mean()) - float(t_y[bg].mean()))
        chr_sep = math.hypot(
            float(t_rg[focal].mean()) - float(t_rg[bg].mean()),
            float(t_by[focal].mean()) - float(t_by[bg].mean()),
        )
        sharp_sep = float(t_edge[focal].mean()) / (float(t_edge[bg].mean()) + 1e-4)
        subj_sep = min(100.0, 100.0 * (0.45 * min(1.0, lum_sep / 0.25)
                                       + 0.30 * min(1.0, chr_sep / 0.20)
                                       + 0.25 * min(1.0, max(0.0, sharp_sep - 1.0) / 3.0)))
    else:
        subj_sep = 50.0

    # CPU-only left-right visual weight balance (0..100, 100 = 50/50 balanced)
    gx_b = np.abs(y[:, 2:] - y[:, :-2])[1:-1, :]
    gy_b = np.abs(y[2:, :] - y[:-2, :])[:, 1:-1]
    g_b = np.hypot(gx_b, gy_b)
    left_share = float(g_b[:, :479].sum()) / (float(g_b.sum()) + 1e-8)
    lr_balance = round(100.0 * max(0.0, 1.0 - abs(left_share - 0.5) * 2.0), 1)

    flags = []
    if tint >= 0.70:
        flags.append("green_cast")
    elif tint <= -0.75:
        flags.append("purple_cast")
    if (span < 0.30 and dr_ev < 2.6) or y_std < 0.095:
        flags.append("flat_lighting")
    if p01 >= 0.15 and p99 <= 0.85 and span < 0.53:
        flags.append("lifted_blacks")
    if (hi_sat >= 0.10 and sat_p90 >= 0.88) or gamut_clip >= 0.005:
        flags.append("oversaturated")
    elif sat_med < 0.065 and sat_p90 < 0.155:
        flags.append("desaturated")

    penalties = {"green_cast": 35, "purple_cast": 35, "flat_lighting": 30,
                 "lifted_blacks": 25, "oversaturated": 25, "desaturated": 20}
    score = float(np.clip(100.0 - sum(penalties[f] for f in flags), 0.0, 100.0))
    return dict(
        tint_ev=round(tint, 4),
        sat_median=round(sat_med, 4),
        sat_p90=round(sat_p90, 4),
        high_sat_frac=round(hi_sat, 4),
        gamut_clip=round(gamut_clip, 4),
        black_p01=round(p01, 4),
        white_p99=round(p99, 4),
        tonal_span=round(span, 4),
        dynamic_range_ev=round(dr_ev, 4),
        key_to_fill_ev=round(key_to_fill_ev, 2),
        lighting_key=lighting_key,
        subject_separation=round(subj_sep, 1),
        lr_balance=lr_balance,
        flags=flags,
        score=score,
        status="warning" if flags else "ok",
    )


def _aligned_color_patches(im1: np.ndarray, im2: np.ndarray, *, patch: int = 12,
                           r_min: float = 0.90, sd_min: float = 0.003,
                           min_patches: int = 20, margin: int = 0):
    c1 = im1[margin:FRAME[1] - margin, margin:FRAME[0] - margin] if margin else im1
    c2 = im2[margin:FRAME[1] - margin, margin:FRAME[0] - margin] if margin else im2
    h, w = c1.shape[0] // patch, c1.shape[1] // patch
    y1 = (c1[:h * patch, :w * patch] @ _LUMA_709).reshape(h, patch, w, patch).transpose(0, 2, 1, 3).reshape(h * w, patch * patch)
    y2 = (c2[:h * patch, :w * patch] @ _LUMA_709).reshape(h, patch, w, patch).transpose(0, 2, 1, 3).reshape(h * w, patch * patch)
    unclip = (y1.min(1) > 0.02) & (y1.max(1) < 0.96) & (y2.min(1) > 0.02) & (y2.max(1) < 0.96)
    dy1, dy2 = y1 - y1.mean(1, keepdims=True), y2 - y2.mean(1, keepdims=True)
    sy1 = np.sqrt((dy1 * dy1).mean(1))
    sy2 = np.sqrt((dy2 * dy2).mean(1))
    r = (dy1 * dy2).mean(1) / (sy1 * sy2 + 1e-12)
    cand = unclip & (sy1 >= sd_min) & (sy2 >= sd_min)
    ok = cand & (r >= r_min)
    if int(ok.sum()) < min_patches or int(ok.sum()) < 0.10 * int(cand.sum()):
        return None
    s1 = c1[:h * patch, :w * patch].reshape(h, patch, w, patch, 3).mean((1, 3)).reshape(h * w, 3)[ok]
    s2 = c2[:h * patch, :w * patch].reshape(h, patch, w, patch, 3).mean((1, 3)).reshape(h * w, 3)[ok]
    l1 = _srgb_to_linear(c1[:h * patch, :w * patch]).reshape(h, patch, w, patch, 3).mean((1, 3)).reshape(h * w, 3)[ok]
    l2 = _srgb_to_linear(c2[:h * patch, :w * patch]).reshape(h, patch, w, patch, 3).mean((1, 3)).reshape(h * w, 3)[ok]
    return s1, s2, l1, l2


def _tint_from_patches(s1: np.ndarray, s2: np.ndarray, l1: np.ndarray, l2: np.ndarray) -> float:
    sat1 = (s1.max(1) - s1.min(1)) / (s1.max(1) + 1e-5)
    sat2 = (s2.max(1) - s2.min(1)) / (s2.max(1) + 1e-5)
    mid = ((s1.min(1) > 0.05) & (s2.min(1) > 0.05) & (s1.max(1) < 0.92) & (s2.max(1) < 0.92)
           & (sat1 < 0.65) & (sat2 < 0.65))
    if int(mid.sum()) < 10:
        mid = (l1.min(1) > 0.005) & (l2.min(1) > 0.005)
    if int(mid.sum()) < 10:
        return 0.0
    t1 = np.log2((l1[mid, 1] + 1e-4) / (np.sqrt(l1[mid, 0] * l1[mid, 2]) + 1e-4))
    t2 = np.log2((l2[mid, 1] + 1e-4) / (np.sqrt(l2[mid, 0] * l2[mid, 2]) + 1e-4))
    return float(np.median(t2 - t1))


def tint_delta(before, after, *, patch: int = 12, r_min: float = 0.90,
               sd_min: float = 0.003, min_patches: int = 20) -> tuple[float, bool]:
    """Compare green-magenta Planckian white-balance tint between two same-camera frames (0 B weights).

    Positive delta means `after` is greener than `before`; negative means more magenta/purple.
    Invariant to exposure, contrast, fog, and blue-amber warm/cool colour-temperature shifts.
    """
    im1 = np.asarray(load_frame(before), "f4") / 255.0
    im2 = np.asarray(load_frame(after), "f4") / 255.0
    p = _aligned_color_patches(im1, im2, patch=patch, r_min=r_min, sd_min=sd_min, min_patches=min_patches)
    if p is None:
        im2_al, _, _ = _try_micro_align(im1, im2)
        if im2_al is not None:
            p = _aligned_color_patches(im1, im2_al, patch=patch, r_min=r_min, sd_min=sd_min,
                                       min_patches=min_patches, margin=patch)
    if p is None:
        return 0.0, False
    return _tint_from_patches(*p), True


def recommend_tint(reference, current, tau: float = 0.18, **kw) -> dict:
    """One-shot green-magenta white-balance tint advice for a same-camera pair (CPU-only)."""
    d, aligned = tint_delta(current, reference, **kw)
    step = 0 if (not aligned or abs(d) < tau) else (1 if d > 0 else -1)
    return dict(delta=round(d, 4), aligned=aligned, step=step,
                action={0: "keep", 1: "one step greener", -1: "one step more magenta"}[step])


def saturation_delta(before, after, *, patch: int = 12, r_min: float = 0.90,
                     sd_min: float = 0.003, min_patches: int = 20) -> tuple[float, bool]:
    """Compare colour saturation between two same-camera frames without weights or calibration.

    Measures the log2 spread ratio of linear log-chromaticity `(log(R/G), log(B/G))`, which is
    mathematically invariant to multiplicative exposure and white-balance multipliers, gated
    against contrast, fog desaturation, and strong white-balance cast leakage.
    Positive delta means `after` is more saturated than `before`.
    """
    pil1, pil2 = load_frame(before), load_frame(after)
    im1 = np.asarray(pil1, "f4") / 255.0
    im2 = np.asarray(pil2, "f4") / 255.0
    p = _aligned_color_patches(im1, im2, patch=patch, r_min=r_min, sd_min=sd_min, min_patches=min_patches)
    if p is None:
        im2_al, _, _ = _try_micro_align(im1, im2)
        if im2_al is not None:
            p = _aligned_color_patches(im1, im2_al, patch=patch, r_min=r_min, sd_min=sd_min,
                                       min_patches=min_patches, margin=patch)
    if p is None:
        return 0.0, False
    s1, s2, l1, l2 = p
    valid = (s1.min(1) > 0.03) & (s2.min(1) > 0.03) & (s1.max(1) < 0.96) & (s2.max(1) < 0.96)
    if int(valid.sum()) < 16:
        valid = (l1.min(1) > 0.002) & (l2.min(1) > 0.002)
    if int(valid.sum()) < 16:
        return 0.0, True
    u1 = np.log((l1[valid, 0] + 1e-4) / (l1[valid, 1] + 1e-4))
    v1 = np.log((l1[valid, 2] + 1e-4) / (l1[valid, 1] + 1e-4))
    u2 = np.log((l2[valid, 0] + 1e-4) / (l2[valid, 1] + 1e-4))
    v2 = np.log((l2[valid, 2] + 1e-4) / (l2[valid, 1] + 1e-4))
    d1 = np.hypot(u1 - np.median(u1), v1 - np.median(v1))
    d2 = np.hypot(u2 - np.median(u2), v2 - np.median(v2))
    s_uv1, s_uv2 = float(np.percentile(d1, 75)), float(np.percentile(d2, 75))
    if max(s_uv1, s_uv2) < 0.08:
        return 0.0, True
    sd = float(np.log2((s_uv2 + 0.03) / (s_uv1 + 0.03)))
    if abs(sd) > 0.0:
        cd, cal = contrast_delta(pil1, pil2)
        if cal and abs(cd) >= 0.08:
            return 0.0, True
        if sd < 0.0:
            fd, fal = fog_delta(pil1, pil2)
            # True fog attenuates luminance contrast; pure oversaturation->clean keeps luma std flat.
            y1_sd = float((im1 @ _LUMA_709).std())
            y2_sd = float((im2 @ _LUMA_709).std())
            if fal and fd >= 0.05 and y2_sd < y1_sd * 0.97:
                return 0.0, True
        if abs(sd) < 0.70:
            td, tal = tone_delta(pil1, pil2)
            tint_d = _tint_from_patches(s1, s2, l1, l2)
            if (tal and abs(td) >= 0.18) or abs(tint_d) >= 0.30:
                return 0.0, True
    return sd, True


def recommend_saturation(reference, current, tau: float = 0.30, **kw) -> dict:
    """One-shot saturation advice for a same-camera reference and current frame (CPU-only)."""
    d, aligned = saturation_delta(current, reference, **kw)
    step = 0 if (not aligned or abs(d) < tau) else (1 if d > 0 else -1)
    return dict(delta=round(d, 4), aligned=aligned, step=step,
                action={0: "keep", 1: "more saturated", -1: "less saturated"}[step])


_ACTION_HINTS = {
    "defocus_blur": (
        "optics", "defect", 10,
        ["camera.dof_blur", "camera.focus_distance", "post_process.blur"],
        "Sharpen camera focus or disable excessive full-frame DoF / blur.",
    ),
    "high_noise": (
        "optics", "defect", 12,
        ["renderer.samples", "renderer.denoiser", "camera.iso"],
        "Increase render sample count or enable temporal/spatial denoising to remove high-ISO noise.",
    ),
    "fireflies": (
        "optics", "defect", 15,
        ["renderer.indirect_clamp", "material.roughness", "renderer.firefly_clamp"],
        "Clamp specular/indirect radiance spikes to eliminate hot-pixel fireflies.",
    ),
    "banding": (
        "optics", "defect", 20,
        ["renderer.debanding", "viewport.use_hdr_2d", "post_process.dither"],
        "Enable 8-bit debanding / dithering or higher-bit-depth render buffers to smooth gradient steps.",
    ),
    "broken_frame": (
        "defects", "defect", 5,
        ["camera.current", "environment.tonemap_exposure", "renderer.frame_capture"],
        "Frame is blank, all-black, or blown out; verify active camera, lights, and render capture.",
    ),
    "camera_shift": (
        "defects", "defect", 8,
        ["camera.global_transform", "camera.fov"],
        "Camera pose or FOV shifted significantly relative to reference; restore camera transform before tuning look-dev.",
    ),
    "geometry_defect": (
        "defects", "defect", 18,
        ["scene.mesh_visibility", "node.transform"],
        "Restore missing or misplaced 3D geometry inside the flagged pixel bbox.",
    ),
    "local_light_defect": (
        "defects", "defect", 22,
        ["light.visible", "light.light_energy", "light.omni_range"],
        "Restore or brighten the dead/dimmed local light illuminating the flagged bbox.",
    ),
    "missing_magenta": (
        "texture", "defect", 24,
        ["material.albedo_texture", "material.albedo_color"],
        "Replace missing-texture magenta placeholder material with a valid albedo texture.",
    ),
    "checkerboard_uv": (
        "texture", "defect", 25,
        ["material.albedo_texture", "mesh.uv1"],
        "Replace debug UV checkerboard texture with the intended surface material.",
    ),
    "untextured_clay": (
        "texture", "defect", 28,
        ["material.albedo_texture", "material.roughness_texture", "material.normal_texture"],
        "Add PBR albedo, roughness, or normal detail to eliminate flat untextured clay surfaces.",
    ),
    "blocked_camera": (
        "composition", "warning", 30,
        ["camera.position", "camera.near"],
        "Move camera clear of near foreground obstruction blocking the frame.",
    ),
    "sky_heavy": (
        "composition", "warning", 32,
        ["camera.rotation_x", "camera.position_y"],
        "Pitch camera slightly down so ground/subjects anchor the lower frame.",
    ),
    "floor_heavy": (
        "composition", "warning", 33,
        ["camera.rotation_x", "camera.position_y"],
        "Pitch camera slightly up to open horizon/structure depth.",
    ),
    "flat_depth": (
        "composition", "warning", 35,
        ["camera.position", "scene.foreground_props"],
        "Add foreground/midground depth layering to separate near, mid, and far planes.",
    ),
    "horizon_tilt": (
        "optics", "warning", 36,
        ["camera.rotation_z"],
        "Level camera roll angle back toward 0 deg.",
    ),
    "crushed_shadows": (
        "light_health", "warning", 40,
        ["environment.ambient_light_energy", "environment.tonemap_exposure", "light.shadow_bias"],
        "Lift deep shadows or add subtle fill light to recover crushed black detail.",
    ),
    "blown_highlights": (
        "light_health", "warning", 41,
        ["environment.tonemap_exposure", "environment.tonemap_mode", "light.light_energy"],
        "Lower exposure or switch to AgX/ACES tonemapping to recover clipped highlights.",
    ),
    "highlight_compression": (
        "light_health", "warning", 41,
        ["light.light_energy", "environment.tonemap_exposure", "environment.tonemap_white"],
        "Highlights are compressed onto a flat tonemapper plateau; lower key light energy or exposure to restore upper-tone roll-off.",
    ),
    "underexposed": (
        "light_health", "warning", 42,
        ["environment.tonemap_exposure", "light.light_energy"],
        "Increase exposure or key light intensity; overall frame is too dark.",
    ),
    "overexposed": (
        "light_health", "warning", 43,
        ["environment.tonemap_exposure", "light.light_energy"],
        "Reduce exposure or key light intensity; overall frame is too bright.",
    ),
    "flat_contrast": (
        "light_health", "warning", 44,
        ["environment.adjustment_contrast", "light.light_energy"],
        "Increase global contrast or directional key-to-fill light separation.",
    ),
    "green_cast": (
        "color", "warning", 46,
        ["environment.color_correction", "light.color", "white_balance.tint"],
        "Remove unnatural green tint by shifting white balance toward magenta.",
    ),
    "purple_cast": (
        "color", "warning", 47,
        ["environment.color_correction", "light.color", "white_balance.tint"],
        "Remove unnatural purple/magenta tint by shifting white balance toward green.",
    ),
    "lifted_blacks": (
        "color", "warning", 48,
        ["environment.fog_density", "environment.ambient_light_energy", "environment.adjustment_contrast"],
        "Lower milky black floor (reduce foreground fog/ambient lift) to anchor true shadows.",
    ),
    "flat_lighting": (
        "color", "warning", 49,
        ["light.light_energy", "environment.ambient_light_energy", "environment.adjustment_contrast"],
        "Strengthen key-to-fill lighting ratio so subjects have clear 3D modeling.",
    ),
    "oversaturated": (
        "color", "warning", 50,
        ["environment.adjustment_saturation", "material.albedo_color"],
        "Lower global saturation or tone down gamut-clipped neon colors.",
    ),
    "desaturated": (
        "color", "warning", 51,
        ["environment.adjustment_saturation", "environment.fog_density"],
        "Increase saturation or reduce desaturating haze for livelier color separation.",
    ),
}


def director_brief(report: dict) -> dict:
    """Convert a full `audit_frame` or `SceneToneMatch.audit` dict into a compact, model-agnostic,
    root-cause-prioritized Director of Photography brief (`schema_version: 1.0`).

    Deduplicates single-frame and paired signals on the same axis, suppresses cascading optical
    fallout (e.g., false `camera_shift`, `untextured_clay`, or `fog` caused by `defocus_blur` or
    `high_noise`), and emits concrete engine parameter hints for automated look-dev agents.
    """
    optics = report.get("optics") or {}
    color = report.get("color") or {}
    health = report.get("light_health") or {}
    tex = report.get("texture") or {}
    defects = report.get("defects")
    comp = report.get("composition")

    opt_flags = list(optics.get("flags", []))
    col_flags = list(color.get("flags", []))
    hl_flags = list(health.get("flags", []))
    comp_flags = list(comp.get("flags", [])) if comp else []

    severe_optics = any(f in opt_flags for f in ("defocus_blur", "high_noise"))
    def_type = defects["defect_type"] if defects and defects.get("status") != "ok" else None
    broken_or_cam = def_type in ("broken_frame", "camera_shift") and not severe_optics

    sat_r = report.get("saturation")
    tint_r = report.get("tint")
    tone_r = report.get("tone")
    exp_r = report.get("exposure")
    cnt_r = report.get("contrast")
    fog_r = report.get("fog")

    strong_desat = bool(sat_r and sat_r.get("aligned") and sat_r.get("step", 0) == 1 and abs(sat_r.get("delta", 0.0)) >= 0.8)

    items = []
    fallout_optics = []
    fallout_desat = []
    fallout_cam = []

    def add_item(code, *, instruction=None, bbox=None, step=None, delta=None, layer=None, severity=None, rank=None, params=None):
        meta = _ACTION_HINTS.get(code)
        lay = layer or (meta[0] if meta else "general")
        sev = severity or (meta[1] if meta else "warning")
        rk = rank if rank is not None else (meta[2] if meta else 60)
        prm = params if params is not None else (list(meta[3]) if meta else [])
        inst = instruction or (meta[4] if meta else f"Address {code}.")
        entry = dict(_rank=rk, severity=sev, layer=lay, code=code, instruction=inst, params=prm)
        if bbox is not None:
            entry["bbox"] = bbox
        if step is not None:
            entry["step"] = int(step)
        if delta is not None:
            entry["delta"] = round(float(delta), 4)
        items.append(entry)

    # 1. Optical defects (highest root-cause priority when defocus/noise corrupts downstream layers)
    for fl in opt_flags:
        extra = ""
        if fl == "defocus_blur":
            extra = f" (sharpness_ratio={optics.get('sharpness_ratio')} < 0.25)"
        elif fl == "high_noise":
            extra = f" (noise_sigma={optics.get('noise_sigma')} >= 0.028)"
        elif fl == "fireflies":
            extra = f" (firefly_frac={optics.get('firefly_frac')})"
        elif fl == "banding":
            extra = f" (banding_density={optics.get('banding_density')} <= 0.42)"
        elif fl == "horizon_tilt":
            extra = f" (roll_deg={optics.get('roll_deg')} deg)"
        add_item(fl, instruction=_ACTION_HINTS[fl][4].rstrip(".") + extra + ".")

    # 2. Scene / geometry defects (suppress false camera_shift caused by blur/noise)
    if def_type is not None:
        if severe_optics and def_type == "camera_shift":
            fallout_optics.append("defect:camera_shift")
        else:
            bbox = defects.get("bbox")
            extra = f" ({round(float(defects.get('affected_pct', 0.0)), 1)}% of frame)" if def_type in ("geometry_defect", "local_light_defect") else ""
            add_item(def_type, instruction=_ACTION_HINTS[def_type][4].rstrip(".") + extra + ".", bbox=bbox)

    # 3. Texture / material defects (suppress untextured_clay fallout from blur/noise or pure desaturation)
    if tex.get("status") != "ok":
        t_pred = tex.get("predicted", "untextured_clay")
        if t_pred == "untextured_clay" and severe_optics:
            fallout_optics.append("texture:untextured_clay")
        elif t_pred == "untextured_clay" and strong_desat:
            fallout_desat.append("texture:untextured_clay")
        else:
            add_item(t_pred, bbox=tex.get("bbox"))

    # 4. Framing composition
    for fl in comp_flags:
        if fl in _ACTION_HINTS:
            add_item(fl)

    # 5. Paired Look-Dev Adjustments (exposure, contrast, fog, tone, saturation, tint)
    paired_merged_tint = False
    paired_merged_sat = False
    if not broken_or_cam:
        if exp_r and exp_r.get("step", 0) != 0:
            act = "Increase" if exp_r["step"] > 0 else "Decrease"
            add_item("exposure", layer="lighting", severity="warning", rank=45,
                     params=["environment.tonemap_exposure", "light.light_energy"],
                     instruction=f"{act} exposure ({exp_r['action']}, delta={exp_r['delta']:+.2f} EV).",
                     step=exp_r["step"], delta=exp_r["delta"])
        if cnt_r and cnt_r.get("step", 0) != 0:
            act = "Increase" if cnt_r["step"] > 0 else "Decrease"
            add_item("contrast", layer="lighting", severity="warning", rank=46,
                     params=["environment.adjustment_contrast"],
                     instruction=f"{act} contrast ({cnt_r['action']}, delta={cnt_r['delta']:+.2f}).",
                     step=cnt_r["step"], delta=cnt_r["delta"])
        if fog_r and fog_r.get("step", 0) != 0:
            if severe_optics:
                fallout_optics.append("fog")
            else:
                add_item("fog", layer="lighting", severity="warning", rank=47,
                         params=["environment.fog_density", "environment.volumetric_fog_density"],
                         instruction=f"Adjust fog: {fog_r['action']} (delta={fog_r['delta']:+.3f}).",
                         step=fog_r["step"], delta=fog_r["delta"])
        if tint_r and tint_r.get("step", 0) != 0:
            paired_merged_tint = True
            cast_note = f", single-frame tint={color.get('tint_ev'):+.2f} EV" if ("green_cast" in col_flags or "purple_cast" in col_flags) else ""
            add_item("tint_shift", layer="color", severity="warning", rank=46,
                     params=["environment.color_correction", "light.color", "white_balance.tint"],
                     instruction=f"Adjust white-balance tint: {tint_r['action']} (delta={tint_r['delta']:+.2f} EV{cast_note}).",
                     step=tint_r["step"], delta=tint_r["delta"])
        if sat_r and sat_r.get("step", 0) != 0:
            paired_merged_sat = True
            add_item("saturation_shift", layer="color", severity="warning", rank=48,
                     params=["environment.adjustment_saturation"],
                     instruction=f"Adjust color saturation: {sat_r['action']} (delta={sat_r['delta']:+.2f}).",
                     step=sat_r["step"], delta=sat_r["delta"])
        if tone_r and tone_r.get("step", 0) != 0:
            if strong_desat and (abs(tone_r.get("delta", 0.0)) < 0.25 or abs(sat_r.get("delta", 0.0)) >= 1.0):
                fallout_desat.append("tone")
            elif paired_merged_tint and abs(tone_r.get("delta", 0.0)) < 0.15:
                pass  # minor R-B residual under strong green/magenta cast
            else:
                add_item("tone", layer="lighting", severity="warning", rank=49,
                         params=["light.color", "environment.color_correction", "white_balance.temperature"],
                         instruction=f"Adjust color temperature: {tone_r['action']} (delta={tone_r['delta']:+.2f} EV).",
                         step=tone_r["step"], delta=tone_r["delta"])
    else:
        for nm, r_obj in (("exposure", exp_r), ("contrast", cnt_r), ("fog", fog_r), ("tone", tone_r), ("saturation", sat_r), ("tint", tint_r)):
            if r_obj and r_obj.get("step", 0) != 0:
                fallout_cam.append(nm)

    # 6. Remaining single-frame lighting health, color & concept-layout advisories (not already merged)
    for fl in hl_flags:
        if fl in _ACTION_HINTS:
            add_item(fl)
    for fl in col_flags:
        if fl in ("green_cast", "purple_cast") and paired_merged_tint:
            continue
        if fl in ("desaturated", "oversaturated") and paired_merged_sat:
            continue
        if fl in _ACTION_HINTS:
            add_item(fl)
    vm = report.get("visual_match")
    if vm and float(vm.get("match_score", 100.0)) < 60.0:
        weak = vm.get("weakest_regions") or []
        w_desc = ", ".join(
            f"{w['name']} (ref={w['ref_dominant']['class']} vs cur={w['cur_dominant']['class']})"
            for w in weak[:2]
        )
        add_item(
            "concept_layout_mismatch",
            layer="geometry",
            severity="warning",
            rank=34,
            params=["scene.geometry_layout", "scene.props", "camera.position"],
            instruction=f"Scene layout diverges from concept reference (visual_match={vm['match_score']:.1f}/100); rework {w_desc}.",
            bbox=weak[0]["bbox"] if weak else None,
            delta=round(float(vm["match_score"]), 1),
        )

    # Attach suppressed fallout notes onto the responsible root-cause action
    items.sort(key=lambda x: x["_rank"])
    if fallout_optics:
        for it in items:
            if it["code"] in ("defocus_blur", "high_noise"):
                it["suppressed_fallout"] = fallout_optics
                break
    if fallout_desat:
        for it in items:
            if it["code"] == "saturation_shift":
                it["suppressed_fallout"] = fallout_desat
                break
    if fallout_cam:
        for it in items:
            if it["code"] in ("broken_frame", "camera_shift"):
                it["suppressed_fallout"] = fallout_cam
                break

    actions = []
    for idx, it in enumerate(items, 1):
        it.pop("_rank", None)
        actions.append(dict(priority=idx, **it))

    has_defect = any(a["severity"] == "defect" for a in actions)
    status = "defect" if has_defect else ("warning" if actions else "ok")

    # Unified 0..100 Director score
    pen = 0.0
    for a in actions:
        pen += 35.0 if a["severity"] == "defect" else 15.0
    score = round(float(np.clip(100.0 - pen, 0.0, 100.0)), 1)

    if not actions:
        verdict = "Frame passes all checks; no changes needed."
    elif len(actions) == 1:
        verdict = actions[0]["instruction"]
    else:
        top = actions[0]
        extra_codes = ", ".join(a["code"] for a in actions[1:3])
        more = f" (+{len(actions) - 3} more)" if len(actions) > 3 else ""
        verdict = f"Priority 1 ({top['code']}): {top['instruction']} Also check: {extra_codes}{more}."

    profile = {}
    if color:
        if "lighting_key" in color:
            profile["lighting_key"] = color["lighting_key"]
        if "key_to_fill_ev" in color:
            profile["key_to_fill_ev"] = color["key_to_fill_ev"]
        if "subject_separation" in color:
            profile["subject_separation"] = color["subject_separation"]
        if "lr_balance" in color:
            profile["lr_balance"] = color["lr_balance"]

    brief = dict(
        schema_version="1.0",
        status=status,
        score=score,
        verdict=verdict,
        actions=actions,
    )
    if profile:
        brief["profile"] = profile
    return brief


def tiling_audit(image, *, peak_thr: float = 0.65, harmonic_thr: float = 0.45) -> dict:
    """Reference-free organic UV tiling / excessive texture repetition audit on CPU (~10 ms, 0 B weights).

    Computes 2D FFT normalized high-pass luminance autocorrelation across 5 overlapping regions
    and requires both a strong primary periodic peak (`lag >= 32 px`, `peak >= peak_thr`) and a
    matching 2nd harmonic (`2 * lag`, `h2 >= harmonic_thr`), distinguishing excessive repeating
    ground/wall tiling from natural architectural symmetry or binary debug checkerboards.
    """
    im = np.asarray(load_frame(image), "f4") / 255.0
    y = im @ _LUMA_709
    y2 = y.reshape(300, 2, 480, 2).mean((1, 3)).astype("f4")
    p = np.pad(y2, ((4, 4), (4, 4)), mode="edge")
    cs = np.cumsum(np.cumsum(p, axis=0), axis=1)
    cs = np.pad(cs, ((1, 0), (1, 0)))
    blur = (cs[9:, 9:] - cs[:-9, 9:] - cs[9:, :-9] + cs[:-9, :-9]) / 81.0
    hp = y2 - blur

    regions = (
        ("bottom-left", hp[150:300, :240]),
        ("bottom-right", hp[150:300, 240:480]),
        ("top-left", hp[:150, :240]),
        ("top-right", hp[:150, 240:480]),
        ("bottom-center", hp[140:290, 120:360]),
    )
    best_pk, best_h2, best_lag, best_reg = 0.0, 0.0, 0, None
    ry, rx = 85, 110
    yy, xx = np.mgrid[-ry:ry + 1, -rx:rx + 1]
    r2 = yy * yy + xx * xx
    valid = (r2 >= 16 * 16) & (r2 <= 90 * 90) & ((xx > 0) | ((xx == 0) & (yy > 0)))
    hy_off = np.round(0.5 * yy).astype("i4")
    hx_off = np.round(0.5 * xx).astype("i4")

    for rname, c in regions:
        if float(c.std()) < 0.015:
            continue
        ch, cw = c.shape
        win = np.hanning(ch)[:, None] * np.hanning(cw)[None, :]
        cw_z = (c - float(c.mean())) * win
        f = np.fft.rfft2(cw_z, s=(ch * 2, cw * 2))
        ac = np.fft.irfft2(f * np.conj(f), s=(ch * 2, cw * 2))
        ac = np.fft.fftshift(ac / (float(ac[0, 0]) + 1e-12))
        cy, cx = ch, cw
        sub = ac[cy - ry:cy + ry + 1, cx - rx:cx + rx + 1]
        # Reject monotone ridges from straight horizon/wall edges by requiring a half-period valley.
        half_val = ac[cy + hy_off, cx + hx_off]
        sub_v = np.where(valid & ((sub - half_val) >= 0.25), sub, -1.0)
        iy, ix = divmod(int(np.argmax(sub_v)), sub_v.shape[1])
        pk = float(sub_v[iy, ix])
        if pk <= 0.0:
            continue
        dy, dx = iy - ry, ix - rx
        y2h, x2h = cy + 2 * dy, cx + 2 * dx
        h2 = (float(ac[y2h - 2:y2h + 3, x2h - 2:x2h + 3].max())
              if (2 <= y2h < ac.shape[0] - 2 and 2 <= x2h < ac.shape[1] - 2) else 0.0)
        if pk > best_pk:
            best_pk, best_h2, best_lag, best_reg = pk, h2, int(round(math.hypot(dy, dx) * 2)), rname

    flagged = (best_pk >= peak_thr) and (best_h2 >= harmonic_thr)
    score = round(float(np.clip(100.0 * (1.0 - max(0.0, best_pk - 0.35) / 0.65), 0.0, 100.0)), 1)
    out = dict(
        status="warning" if flagged else "ok",
        flag="uv_tiling_repetition" if flagged else None,
        tiling_peak=round(best_pk, 3),
        harmonic2_peak=round(best_h2, 3),
        period_px=best_lag,
        region=best_reg,
        score=score,
    )
    if flagged:
        out["instruction"] = (
            f"Break up repetitive UV tiling in {best_reg} (period ~{best_lag} px, "
            f"autocorr={best_pk:.2f}) using stochastic UV rotation, macro detail blend, or varied scale."
        )
        out["params"] = ["material.uv1_scale", "shader.stochastic_tiling", "material.detail_albedo"]
    return out


def multi_cam_consistency(frames, names: list[str] | None = None, *, compact: bool = False) -> dict:
    """Reference-free shot-to-shot continuity auditor across multiple cameras of the same scene (CPU, 0 B weights).

    Compares each camera against the robust scene median (median + MAD) for linear exposure
    (`median_ev`), Planckian green-magenta tint (`tint_ev`), blue-amber warmth (`warmth_ev`),
    median saturation (`sat_median`), and dynamic range (`dynamic_range_ev`), flagging outlier
    cameras with concrete parameter hints.
    """
    items = list(frames)
    if len(items) < 2:
        raise ValueError("multi_cam_consistency requires at least 2 frames")
    if names is None:
        names = [Path(f).name if isinstance(f, (str, Path)) else f"cam_{i}" for i, f in enumerate(items)]

    per_cam = []
    for nm, f in zip(names, items):
        im = np.asarray(load_frame(f), "f4") / 255.0
        r, g, b = im[..., 0], im[..., 1], im[..., 2]
        y = im @ _LUMA_709
        lin = _srgb_to_linear(im)
        lr, lg, lb = lin[..., 0], lin[..., 1], lin[..., 2]
        ly = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb
        med_ev = math.log2((float(np.median(ly)) + 1e-4) / 0.18)
        p90_ev = math.log2((float(np.percentile(ly, 90)) + 1e-4) / 0.18)
        mid = (y > 0.10) & (y < 0.90) & (r > 0.03) & (g > 0.03) & (b > 0.03)
        if int(mid.sum()) >= 300:
            tint = float(np.median(np.log2((lg[mid] + 1e-4) / (np.sqrt(lr[mid] * lb[mid]) + 1e-4))))
            warm = float(np.median(np.log2((lr[mid] + 1e-4) / (lb[mid] + 1e-4))))
        else:
            tint, warm = 0.0, 0.0
        mx = np.maximum(np.maximum(r, g), b)
        mn = np.minimum(np.minimum(r, g), b)
        sat = np.divide(mx - mn, mx + 1e-6)
        lit = mx > 0.12
        sat_med = float(np.median(sat[lit])) if lit.any() else 0.0
        lo, hi = np.percentile(ly, [5, 95])
        dr_ev = math.log2((float(hi) + 1e-4) / (float(lo) + 1e-4))
        per_cam.append(dict(
            camera=nm,
            median_ev=round(med_ev, 3),
            p90_ev=round(p90_ev, 3),
            tint_ev=round(tint, 3),
            warmth_ev=round(warm, 3),
            sat_median=round(sat_med, 3),
            dynamic_range_ev=round(dr_ev, 3),
        ))

    keys = ("median_ev", "p90_ev", "tint_ev", "warmth_ev", "sat_median", "dynamic_range_ev")
    medians = {k: round(float(np.median([c[k] for c in per_cam])), 3) for k in keys}
    mads = {k: float(np.median([abs(c[k] - medians[k]) for c in per_cam])) for k in keys}

    # Adaptive thresholds: tight when other cameras agree (small MAD), conservative when scene naturally varies
    exp_thr = max(0.85, min(1.60, 0.85 + 2.5 * mads["median_ev"]))
    hi_thr = max(0.65, min(1.15, 0.50 + 2.0 * mads["p90_ev"]))
    tint_thr = max(0.35, 0.35 + 2.5 * mads["tint_ev"])
    warm_thr = max(0.45, 0.45 + 2.5 * mads["warmth_ev"])
    sat_thr = max(0.20, 0.20 + 2.5 * mads["sat_median"])

    outliers = []
    for c in per_cam:
        d_ev = round(c["median_ev"] - medians["median_ev"], 3)
        d_hi = round(c["p90_ev"] - medians["p90_ev"], 3)
        d_ti = round(c["tint_ev"] - medians["tint_ev"], 3)
        d_wa = round(c["warmth_ev"] - medians["warmth_ev"], 3)
        d_sa = round(c["sat_median"] - medians["sat_median"], 3)
        flags = []
        hints = []
        params = []
        if abs(d_ev) >= exp_thr or (abs(d_hi) >= hi_thr and d_ev * d_hi > 0 and abs(d_ev) >= 0.35):
            flags.append("exposure_outlier")
            if abs(d_ev) >= exp_thr:
                hints.append(f"exposure {'brighter' if d_ev > 0 else 'darker'} by {d_ev:+.2f} EV vs scene median")
            else:
                hints.append(f"highlights {'brighter' if d_hi > 0 else 'darker'} by {d_hi:+.2f} EV vs scene median")
            params.extend(["environment.tonemap_exposure", "light.light_energy"])
        if abs(d_ti) >= tint_thr:
            flags.append("tint_outlier")
            hints.append(f"white-balance tint {'greener' if d_ti > 0 else 'more magenta'} by {d_ti:+.2f} EV")
            params.extend(["environment.color_correction", "white_balance.tint"])
        if abs(d_wa) >= warm_thr:
            flags.append("temp_outlier")
            hints.append(f"color temperature {'warmer' if d_wa > 0 else 'cooler'} by {d_wa:+.2f} EV")
            params.extend(["light.color", "white_balance.temperature"])
        if abs(d_sa) >= sat_thr:
            flags.append("saturation_outlier")
            hints.append(f"saturation {'higher' if d_sa > 0 else 'lower'} by {d_sa:+.2f}")
            params.append("environment.adjustment_saturation")
        if flags:
            outliers.append(dict(
                camera=c["camera"],
                flags=flags,
                deltas=dict(median_ev=d_ev, p90_ev=d_hi, tint_ev=d_ti, warmth_ev=d_wa, sat_median=d_sa),
                instruction=f"Match {c['camera']} to scene continuity: " + "; ".join(hints) + ".",
                params=list(dict.fromkeys(params)),
            ))

    score = round(float(np.clip(100.0 - 25.0 * len(outliers), 0.0, 100.0)), 1)
    status = "warning" if outliers else "ok"
    if not outliers:
        verdict = f"All {len(per_cam)} cameras are visually consistent in exposure, white balance, and saturation."
    else:
        names_s = ", ".join(o["camera"] for o in outliers[:3])
        verdict = f"{len(outliers)}/{len(per_cam)} camera(s) drift from scene continuity: {names_s}."

    out = dict(
        schema_version="1.0",
        cameras=len(per_cam),
        status=status,
        consistency_score=score,
        verdict=verdict,
        outliers=outliers,
    )
    if not compact:
        out["medians"] = medians
        out["per_camera"] = per_cam
    return out


def audit_frame(frame, reference=None, *, fog_tau: float = 0.035, exp_tau: float = 0.15,
                contrast_tau: float = 0.08, tone_tau: float = 0.08,
                sat_tau: float = 0.30, tint_tau: float = 0.18,
                compact: bool = False, weights: str | Path = WEIGHTS) -> dict:
    """CPU-only multi-layer scene audit (lighting health + optics + color + texture; + paired checks with reference).

    Always includes an agent-ready `schema_version`, `score`, `verdict`, and prioritized `actions`
    list. Pass `compact=True` to return only the concise Director brief (~75% fewer tokens).
    """
    cur = load_frame(frame)
    health = light_health(cur)
    optics = optics_audit(cur)
    color = color_audit(cur)
    tex = texture_audit(cur, weights=weights)
    issues = []
    out = dict(light_health=health, optics=optics, color=color, texture=tex)
    if health["status"] != "ok":
        issues.append("light_health")
    for fl in optics["flags"]:
        issues.append(f"optics:{fl}")
    for fl in color["flags"]:
        issues.append(f"color:{fl}")
    if tex["status"] != "ok":
        issues.append(f"texture:{tex['predicted']}")
    if reference is not None:
        ref = load_frame(reference)
        defects = detect_defects(ref, cur)
        exp = recommend_exposure(ref, cur, tau=exp_tau)
        cnt = recommend_contrast(ref, cur, tau=contrast_tau)
        fog = recommend_fog(ref, cur, tau=fog_tau)
        tone_r = recommend_tone(ref, cur, tau=tone_tau)
        sat_r = recommend_saturation(ref, cur, tau=sat_tau)
        tint_r = recommend_tint(ref, cur, tau=tint_tau)
        out.update(defects=defects, exposure=exp, contrast=cnt, fog=fog,
                   tone=tone_r, saturation=sat_r, tint=tint_r)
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
        if sat_r["step"] != 0:
            issues.append("saturation")
        if tint_r["step"] != 0:
            issues.append("tint")
    out["issues"] = issues
    brief = director_brief(out)
    if compact:
        return brief
    out.update(brief)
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

    def audit(self, frame, reference=None, *, concept_reference=None, compact: bool = False) -> dict:
        """Full 5-layer scene audit (lighting health + optics + color + composition + texture;
        + paired checks with same-camera `reference`; + cross-domain layout match with `concept_reference`).
        """
        cur = load_frame(frame)
        seg = self.segment(cur)
        fc = self.cfg.get("fog", {})
        ec = self.cfg.get("exposure", {})
        cc = self.cfg.get("contrast", {})
        tc = self.cfg.get("tone_pairwise", {})
        colc = self.cfg.get("color", {})
        out = audit_frame(
            cur, reference,
            fog_tau=float(fc.get("tau", 0.035)),
            exp_tau=float(ec.get("tau", 0.15)),
            contrast_tau=float(cc.get("tau", 0.08)),
            tone_tau=float(tc.get("tau", 0.08)),
            sat_tau=float(colc.get("sat_tau", 0.30)),
            tint_tau=float(colc.get("tint_tau", 0.18)),
            weights=self.weights_dir,
        )
        comp = composition_audit(cur, seg)
        out["composition"] = comp
        if comp["status"] != "ok":
            out["issues"].append("composition")
        if concept_reference is not None:
            vm = self.visual_match(concept_reference, cur)
            out["visual_match"] = vm
            if vm["match_score"] < 60.0:
                out["issues"].append("concept_layout_mismatch")
        brief = director_brief(out)
        if compact:
            return brief
        out.update(brief)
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
