"""Fast CPU-only unit & physics-invariant regression suite for scene-tone-match.

Runs in < 4 seconds with zero external assets, GPU, or network downloads.
"""
import json
import math
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

import scene_tone_match as stm
from scene_tone_match import (
    audit_frame,
    color_audit,
    composition_audit,
    contrast_delta,
    detect_defects,
    director_brief,
    exposure_delta,
    fog_delta,
    light_health,
    multi_cam_consistency,
    optics_audit,
    recommend_saturation,
    recommend_tint,
    saturation_delta,
    texture_audit,
    tiling_audit,
    tint_delta,
    tone_delta,
)
from scene_tone_match.mcp_server import handle_request


def _make_scene(seed: int = 42) -> np.ndarray:
    """Rich synthetic textured 960x600 scene with smooth sky, textured ground, and walls."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:600, 0:960].astype("f4")
    im = np.zeros((600, 960, 3), dtype="f4")
    # Smooth sky gradient + warm horizon (lets 8-bit banding tests exercise smooth gradients)
    t = np.clip(y / 230.0, 0.0, 1.0)
    im[y < 230] = np.stack([0.28 + 0.36 * t, 0.44 + 0.24 * t, 0.72 - 0.10 * t], axis=-1)[y < 230]
    # Textured warm-stone ground + dark shadow + architectural walls
    im[y >= 230] = [0.42, 0.35, 0.26]
    im[160:460, 110:330] = [0.56, 0.44, 0.33]
    im[180:430, 620:850] = [0.24, 0.34, 0.42]
    im[440:590, 360:600] = [0.16, 0.14, 0.12]
    tex = np.zeros_like(im)
    for k, amp in ((5, 0.055), (13, 0.050), (31, 0.045)):
        n = rng.uniform(0.0, 255.0, (600 // k + 1, 960 // k + 1, 3)).astype("u1")
        up = np.asarray(Image.fromarray(n).resize((960, 600), Image.BILINEAR), "f4") / 255.0
        tex += (up * 2.0 - 1.0) * amp
    # Apply surface texture everywhere except the smooth sky region
    sky = (y < 230) & ~(((x >= 110) & (x < 330) & (y >= 160)) | ((x >= 620) & (x < 850) & (y >= 180)))
    im[~sky] += tex[~sky]
    return np.clip(im, 0.015, 0.96)


def _to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype("u1"))


def _srgb_lin(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _lin_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def test_clean_baseline_all_layers():
    im = _make_scene(1)
    pil = _to_pil(im)
    assert light_health(pil)["status"] == "ok"
    assert optics_audit(pil)["status"] == "ok"
    assert color_audit(pil)["status"] == "ok"
    assert texture_audit(pil)["predicted"] == "clean"
    assert tiling_audit(pil)["status"] == "ok"
    brief = audit_frame(pil, reference=pil, compact=True)
    assert brief["schema_version"] == "1.0"
    assert brief["status"] == "ok"
    assert brief["actions"] == []
    assert "lighting_key" in brief["profile"]
    assert "lr_balance" in brief["profile"]


def test_exposure_contrast_fog_tone_orthogonality():
    base = _make_scene(2)
    p0 = _to_pil(base)
    p_exp = _to_pil(_lin_srgb(_srgb_lin(base) * 1.8))
    ev, al = exposure_delta(p0, p_exp)
    assert al and ev > 0.50
    assert detect_defects(p0, p_exp)["defect_type"] == "clean"

    p_cnt = _to_pil(np.clip(0.5 + 1.45 * (base - 0.5), 0.0, 1.0))
    cd, cal = contrast_delta(p0, p_cnt)
    assert cal and cd > 0.25
    assert detect_defects(p0, p_cnt)["defect_type"] == "clean"

    # Depth-dependent Koschmieder fog (denser near horizon, lighter in foreground)
    yy = np.linspace(0.0, 1.0, 600, dtype="f4")[:, None, None]
    alpha_fog = np.clip(0.62 * np.exp(-2.2 * np.abs(yy - 0.38)), 0.06, 0.62)
    p_fog = _to_pil((1.0 - alpha_fog) * base + alpha_fog * np.array([0.74, 0.78, 0.84], "f4"))
    fd, fal = fog_delta(p0, p_fog)
    assert fal and fd > 0.15
    assert detect_defects(p0, p_fog)["defect_type"] == "clean"

    p_warm = _to_pil(_lin_srgb(_srgb_lin(base) * np.array([1.35, 1.02, 0.72], "f4")))
    td, tal = tone_delta(p0, p_warm)
    assert tal and td > 0.50
    assert detect_defects(p0, p_warm)["defect_type"] == "clean"


def test_defects_micro_shift_immunity_and_missing_prop():
    base = _make_scene(3)
    p0 = _to_pil(base)
    # 3-pixel horizontal micro-shift must stay clean & aligned
    p_shift = _to_pil(np.roll(base, 3, axis=1))
    d_sh = detect_defects(p0, p_shift)
    assert d_sh["defect_type"] == "clean"
    assert "micro_shift_px" in d_sh

    # Missing/changed 3D object under 3-px shift must still be caught with bbox
    mod = base.copy()
    mod[220:360, 410:550] = 0.85
    d_miss = detect_defects(p0, _to_pil(np.roll(mod, 3, axis=1)))
    assert d_miss["defect_type"] == "geometry_defect"
    assert d_miss["bbox"] is not None

    # Large 40-px shift must be caught as camera_shift
    d_big = detect_defects(p0, _to_pil(np.roll(base, 40, axis=1)))
    assert d_big["defect_type"] == "camera_shift"

    # All-black frame must be caught as broken_frame
    assert detect_defects(p0, _to_pil(np.zeros_like(base)))["defect_type"] == "broken_frame"


def test_texture_audit_checker_magenta_and_hard_negatives():
    base = _make_scene(4)
    # Rotated 30-deg checkerboard patch
    yy, xx = np.mgrid[0:180, 0:180].astype("f4")
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    u, v = (xx * c - yy * s) / 10.0, (xx * s + yy * c) / 10.0
    chk = (((np.floor(u).astype("i4") + np.floor(v).astype("i4")) & 1) == 0).astype("f4")
    im_chk = base.copy()
    im_chk[210:390, 390:570] = np.stack([chk, chk, chk], axis=-1) * 0.90 + 0.05
    r_chk = texture_audit(_to_pil(im_chk))
    assert r_chk["predicted"] == "checkerboard_uv"
    assert r_chk["bbox"] is not None

    # Shadowed non-emissive missing magenta
    im_mag = base.copy()
    im_mag[210:370, 400:560] = [0.46, 0.03, 0.40]
    assert texture_audit(_to_pil(im_mag))["predicted"] == "missing_magenta"

    # Hard negative: bright neon-pink sign must NOT trigger missing_magenta
    im_neon = base.copy()
    im_neon[210:370, 400:560] = [0.95, 0.36, 0.64]
    assert texture_audit(_to_pil(im_neon))["predicted"] != "missing_magenta"


def test_optics_audit_blur_dof_noise_fireflies_banding():
    base = _make_scene(5)
    p0 = _to_pil(base)

    # Full-frame defocus blur
    p_blur = p0.filter(ImageFilter.GaussianBlur(radius=4.5))
    assert "defocus_blur" in optics_audit(p_blur)["flags"]
    # Director brief suppresses cascading false camera_shift / fog / clay fallout
    brief_b = audit_frame(p_blur, reference=p0, compact=True)
    assert brief_b["actions"][0]["code"] == "defocus_blur"
    assert "camera_shift" not in [a["code"] for a in brief_b["actions"]]

    # Hard negative: intentional shallow DoF bokeh (sharp center, blurred bg)
    bg = np.asarray(p0.filter(ImageFilter.GaussianBlur(radius=5.0)), "f4") / 255.0
    yy, xx = np.mgrid[0:600, 0:960].astype("f4")
    alpha = np.clip((np.hypot((xx - 480.0) / 240.0, (yy - 300.0) / 160.0) - 0.75) / 0.5, 0.0, 1.0)[..., None]
    assert "defocus_blur" not in optics_audit(_to_pil(base * (1.0 - alpha) + bg * alpha))["flags"]

    # High-ISO noise
    rng = np.random.default_rng(99)
    p_noise = _to_pil(base + rng.normal(0.0, 0.085, base.shape).astype("f4"))
    assert "high_noise" in optics_audit(p_noise)["flags"]

    # Path-tracing fireflies
    ff = base.copy()
    m = rng.random((600, 960)) < 0.004
    ff[m] = 0.98
    assert "fireflies" in optics_audit(_to_pil(ff))["flags"]

    # 8-bit gradient banding
    p_band = _to_pil(np.round(base * 12.0) / 12.0)
    assert "banding" in optics_audit(p_band)["flags"]


def test_color_audit_casts_saturation_and_paired_deltas():
    base = _make_scene(6)
    p0 = _to_pil(base)

    p_green = _to_pil(base * np.array([0.74, 1.12, 0.76], "f4"))
    assert "green_cast" in color_audit(p_green)["flags"]
    td, tal = tint_delta(p0, p_green)
    assert tal and td > 0.80
    assert recommend_tint(p0, p_green)["step"] == -1
    # Merged brief avoids duplicate green_cast + tint_shift
    bg = audit_frame(p_green, reference=p0, compact=True)
    codes_g = [a["code"] for a in bg["actions"]]
    assert "tint_shift" in codes_g and "green_cast" not in codes_g

    # Intentional golden hour must NOT trigger green_cast or purple_cast
    p_warm = _to_pil(base * np.array([1.14, 1.02, 0.84], "f4"))
    cw = color_audit(p_warm)
    assert "green_cast" not in cw["flags"] and "purple_cast" not in cw["flags"]

    # Desaturation & oversaturation
    y = (0.2126 * base[..., 0] + 0.7152 * base[..., 1] + 0.0722 * base[..., 2])[..., None]
    p_desat = _to_pil(y + 0.18 * (base - y))
    p_over = _to_pil(np.clip(y + 2.4 * (base - y), 0.0, 1.0))
    assert recommend_saturation(p0, p_desat)["step"] == 1
    assert recommend_saturation(p0, p_over)["step"] == -1


def test_tiling_audit_detects_organic_uv_repetition():
    base = _make_scene(7)
    assert tiling_audit(_to_pil(base))["status"] == "ok"
    # Tile a 64x64 organic textured patch across the ground
    tiled = base.copy()
    patch = base[320:384, 420:484].copy()
    tiled[260:600, :] = np.tile(patch, (6, 16, 1))[:340, :960]
    res = tiling_audit(_to_pil(tiled))
    assert res["status"] == "warning"
    assert res["flag"] == "uv_tiling_repetition"
    assert 56 <= res["period_px"] <= 72


def test_multi_cam_consistency_catches_outlier_camera():
    cams = [_to_pil(_make_scene(10 + i)) for i in range(4)]
    names = [f"cam{i}.png" for i in range(4)]
    res_ok = multi_cam_consistency(cams, names=names, compact=True)
    assert res_ok["status"] == "ok"
    assert res_ok["outliers"] == []

    # Inject a green-cast + overexposed outlier on cam2
    bad = _make_scene(12)
    bad = np.clip(_lin_srgb(_srgb_lin(bad) * 2.4) * np.array([0.74, 1.12, 0.76], "f4"), 0.0, 1.0)
    cams_bad = [cams[0], cams[1], _to_pil(bad), cams[3]]
    res_bad = multi_cam_consistency(cams_bad, names=names, compact=True)
    assert res_bad["status"] == "warning"
    out_cams = [o["camera"] for o in res_bad["outliers"]]
    assert "cam2.png" in out_cams
    fl = res_bad["outliers"][out_cams.index("cam2.png")]["flags"]
    assert "tint_outlier" in fl and "exposure_outlier" in fl


def test_mcp_server_jsonrpc_handshake_and_tool_call(tmp_path: Path):
    p = tmp_path / "clean.png"
    _to_pil(_make_scene(20)).save(p)

    r_init = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert r_init["result"]["serverInfo"]["name"] == "scene-tone-match"
    assert r_init["result"]["serverInfo"]["version"] == stm.__version__

    r_list = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in r_list["result"]["tools"]}
    assert {"audit_frame", "scan_folder", "multi_cam_consistency", "tiling_audit"} <= tool_names

    r_call = handle_request({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "audit_frame", "arguments": {"frame": str(p), "compact": True}},
    })
    assert not r_call["result"]["isError"]
    payload = json.loads(r_call["result"]["content"][0]["text"])
    assert payload["schema_version"] == "1.0"
    assert payload["status"] == "ok"


def test_composition_audit_framing_flags():
    pil = _to_pil(_make_scene(25))
    # Balanced 3-band depth & surface classes -> ok
    classes = np.zeros((30, 48), dtype="i4")
    classes[:10, :] = 2
    classes[10:20, :] = 1
    depth = np.zeros((30, 48), dtype="i4")
    depth[:10, :] = 2
    depth[10:20, :] = 1
    r_ok = composition_audit(pil, {"classes": classes, "depth": depth})
    assert r_ok["status"] == "ok" and r_ok["flags"] == []

    # Blocked camera (near >= 0.72) -> warning
    r_blk = composition_audit(pil, {"classes": classes, "depth": np.zeros((30, 48), dtype="i4")})
    assert r_blk["status"] == "warning" and "blocked_camera" in r_blk["flags"]


def test_thin_magenta_highlight_plateau_and_p90_consistency():
    base = _make_scene(30)
    # Thin narrow vertical missing-magenta post (10x70 px — too thin for 24x24 tile majority)
    im_thin = base.copy()
    im_thin[220:290, 470:480] = [0.95, 0.02, 0.92]
    r_thin = texture_audit(_to_pil(im_thin))
    assert r_thin["predicted"] == "missing_magenta"
    assert r_thin["bbox"] is not None

    # ACES/Filmic highlight compression plateau (top 15% clamped onto flat 0.86 shoulder)
    im_hl = base.copy()
    im_hl[:110, :] = 0.86
    assert "highlight_compression" in light_health(_to_pil(im_hl))["flags"]

    # Multi-cam p90 highlight outlier when shadow/ground softens median EV (both shift same direction)
    cams = [_to_pil(_make_scene(40 + i)) for i in range(4)]
    names = [f"c{i}.png" for i in range(4)]
    bad_hi = _lin_srgb(_srgb_lin(_make_scene(43)) * 1.65)
    mc = multi_cam_consistency([cams[0], cams[1], cams[2], _to_pil(bad_hi)], names=names, compact=True)
    assert any(o["camera"] == "c3.png" and "exposure_outlier" in o["flags"] for o in mc["outliers"])

    # Director brief surfaces concept_layout_mismatch when visual_match < 60
    rep = audit_frame(_to_pil(base))
    rep["visual_match"] = {
        "match_score": 45.0,
        "weakest_regions": [{
            "name": "mid-right", "score": 32.0, "bbox": [640, 200, 960, 400],
            "ref_dominant": {"class": "structure", "depth": "mid"},
            "cur_dominant": {"class": "ground", "depth": "mid"},
        }],
    }
    br = director_brief(rep)
    assert any(a["code"] == "concept_layout_mismatch" for a in br["actions"])
