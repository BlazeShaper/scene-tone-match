"""Command line.

python -m scene_tone_match tone FRAME
python -m scene_tone_match recommend REFERENCE CURRENT
python -m scene_tone_match fog-delta BEFORE AFTER
python -m scene_tone_match recommend-fog REFERENCE CURRENT [--fog-tau 0.035]
python -m scene_tone_match exposure-delta BEFORE AFTER
python -m scene_tone_match recommend-exposure REFERENCE CURRENT [--exp-tau 0.15]
python -m scene_tone_match contrast-delta BEFORE AFTER
python -m scene_tone_match recommend-contrast REFERENCE CURRENT [--contrast-tau 0.08]
python -m scene_tone_match tone-delta BEFORE AFTER
python -m scene_tone_match recommend-tone REFERENCE CURRENT [--tone-tau 0.08]
python -m scene_tone_match saturation-delta BEFORE AFTER
python -m scene_tone_match recommend-saturation REFERENCE CURRENT [--sat-tau 0.30]
python -m scene_tone_match tint-delta BEFORE AFTER
python -m scene_tone_match recommend-tint REFERENCE CURRENT [--tint-tau 0.18]
python -m scene_tone_match light-health FRAME
python -m scene_tone_match optics-audit FRAME
python -m scene_tone_match color-audit FRAME
python -m scene_tone_match tiling-audit FRAME
python -m scene_tone_match consistency FOLDER [--compact]
python -m scene_tone_match detect-defects REFERENCE CURRENT
python -m scene_tone_match texture-audit FRAME
python -m scene_tone_match composition FRAME
python -m scene_tone_match visual-match REFERENCE CURRENT
python -m scene_tone_match camera-diversity FOLDER [--threshold 0.72]
python -m scene_tone_match audit FRAME [--reference REF] [--cpu-only]
python -m scene_tone_match scan REF_FOLDER CUR_FOLDER [--cal cal.json] [--cpu-only | --fog-only] [--out report.json]
python -m scene_tone_match segment FRAME --out masks.png
python -m scene_tone_match style REFERENCE
python -m scene_tone_match calibrate FRAMES_FOLDER --out cal.json
python -m scene_tone_match --cal cal.json recommend REFERENCE CURRENT   (same camera only)
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .model import (
    SceneToneMatch,
    fog_delta,
    recommend_fog,
    exposure_delta,
    recommend_exposure,
    contrast_delta,
    recommend_contrast,
    tone_delta,
    recommend_tone,
    saturation_delta,
    recommend_saturation,
    tint_delta,
    recommend_tint,
    light_health,
    optics_audit,
    color_audit,
    tiling_audit,
    multi_cam_consistency,
    detect_defects,
    texture_audit,
    audit_frame,
)

CLASS_COLORS = np.array([[201, 162, 92], [222, 92, 70], [86, 120, 190]], "u1")
DEPTH_COLORS = np.array([[245, 245, 245], [150, 150, 150], [50, 50, 50]], "u1")


def main():
    p = argparse.ArgumentParser(prog="scene_tone_match")
    p.add_argument("--dino", help="local path or hub id of DINOv2-small")
    p.add_argument("--device")
    p.add_argument("--cal", help="calibration file from the calibrate command; sets the tone threshold")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tone"); t.add_argument("frame")
    r = sub.add_parser("recommend"); r.add_argument("reference"); r.add_argument("current")
    fd = sub.add_parser("fog-delta"); fd.add_argument("before"); fd.add_argument("after")
    rf = sub.add_parser("recommend-fog"); rf.add_argument("reference"); rf.add_argument("current")
    rf.add_argument("--fog-tau", type=float, default=0.035)
    ed = sub.add_parser("exposure-delta"); ed.add_argument("before"); ed.add_argument("after")
    re = sub.add_parser("recommend-exposure"); re.add_argument("reference"); re.add_argument("current")
    re.add_argument("--exp-tau", type=float, default=0.15)
    cd = sub.add_parser("contrast-delta"); cd.add_argument("before"); cd.add_argument("after")
    rc = sub.add_parser("recommend-contrast"); rc.add_argument("reference"); rc.add_argument("current")
    rc.add_argument("--contrast-tau", type=float, default=0.08)
    td = sub.add_parser("tone-delta"); td.add_argument("before"); td.add_argument("after")
    rt = sub.add_parser("recommend-tone"); rt.add_argument("reference"); rt.add_argument("current")
    rt.add_argument("--tone-tau", type=float, default=0.08)
    sd_p = sub.add_parser("saturation-delta"); sd_p.add_argument("before"); sd_p.add_argument("after")
    rs_p = sub.add_parser("recommend-saturation"); rs_p.add_argument("reference"); rs_p.add_argument("current")
    rs_p.add_argument("--sat-tau", type=float, default=0.30)
    ti_p = sub.add_parser("tint-delta"); ti_p.add_argument("before"); ti_p.add_argument("after")
    rti_p = sub.add_parser("recommend-tint"); rti_p.add_argument("reference"); rti_p.add_argument("current")
    rti_p.add_argument("--tint-tau", type=float, default=0.18)
    lh = sub.add_parser("light-health"); lh.add_argument("frame")
    oa = sub.add_parser("optics-audit"); oa.add_argument("frame")
    ca = sub.add_parser("color-audit"); ca.add_argument("frame")
    ti_a = sub.add_parser("tiling-audit"); ti_a.add_argument("frame")
    mc = sub.add_parser("consistency"); mc.add_argument("folder")
    mc.add_argument("--compact", action="store_true", help="emit concise continuity summary")
    dd = sub.add_parser("detect-defects"); dd.add_argument("reference"); dd.add_argument("current")
    ta = sub.add_parser("texture-audit"); ta.add_argument("frame")
    co = sub.add_parser("composition"); co.add_argument("frame")
    vm = sub.add_parser("visual-match"); vm.add_argument("reference"); vm.add_argument("current")
    cv = sub.add_parser("camera-diversity"); cv.add_argument("folder")
    cv.add_argument("--threshold", type=float, default=0.72)
    au = sub.add_parser("audit"); au.add_argument("frame")
    au.add_argument("--reference", help="optional same-camera reference frame")
    au.add_argument("--concept", help="optional cross-domain concept art / photo reference for layout match")
    au.add_argument("--cpu-only", action="store_true", help="CPU-only audit (skip composition)")
    au.add_argument("--compact", action="store_true", help="emit concise agent-ready Director brief (~75% fewer tokens)")
    au.add_argument("--fog-tau", type=float, default=0.035)
    au.add_argument("--exp-tau", type=float, default=0.15)
    au.add_argument("--contrast-tau", type=float, default=0.08)
    au.add_argument("--tone-tau", type=float, default=0.08)
    au.add_argument("--sat-tau", type=float, default=0.30)
    au.add_argument("--tint-tau", type=float, default=0.18)
    sc = sub.add_parser("scan"); sc.add_argument("ref_folder"); sc.add_argument("cur_folder")
    sc.add_argument("--fog-tau", type=float, default=0.035)
    sc.add_argument("--exp-tau", type=float, default=0.15)
    sc.add_argument("--contrast-tau", type=float, default=0.08)
    sc.add_argument("--tone-tau", type=float, default=0.08)
    sc.add_argument("--sat-tau", type=float, default=0.30)
    sc.add_argument("--tint-tau", type=float, default=0.18)
    sc.add_argument("--fog-only", action="store_true", help="CPU-only fog scan (no DINOv2 needed)")
    sc.add_argument("--cpu-only", action="store_true", help="CPU-only 5-layer scan (no DINOv2 needed)")
    sc.add_argument("--compact", action="store_true", help="emit concise agent-ready Director briefs per flagged frame")
    sc.add_argument("--out", help="optional JSON output path")
    s = sub.add_parser("segment"); s.add_argument("frame"); s.add_argument("--out", default="masks.png")
    st = sub.add_parser("style"); st.add_argument("reference")
    c = sub.add_parser("calibrate"); c.add_argument("folder"); c.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "fog-delta":
        d, aligned = fog_delta(a.before, a.after)
        print(json.dumps(dict(delta=round(d, 4), aligned=aligned), indent=1))
        return
    if a.cmd == "recommend-fog":
        print(json.dumps(recommend_fog(a.reference, a.current, tau=a.fog_tau), indent=1))
        return
    if a.cmd == "exposure-delta":
        d, aligned = exposure_delta(a.before, a.after)
        print(json.dumps(dict(delta=round(d, 4), aligned=aligned), indent=1))
        return
    if a.cmd == "recommend-exposure":
        print(json.dumps(recommend_exposure(a.reference, a.current, tau=a.exp_tau), indent=1))
        return
    if a.cmd == "contrast-delta":
        d, aligned = contrast_delta(a.before, a.after)
        print(json.dumps(dict(delta=round(d, 4), aligned=aligned), indent=1))
        return
    if a.cmd == "recommend-contrast":
        print(json.dumps(recommend_contrast(a.reference, a.current, tau=a.contrast_tau), indent=1))
        return
    if a.cmd == "tone-delta":
        d, aligned = tone_delta(a.before, a.after)
        print(json.dumps(dict(delta=round(d, 4), aligned=aligned), indent=1))
        return
    if a.cmd == "recommend-tone":
        print(json.dumps(recommend_tone(a.reference, a.current, tau=a.tone_tau), indent=1))
        return
    if a.cmd == "saturation-delta":
        d, aligned = saturation_delta(a.before, a.after)
        print(json.dumps(dict(delta=round(d, 4), aligned=aligned), indent=1))
        return
    if a.cmd == "recommend-saturation":
        print(json.dumps(recommend_saturation(a.reference, a.current, tau=a.sat_tau), indent=1))
        return
    if a.cmd == "tint-delta":
        d, aligned = tint_delta(a.before, a.after)
        print(json.dumps(dict(delta=round(d, 4), aligned=aligned), indent=1))
        return
    if a.cmd == "recommend-tint":
        print(json.dumps(recommend_tint(a.reference, a.current, tau=a.tint_tau), indent=1))
        return
    if a.cmd == "light-health":
        print(json.dumps(light_health(a.frame), indent=1))
        return
    if a.cmd == "optics-audit":
        print(json.dumps(optics_audit(a.frame), indent=1))
        return
    if a.cmd == "color-audit":
        print(json.dumps(color_audit(a.frame), indent=1))
        return
    if a.cmd == "tiling-audit":
        print(json.dumps(tiling_audit(a.frame), indent=1))
        return
    if a.cmd == "consistency":
        fs = sorted(f for f in Path(a.folder).iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
        print(json.dumps(multi_cam_consistency(fs, compact=a.compact), indent=1))
        return
    if a.cmd == "detect-defects":
        print(json.dumps(detect_defects(a.reference, a.current), indent=1))
        return
    if a.cmd == "texture-audit":
        print(json.dumps(texture_audit(a.frame), indent=1))
        return
    if a.cmd == "audit" and a.cpu_only:
        print(json.dumps(audit_frame(a.frame, a.reference, fog_tau=a.fog_tau,
                                     exp_tau=a.exp_tau, contrast_tau=a.contrast_tau,
                                     tone_tau=a.tone_tau, sat_tau=a.sat_tau,
                                     tint_tau=a.tint_tau, compact=a.compact), indent=1))
        return
    if a.cmd == "scan":
        ref_dir, cur_dir = Path(a.ref_folder), Path(a.cur_folder)
        refs = {f.name: f for f in sorted(ref_dir.iterdir()) if f.suffix.lower() in (".png", ".jpg", ".jpeg")}
        pairs = [(name, refs[name], cur_dir / name) for name in refs if (cur_dir / name).exists()]
        m = None
        if not a.fog_only and not a.cpu_only and a.cal:
            m = SceneToneMatch(dino=a.dino, device=a.device)
            m.set_tau(json.loads(Path(a.cal).read_text(encoding="utf-8"))["tau"])
        flagged, clean = [], []
        for name, rp, cp in pairs:
            if a.fog_only:
                fr = recommend_fog(rp, cp, tau=a.fog_tau)
                issue = "fog" if fr["step"] != 0 else None
                entry = dict(frame=name, issue=issue, fog=fr)
            else:
                res = audit_frame(
                    cp, rp, fog_tau=a.fog_tau, exp_tau=a.exp_tau,
                    contrast_tau=a.contrast_tau, tone_tau=a.tone_tau,
                    sat_tau=a.sat_tau, tint_tau=a.tint_tau,
                )
                if m is not None:
                    res["tone"] = m.recommend(rp, cp)
                    from .model import director_brief
                    res.update(director_brief(res))
                acts = res["actions"]
                issue = acts[0]["code"] if acts else None
                if a.compact:
                    entry = dict(frame=name, status=res["status"], score=res["score"],
                                 verdict=res["verdict"], actions=acts)
                else:
                    entry = dict(frame=name, issue=issue, status=res["status"],
                                 score=res["score"], verdict=res["verdict"], actions=acts,
                                 defects=res["defects"], texture=res["texture"],
                                 optics=res["optics"], color=res["color"],
                                 exposure=res["exposure"], contrast=res["contrast"],
                                 fog=res["fog"], tone=res["tone"],
                                 saturation=res["saturation"], tint=res["tint"],
                                 health=res["light_health"])
            (flagged if issue else clean).append(entry)
        report = dict(schema_version="1.0", total=len(pairs), flagged=len(flagged),
                      clean=len(clean), issues=flagged)
        if a.out:
            Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(json.dumps(report, indent=1))
        return
    m = SceneToneMatch(dino=a.dino, device=a.device)
    if a.cal:
        m.set_tau(json.loads(Path(a.cal).read_text(encoding="utf-8"))["tau"])
    if a.cmd == "tone":
        print(json.dumps(dict(tone=round(m.tone(a.frame), 3))))
    elif a.cmd == "composition":
        print(json.dumps(m.composition_audit(a.frame), indent=1))
    elif a.cmd == "visual-match":
        print(json.dumps(m.visual_match(a.reference, a.current), indent=1))
    elif a.cmd == "camera-diversity":
        fs = sorted(f for f in Path(a.folder).iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
        print(json.dumps(m.camera_diversity(fs, threshold=a.threshold), indent=1))
    elif a.cmd == "audit":
        m.set_fog_tau(a.fog_tau)
        m.set_exposure_tau(a.exp_tau)
        m.set_contrast_tau(a.contrast_tau)
        m.set_pairwise_tone_tau(a.tone_tau)
        print(json.dumps(m.audit(a.frame, a.reference, concept_reference=a.concept, compact=a.compact), indent=1))
    elif a.cmd == "calibrate":
        fs = sorted(f for f in Path(a.folder).iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
        r = m.calibrate(fs)
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=1), encoding="utf-8")
        print(json.dumps(r, indent=1))
    elif a.cmd == "style":
        from .style import StyleReader
        r = StyleReader(base=m).read(a.reference)
        r["godot_job"] = StyleReader.godot_job(r["levels"])
        print(json.dumps(r, indent=1))
    elif a.cmd == "recommend":
        print(json.dumps(m.recommend(a.reference, a.current), indent=1))
    else:
        seg = m.segment(a.frame)
        left = Image.fromarray(CLASS_COLORS[seg["classes"]]).resize((480, 300), Image.Resampling.NEAREST)
        right = Image.fromarray(DEPTH_COLORS[seg["depth"]]).resize((480, 300), Image.Resampling.NEAREST)
        out = Image.new("RGB", (960, 300)); out.paste(left, (0, 0)); out.paste(right, (480, 0)); out.save(a.out)
        print(json.dumps(dict(saved=a.out, class_share=np.bincount(seg["classes"].ravel(), minlength=3).tolist(),
                              depth_share=np.bincount(seg["depth"].ravel(), minlength=3).tolist())))


if __name__ == "__main__":
    main()
