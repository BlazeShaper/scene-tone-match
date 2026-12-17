"""Command line.

python -m scene_tone_match tone FRAME
python -m scene_tone_match recommend REFERENCE CURRENT
python -m scene_tone_match fog-delta BEFORE AFTER
python -m scene_tone_match recommend-fog REFERENCE CURRENT [--fog-tau 0.035]
python -m scene_tone_match scan REF_FOLDER CUR_FOLDER [--cal cal.json] [--fog-only] [--out report.json]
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
from .model import SceneToneMatch, fog_delta, recommend_fog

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
    sc = sub.add_parser("scan"); sc.add_argument("ref_folder"); sc.add_argument("cur_folder")
    sc.add_argument("--fog-tau", type=float, default=0.035)
    sc.add_argument("--fog-only", action="store_true", help="CPU-only fog scan (no DINOv2 needed)")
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
    if a.cmd == "scan":
        ref_dir, cur_dir = Path(a.ref_folder), Path(a.cur_folder)
        refs = {f.name: f for f in sorted(ref_dir.iterdir()) if f.suffix.lower() in (".png", ".jpg", ".jpeg")}
        pairs = [(name, refs[name], cur_dir / name) for name in refs if (cur_dir / name).exists()]
        m = None
        if not a.fog_only:
            m = SceneToneMatch(dino=a.dino, device=a.device)
            if a.cal:
                m.set_tau(json.loads(Path(a.cal).read_text(encoding="utf-8"))["tau"])
        flagged, clean = [], []
        for name, rp, cp in pairs:
            fr = recommend_fog(rp, cp, tau=a.fog_tau)
            tr = m.recommend(rp, cp) if m is not None else None
            issue = "fog" if fr["step"] != 0 else ("tone" if (tr and tr["step"] != 0) else None)
            entry = dict(frame=name, issue=issue, fog=fr)
            if tr is not None:
                entry["tone"] = tr
            (flagged if issue else clean).append(entry)
        report = dict(total=len(pairs), flagged=len(flagged), clean=len(clean), issues=flagged)
        if a.out:
            Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(json.dumps(report, indent=1))
        return
    m = SceneToneMatch(dino=a.dino, device=a.device)
    if a.cal:
        m.set_tau(json.loads(Path(a.cal).read_text(encoding="utf-8"))["tau"])
    if a.cmd == "tone":
        print(json.dumps(dict(tone=round(m.tone(a.frame), 3))))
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
