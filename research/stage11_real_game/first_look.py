"""scene-tone-match v9 (0.6) gercek oyun denemesi.
Calistir: <torch python> -I analiz.py <deneme_klasoru> <repo> <dino>
A) f1 (oyundaki hali) karelerinde 5 ayarin okumasi
B) sis: ayni pozda f0 < f1 < f3 siralamasi (oyun sisi calisma aninda 0x/1x/3x)
C) ton: f1 karesine egitim motorunun grade carpanı (-1/0/+1) uygulanir; tone() siralamasi ve recommend yonu
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image

root, repo, dino = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sys.path.insert(0, repo)
from scene_tone_match.model import SceneToneMatch, load_frame
from scene_tone_match.style import StyleReader, SETTINGS, NAMES

m = SceneToneMatch(dino=dino)
r = StyleReader(base=m)


def scores(im):
    x = r.features(im)
    c = x[-144:] if r.ext >= 2 else None
    a = r._scores(x)
    b = r._scores(r.features(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT), chroma=c))
    return [np.asarray(a[i] + b[i], "f8") for i in range(5)]


def summarize(s):
    out = {}
    for i, n in enumerate(NAMES):
        k = int(s[i].argmax()); top = np.sort(s[i])[::-1]
        out[n] = dict(label=SETTINGS[n][k], level=k, margin=round(float(top[0] - top[1]), 3),
                      scores=[round(float(v), 3) for v in s[i]])
    return out


def s2l(c):
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def l2s(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def grade(im, g):
    a = np.asarray(im.convert("RGB"), "f8") / 255.
    t = np.array([1 + .36 * g, 1 + .018 * g, 1 - .35 * g])
    return Image.fromarray((l2s(s2l(a) * t) * 255 + .5).astype("u1"))


poses = sorted(p.stem for p in (root / "kareler/f1").glob("*.png"))
res = {}
for n in poses:
    row = {}
    for f in ["f0", "f1", "f3"]:
        im = load_frame(root / f"kareler/{f}/{n}.png")
        row[f] = summarize(scores(im))
    base = load_frame(root / f"kareler/f1/{n}.png")
    tones = {}
    for g in (-1, 0, 1):
        gi = grade(base, g)
        tones[g] = dict(tone=m.tone(gi), style_tone=summarize(scores(gi))["tone"])
        if g == 1 and n in poses[:6]:
            gi.save(root / f"ornek_sicak_{n}.png")
    row["grade"] = {str(k): dict(tone=round(v["tone"], 3), style=v["style_tone"]["label"],
                                 margin=v["style_tone"]["margin"]) for k, v in tones.items()}
    res[n] = row
    print(n, row["f1"]["theme"]["label"], row["f1"]["shading"]["label"], row["f1"]["design"]["label"],
          [row[f]["fog"]["label"] for f in ("f0", "f1", "f3")],
          [round(tones[g]["tone"], 2) for g in (-1, 0, 1)], flush=True)

(root / "sonuc.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

# ---- ozet
N = len(poses)
oz = {"kare_sayisi": N}
for n in NAMES:
    from collections import Counter
    c = Counter(res[p]["f1"][n]["label"] for p in poses)
    mg = [res[p]["f1"][n]["margin"] for p in poses]
    oz[f"A_{n}"] = dict(dagilim=dict(c.most_common()), margin_medyan=round(float(np.median(mg)), 3))
fi = lambda p, f: res[p][f]["fog"]["scores"][2] - res[p][f]["fog"]["scores"][0]  # dense - clear
lv = lambda p, f: res[p][f]["fog"]["level"]
oz["B_sis"] = dict(
    skor_sirasi_f0_f1_f3=sum(fi(p, "f0") < fi(p, "f1") < fi(p, "f3") for p in poses),
    skor_f0_lt_f3=sum(fi(p, "f0") < fi(p, "f3") for p in poses),
    seviye_monoton=sum(lv(p, "f0") <= lv(p, "f1") <= lv(p, "f3") for p in poses),
    seviye_f0_lt_f3=sum(lv(p, "f0") < lv(p, "f3") for p in poses),
    f0_clear=sum(lv(p, "f0") == 0 for p in poses),
    f3_dense=sum(lv(p, "f3") == 2 for p in poses))
tau = m.cfg["tone"]["tau"]
T = lambda p, g: res[p]["grade"][str(g)]["tone"]
step = lambda d: 0 if abs(d) < tau else (1 if d > 0 else -1)
oz["C_ton"] = dict(
    tau=tau,
    sira_soguk_notr_sicak=sum(T(p, -1) < T(p, 0) < T(p, 1) for p in poses),
    oneri_sicak_ref_notr_kare_dogru=sum(step(T(p, 1) - T(p, 0)) == 1 for p in poses),
    oneri_soguk_ref_notr_kare_dogru=sum(step(T(p, -1) - T(p, 0)) == -1 for p in poses),
    oneri_ayni_kare_tut=sum(step(0.0) == 0 for p in poses),
    oneri_sicak_ref_soguk_kare_dogru=sum(step(T(p, 1) - T(p, -1)) == 1 for p in poses),
    stil_ton_dogru={str(g): sum(res[p]["grade"][str(g)]["style"] == SETTINGS["tone"][g + 1] for p in poses) for g in (-1, 0, 1)},
    ham_ton_f1_medyan=round(float(np.median([T(p, 0) for p in poses])), 3),
    adim_farki_medyan=round(float(np.median([T(p, 1) - T(p, 0) for p in poses])), 3))
(root / "ozet.json").write_text(json.dumps(oz, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(oz, indent=1, ensure_ascii=False))
