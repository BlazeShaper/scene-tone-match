"""PLAN.md'deki ön kayıtlı kalibrasyon + test. Bir kez çalışır.
<torch python> -I test.py <deneme_klasoru> <repo> <dino>"""
import json, sys, itertools
from pathlib import Path
import numpy as np
from PIL import Image

root, repo, dino = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sys.path.insert(0, repo)
from scene_tone_match.model import SceneToneMatch, load_frame

m = SceneToneMatch(dino=dino)
TAU0 = m.cfg["tone"]["tau"]


def s2l(c): return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def l2s(c):
    c = np.clip(c, 0, 1); return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)
def grade(im, g):
    a = np.asarray(im.convert("RGB"), "f8") / 255.
    return Image.fromarray((l2s(s2l(a) * np.array([1 + .36 * g, 1 + .018 * g, 1 - .35 * g])) * 255 + .5).astype("u1"))


poses = sorted(json.loads((root / "sonuc.json").read_text(encoding="utf-8")))
cal = [p for i, p in enumerate(poses) if i % 5 == 0]
test = [p for i, p in enumerate(poses) if i % 5]

# ---- kalibrasyon (yalnız kal pozları, kareye çarpan)
d = []
for p in cal:
    b = load_frame(root / f"kareler/f1/{p}.png")
    t0 = m.tone(b)
    d += [abs(m.tone(grade(b, 1)) - t0), abs(t0 - m.tone(grade(b, -1)))]
s = float(np.median(d))
TAUK = round(TAU0 * s, 4)
print(f"KALIBRASYON s={s:.4f} tau_kal={TAUK} (paket tau={TAU0}) n={len(d)}", flush=True)

# ---- test kareleri (oyun içi)
L = {-1: 0, 0: 1, 1: 2}
fr = {p: {L[g]: load_frame(root / f"kalibrasyon/oyun_ici/g{g}/{p}.png") for g in (-1, 0, 1)} for p in test}
tone = {p: {k: m.tone(v) for k, v in fr[p].items()} for p in test}
dis = lambda p: p.startswith("sato_dis") or p in ("gece_bahce_genis", "sato_kule_dis") or any(
    w in p for w in "garden inner_court estate_walk potager pumpkin_field wheat_field stable_yard orchard glass_garden graveyard mill_lane mill_pond west_ride raven_wood hunting_wood east_ridge vineyard sheep_fold".split())
sgn = lambda x: (x > 0) - (x < 0)


def step(dd, tau): return 0 if abs(dd) < tau else sgn(dd)


def T1(tau, ps):
    ok = n = 0
    for p in ps:
        for a, b in itertools.permutations(range(3), 2):
            n += 1; ok += step(tone[p][a] - tone[p][b], tau) == sgn(a - b)
    return ok, n


def T2(tau, ps):
    m.cfg["tone"]["tau"] = tau
    end = wrong = n = nsteps = 0; status = {}
    for p in ps:
        for a, b in itertools.product(range(3), repeat=2):
            r = m.correct(fr[p][a], lambda lv: fr[p][lv], start=b)
            n += 1; end += r["level"] == a
            wrong += sum(1 for st in r["steps"] if st != sgn(a - b)); nsteps += len(r["steps"])
            status[r["status"]] = status.get(r["status"], 0) + 1
    m.cfg["tone"]["tau"] = TAU0
    return dict(ref_seviyesinde=end, n=n, yanlis_adim=wrong, toplam_adim=nsteps, durum=status)


def T3(tau, ps):
    ok = n = keep_ok = keep_n = 0
    for p, q in itertools.permutations(ps, 2):
        if dis(p) != dis(q): continue
        for a, b in itertools.product(range(3), repeat=2):
            st = step(tone[p][a] - tone[q][b], tau)
            if a == b: keep_n += 1; keep_ok += st == 0
            else: n += 1; ok += st == sgn(a - b)
    return dict(dogru=ok, n=n, ayni_seviye_keep=keep_ok, ayni_seviye_n=keep_n)


out = dict(kalibrasyon=dict(pozlar=cal, s=round(s, 4), tau_paket=TAU0, tau_kal=TAUK))
for name, tau in (("paket", TAU0), ("kalibre", TAUK)):
    r = {}
    for grp, ps in (("hepsi", test), ("ic", [p for p in test if not dis(p)]), ("dis", [p for p in test if dis(p)])):
        ok, n = T1(tau, ps)
        r[grp] = dict(T1=f"{ok}/{n}", T1_yuzde=round(100 * ok / n, 1), T2=T2(tau, ps))
    r["T3"] = T3(tau, test)
    out[name] = r
    print(name, json.dumps(r, ensure_ascii=False), flush=True)
st = [tone[p][2] - tone[p][1] for p in test] + [tone[p][1] - tone[p][0] for p in test]
out["oyun_ici_adim_medyan"] = round(float(np.median(st)), 4)
out["oyun_ici_adim_ic_dis"] = {g: round(float(np.median([tone[p][2] - tone[p][1] for p in test if dis(p) == (g == "dis")]
                                                       + [tone[p][1] - tone[p][0] for p in test if dis(p) == (g == "dis")])), 4) for g in ("ic", "dis")}
out["tone"] = {p: {str(k): round(v, 4) for k, v in tone[p].items()} for p in test}
k = out["kalibre"]["hepsi"]
T2k = k["T2"]
out["KARAR"] = dict(
    T2_ref_yuzde=round(100 * T2k["ref_seviyesinde"] / T2k["n"], 1),
    T2_yanlis_adim_yuzde=round(100 * T2k["yanlis_adim"] / max(1, T2k["toplam_adim"]), 2),
    T1_yuzde=k["T1_yuzde"])
out["KARAR"]["KABUL"] = out["KARAR"]["T2_ref_yuzde"] >= 90 and out["KARAR"]["T2_yanlis_adim_yuzde"] <= 1 and out["KARAR"]["T1_yuzde"] >= 90
(root / "kalibrasyon/test_sonuc.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print("KARAR", out["KARAR"], "adim", out["oyun_ici_adim_medyan"], out["oyun_ici_adim_ic_dis"])
