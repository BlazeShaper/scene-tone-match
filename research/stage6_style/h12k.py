# Hibrit12 v8: klasik tasarim kosesli (duz yuzlu) golgelendirme; yalniz tasarim=0 kareleri yeniden cizilir.
# Egitim dunya 0-18 (v6b + test7), test8: 19 Mantar ormani, 20 Tapinak avlusu (PLAN Ek 11).
import json, sys, random
import numpy as np
import h12b, h12g, h12i, h12j
from h12b import *
from h12d import wid
from h12h import decide_m
F10 = H12 / 'kareler10'
def jobs8():
    s = h12g.sets(); s['test6'] = h12g.split6(); s['test7'] = h12i.split7(); return s
def split8():
    r = random.Random(20); js, st = [], {}
    for w in (19, 20):
        for p in range(2000, 2080):
            s = rand_style(r); n = f'w{w}_p{p}'; st[n] = s; js.append(job(n, w, p, s, 50000 + w * 1000 + p))
    return js, st
def veri():
    for ds, (js, st) in jobs8().items():
        f = OUT / f'oz11_{ds}.npz'
        if f.exists(): continue
        d0 = [j for j in js if j['design'] == 0]; godot(F10 / ds, d0)
        h12i.full_feats([F10 / ds / (j['name'] + '_img.png') for j in d0], [j['name'] for j in d0], f)
    js, st = split8(); f = OUT / 'oz11_test8.npz'
    if not f.exists():
        godot(F10 / 'test8', js); h12i.full_feats([F10 / 'test8' / (j['name'] + '_img.png') for j in js], [j['name'] for j in js], f)
        json.dump({n: [s[k] for k in KN] for n, s in st.items()}, open(OUT / 'test8_etiket.json', 'w'))
def test7_data():
    z = np.load(OUT / 'oz10_test7.npz'); X, Xf, C = h12g.asm(z); names = z['names']; lab = json.load(open(OUT / 'test7_etiket.json'))
    return X, Xf, C, np.array([lab[str(n)] for n in names]), names
def train8():
    X, Xf, C, Y, n = h12j.train6b(); X7, Xf7, C7, Y7, n7 = test7_data()
    X, Xf, C, Y, n = np.r_[X, X7], np.r_[Xf, Xf7], np.r_[C, C7], np.r_[Y, Y7], np.r_[n, n7]
    idx = {str(s): i for i, s in enumerate(n)}; k = 0
    for ds in jobs8():
        z = np.load(OUT / f'oz11_{ds}.npz'); a, af, c = h12g.asm(z)
        for r, s in enumerate(z['names']):
            i = idx[str(s)]; assert Y[i, 2] == 0; X[i], Xf[i], C[i] = a[r], af[r], c[r]; k += 1
    assert k == int((Y[:, 2] == 0).sum())
    return X, Xf, C, Y, n
def cv():
    X, Xf, C, Y, names = train8(); W = wid(names); P = np.zeros_like(Y); M = np.zeros(Y.shape)
    for w in range(19):
        tr = W != w; md = h12j.fit(X[tr], Xf[tr], C[tr], Y[tr]); P[W == w], M[W == w] = decide_m(md, np.c_[X[W == w], C[W == w]], np.c_[Xf[W == w], C[W == w]])
    np.savez(OUT / 'cv11_tahmin.npz', P=P, M=M, Y=Y, names=names)
    acc = (P == Y).mean(0); res = dict(ort=round(float(acc.mean()), 4), tam=round(float((P == Y).all(1).mean()), 4), ayar={k: round(float(a), 3) for k, a in zip(KN, acc)},
                                    dunya_tam={NAMES[w]: round(float((P[W == w] == Y[W == w]).all(1).mean()), 3) for w in range(19)},
                                    dunya_tasarim={NAMES[w]: round(float((P[W == w, 2] == Y[W == w, 2]).mean()), 3) for w in range(19)})
    for i, k in enumerate(KN):
        ok = P[:, i] == Y[:, i]; m = M[:, i]; qs = np.quantile(m, [0, .1, .25, .5, 1])
        dil = [dict(aralik=[round(float(qs[j]), 2), round(float(qs[j + 1]), 2)], dogru=round(float(ok[(m >= qs[j]) & (m <= qs[j + 1])].mean()), 3)) for j in range(4)]
        t95 = next((float(t) for t in np.sort(np.unique(np.round(m, 2))) if ok[m >= t].mean() >= .95), None)
        res['guven_' + k] = dict(genel=round(float(ok.mean()), 3), dilimler=dil, esik95=t95, kapsama95=round(float((m >= t95).mean()), 3))
    json.dump(res, open(OUT / 'cv11.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print(json.dumps(res, ensure_ascii=False))
def test8():
    assert not (OUT / 'test8_sonuc.json').exists()
    z = np.load(OUT / 'oz11_test8.npz'); X, Xf, C = h12g.asm(z); names = z['names']
    lab = json.load(open(OUT / 'test8_etiket.json')); Y = np.array([lab[str(n)] for n in names]); W = wid(names)
    A, Af, CC, Ya, _ = h12j.train6b(); P6b, _ = decide_m(h12j.fit(A, Af, CC, Ya), np.c_[X, C], np.c_[Xf, C])
    A, Af, CC, Ya, _ = train8(); P8, M8 = decide_m(h12j.fit(A, Af, CC, Ya), np.c_[X, C], np.c_[Xf, C])
    def sc(P):
        out = {}
        for nm, k in [('hepsi', np.ones(len(Y), bool))] + [(NAMES[w], W == w) for w in (19, 20)]:
            acc = (P[k] == Y[k]).mean(0); out[nm] = dict(ort=round(float(acc.mean()), 4), tam=round(float((P[k] == Y[k]).all(1).mean()), 4), ayar={kk: round(float(x), 3) for kk, x in zip(KN, acc)})
        return out
    res = dict(v6b_paket=sc(P6b), v8=sc(P8)); h = res['v8']['hepsi']
    res['kabul'] = bool(h['ort'] >= .90 and h['tam'] >= .70 and h['ayar']['design'] >= .90)
    np.savez(OUT / 'test8_tahmin.npz', P6b=P6b, P8=P8, M8=M8, Y=Y, names=names)
    json.dump(res, open(OUT / 'test8_sonuc.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print(json.dumps(res, ensure_ascii=False))
if __name__ == '__main__':
    for c in sys.argv[1:]: globals()[c]()
