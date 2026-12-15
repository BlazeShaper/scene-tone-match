# Hibrit12 v9: cel/murekkep golgede klasik tasarimin kose tonu korunur (facet .3); yalniz tasarim=0 ve golge!=0 kareleri
# yeniden cizilir. Egitim dunya 0-20 (v8 + test8), test9: 21 Buz magarasi, 22 Kayalik sahil (PLAN Ek 12).
import json, sys, random
import numpy as np
import h12b, h12g, h12j, h12k
from h12b import *
from h12d import wid
from h12h import decide_m
F12 = H12 / 'kareler12'
def jobs9():
    s = h12k.jobs8(); s['test8'] = h12k.split8(); return s
def split9():
    r = random.Random(21); js, st = [], {}
    for w in (21, 22):
        for p in range(2100, 2180):
            s = rand_style(r); n = f'w{w}_p{p}'; st[n] = s; js.append(job(n, w, p, s, 50000 + w * 1000 + p))
    return js, st
def veri():
    for ds, (js, st) in jobs9().items():
        f = OUT / f'oz12_{ds}.npz'
        if f.exists(): continue
        d0 = [j for j in js if j['design'] == 0 and j['shade'] != 0]; godot(F12 / ds, d0, timeout=7200)
        h12i_full([F12 / ds / (j['name'] + '_img.png') for j in d0], [j['name'] for j in d0], f)
    js, st = split9(); f = OUT / 'oz12_test9.npz'
    if not f.exists():
        godot(F12 / 'test9', js, timeout=7200); h12i_full([F12 / 'test9' / (j['name'] + '_img.png') for j in js], [j['name'] for j in js], f)
        json.dump({n: [s[k] for k in KN] for n, s in st.items()}, open(OUT / 'test9_etiket.json', 'w'))
def h12i_full(paths, names, f):
    import h12i; h12i.full_feats(paths, names, f)
def test8_data():
    z = np.load(OUT / 'oz11_test8.npz'); X, Xf, C = h12g.asm(z); names = z['names']; lab = json.load(open(OUT / 'test8_etiket.json'))
    return X, Xf, C, np.array([lab[str(n)] for n in names]), names
def train8full():
    X, Xf, C, Y, n = h12k.train8(); X8, Xf8, C8, Y8, n8 = test8_data()
    return np.r_[X, X8], np.r_[Xf, Xf8], np.r_[C, C8], np.r_[Y, Y8], np.r_[n, n8]
def train9():
    X, Xf, C, Y, n = train8full(); idx = {str(s): i for i, s in enumerate(n)}; k = 0
    for ds in jobs9():
        z = np.load(OUT / f'oz12_{ds}.npz'); a, af, c = h12g.asm(z)
        for r, s in enumerate(z['names']):
            i = idx[str(s)]; assert Y[i, 2] == 0 and Y[i, 1] != 0; X[i], Xf[i], C[i] = a[r], af[r], c[r]; k += 1
    assert k == int(((Y[:, 2] == 0) & (Y[:, 1] != 0)).sum())
    return X, Xf, C, Y, n
def cv(which='v9'):
    X, Xf, C, Y, names = (train9 if which == 'v9' else train8full)(); W = wid(names); nw = 21
    P = np.zeros_like(Y); M = np.zeros(Y.shape)
    for w in range(nw):
        tr = W != w; md = h12j.fit(X[tr], Xf[tr], C[tr], Y[tr]); P[W == w], M[W == w] = decide_m(md, np.c_[X[W == w], C[W == w]], np.c_[Xf[W == w], C[W == w]])
        print(which, w, round(float((P[W == w] == Y[W == w]).all(1).mean()), 3), flush=True)
    np.savez(OUT / f'cv12_{which}_tahmin.npz', P=P, M=M, Y=Y, names=names)
    acc = (P == Y).mean(0); cel = (Y[:, 2] == 0) & (Y[:, 1] != 0)
    res = dict(ort=round(float(acc.mean()), 4), tam=round(float((P == Y).all(1).mean()), 4), ayar={k: round(float(a), 3) for k, a in zip(KN, acc)},
               cel_klasik_tasarim=round(float((P[cel, 2] == 0).mean()), 3), cel_klasik_n=int(cel.sum()),
               dunya_tam={NAMES[w]: round(float((P[W == w] == Y[W == w]).all(1).mean()), 3) for w in range(nw)},
               dunya_tasarim={NAMES[w]: round(float((P[W == w, 2] == Y[W == w, 2]).mean()), 3) for w in range(nw)})
    for i, k in enumerate(KN):
        ok = P[:, i] == Y[:, i]; m = M[:, i]; qs = np.quantile(m, [0, .1, .25, .5, 1])
        dil = [dict(aralik=[round(float(qs[j]), 2), round(float(qs[j + 1]), 2)], dogru=round(float(ok[(m >= qs[j]) & (m <= qs[j + 1])].mean()), 3)) for j in range(4)]
        t95 = next((float(t) for t in np.sort(np.unique(np.round(m, 2))) if ok[m >= t].mean() >= .95), None)
        res['guven_' + k] = dict(genel=round(float(ok.mean()), 3), dilimler=dil, esik95=t95, kapsama95=round(float((m >= t95).mean()), 3))
    json.dump(res, open(OUT / f'cv12_{which}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print(json.dumps(res, ensure_ascii=False))
def test9():
    assert not (OUT / 'test9_sonuc.json').exists()
    z = np.load(OUT / 'oz12_test9.npz'); X, Xf, C = h12g.asm(z); names = z['names']
    lab = json.load(open(OUT / 'test9_etiket.json')); Y = np.array([lab[str(n)] for n in names]); W = wid(names)
    A, Af, CC, Ya, _ = h12k.train8(); P8, _ = decide_m(h12j.fit(A, Af, CC, Ya), np.c_[X, C], np.c_[Xf, C])
    A, Af, CC, Ya, _ = train9(); P9, M9 = decide_m(h12j.fit(A, Af, CC, Ya), np.c_[X, C], np.c_[Xf, C])
    cel = (Y[:, 2] == 0) & (Y[:, 1] != 0)
    def sc(P):
        out = {}
        for nm, k in [('hepsi', np.ones(len(Y), bool))] + [(NAMES[w], W == w) for w in (21, 22)]:
            acc = (P[k] == Y[k]).mean(0); out[nm] = dict(ort=round(float(acc.mean()), 4), tam=round(float((P[k] == Y[k]).all(1).mean()), 4), ayar={kk: round(float(x), 3) for kk, x in zip(KN, acc)})
        out['cel_klasik_tasarim'] = round(float((P[cel, 2] == 0).mean()), 3); out['cel_klasik_n'] = int(cel.sum())
        return out
    res = dict(v8_paket=sc(P8), v9=sc(P9)); h = res['v9']['hepsi']
    res['kabul'] = bool(h['ort'] >= .90 and h['tam'] >= .70 and h['ayar']['design'] >= .90)
    np.savez(OUT / 'test9_tahmin.npz', P8=P8, P9=P9, M9=M9, Y=Y, names=names)
    json.dump(res, open(OUT / 'test9_sonuc.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print(json.dumps(res, ensure_ascii=False))
if __name__ == '__main__':
    for c in sys.argv[1:]: globals()[c]()
