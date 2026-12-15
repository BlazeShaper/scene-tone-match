# Hibrit12 v6b: v6 tarifi, dunya 0-16; guven tablosu; test7 (Arsiv deposu, Kanyon) sis 0,022 ile (PLAN Ek 10)
import json, sys
import numpy as np
import h12b, h12g, h12h, h12i
from h12b import *
from h12d import wid
from h12h import decide_m
F8 = H12 / 'kareler8'
def veri():
    js, st = h12i.split7(); f = OUT / 'oz10_test7.npz'
    if f.exists(): return
    f1 = [j for j in js if j['fog'] == 1]; h12b.godot(F8 / 'test7', f1)
    paths = [(F8 / 'test7' if j['fog'] == 1 else h12i.F7 / 'test7') / (j['name'] + '_img.png') for j in js]
    h12i.full_feats(paths, [j['name'] for j in js], f)
def train6b():
    X, Xf, C, Y, n = h12g.all_train6(); X6, Xf6, C6, Y6, n6 = h12h.test6_data()
    return np.r_[X, X6], np.r_[Xf, Xf6], np.r_[C, C6], np.r_[Y, Y6], np.r_[n, n6]
def fit(X, Xf, C, Y): h12b.ND = 4608 + 2304; return Ridge(3000, 3., True).fit(np.r_[np.c_[X, C], np.c_[Xf, C]], np.r_[Y, Y])
def guven():
    X, Xf, C, Y, names = train6b(); W = wid(names); P = np.zeros_like(Y); M = np.zeros(Y.shape)
    for w in range(17):
        tr = W != w; md = fit(X[tr], Xf[tr], C[tr], Y[tr]); P[W == w], M[W == w] = decide_m(md, np.c_[X[W == w], C[W == w]], np.c_[Xf[W == w], C[W == w]])
    np.savez(OUT / 'cv10_tahmin.npz', P=P, M=M, Y=Y, names=names); res = dict(tam=round(float((P == Y).all(1).mean()), 4), ort=round(float((P == Y).mean()), 4))
    for i, k in enumerate(KN):
        ok = P[:, i] == Y[:, i]; m = M[:, i]; qs = np.quantile(m, [0, .1, .25, .5, 1])
        dil = [dict(aralik=[round(float(qs[j]), 2), round(float(qs[j + 1]), 2)], dogru=round(float(ok[(m >= qs[j]) & (m <= qs[j + 1])].mean()), 3)) for j in range(4)]
        t95 = next((float(t) for t in np.sort(np.unique(np.round(m, 2))) if ok[m >= t].mean() >= .95), None)
        res[k] = dict(genel=round(float(ok.mean()), 3), dilimler=dil, esik95=t95, kapsama95=round(float((m >= t95).mean()), 3))
    res['dunya_tam'] = {NAMES[w]: round(float((P[W == w] == Y[W == w]).all(1).mean()), 3) for w in range(17)}
    json.dump(res, open(OUT / 'guven.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print(json.dumps(res, ensure_ascii=False))
def test7():
    assert not (OUT / 'test7_sonuc.json').exists()
    z = np.load(OUT / 'oz10_test7.npz'); X, Xf, C = h12g.asm(z); names = z['names']
    lab = json.load(open(OUT / 'test7_etiket.json')); Y = np.array([lab[str(n)] for n in names]); W = wid(names)
    A, Af, CC, Ya, _ = h12g.all_train6(); P6, M6 = decide_m(fit(A, Af, CC, Ya), np.c_[X, C], np.c_[Xf, C])
    A, Af, CC, Ya, _ = train6b(); P6b, M6b = decide_m(fit(A, Af, CC, Ya), np.c_[X, C], np.c_[Xf, C])
    def sc(P):
        out = {}
        for nm, k in [('hepsi', np.ones(len(Y), bool))] + [(NAMES[w], W == w) for w in (17, 18)]:
            acc = (P[k] == Y[k]).mean(0); out[nm] = dict(ort=round(float(acc.mean()), 4), tam=round(float((P[k] == Y[k]).all(1).mean()), 4), ayar={kk: round(float(x), 3) for kk, x in zip(KN, acc)})
        return out
    res = dict(v6=sc(P6), v6b=sc(P6b)); h = res['v6b']['hepsi']; res['kabul'] = bool(h['ort'] >= .90 and h['tam'] >= .70)
    np.savez(OUT / 'test7_tahmin.npz', P6=P6, P6b=P6b, M6b=M6b, Y=Y, names=names)
    json.dump(res, open(OUT / 'test7_sonuc.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print(json.dumps(res, ensure_ascii=False))
if __name__ == '__main__':
    for c in sys.argv[1:]: globals()[c]()
