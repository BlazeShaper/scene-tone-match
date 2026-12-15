# Hibrit12 v7: normal sis fog_k .022 -> .045 (motor), normal sisli kareler yeniden çizilir; isteğe bağlı sis bloğu.
# Eğitim: dünya 0-16 (v6 eğitimi + test6). Test7: 17 Arşiv deposu, 18 Kanyon (PLAN Ek 9 ve düzeltmesi).
import json, sys, time, random
import numpy as np
from PIL import Image
import h12b, h12g, h12h
from h12b import *
from h12c import extra
from h12d import wid
from h12f import chroma
from h12h import fogf, decide_m

F7 = H12 / 'kareler7'
DS = ('egitim', 'egitim2', 'test4', 'egitim3', 'test6')
def jobs7():
    s = h12g.sets(); s['test6'] = h12g.split6(); return s
def split7():
    r = random.Random(19); js, st = [], {}
    for w in (17, 18):
        for p in range(1900, 1980):
            s = rand_style(r); n = f'w{w}_p{p}'; st[n] = s; js.append(job(n, w, p, s, 50000 + w * 1000 + p))
    return js, st
def path7(ds, j):
    if j['fog'] == 1: return F7 / ds / (j['name'] + '_img.png')
    return h12h.frame_path(ds, j['name'], j['design'])
def full_feats(paths, names, f):
    m = model(); K = {k: [] for k in ('X', 'Xf', 'D', 'Df', 'E', 'Ef', 'C', 'G')}; t = time.perf_counter()
    for p in paths:
        im = load_frame(p); fl = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        K['X'].append(h12b.f3(im)); K['Xf'].append(h12b.f3(fl))
        d, e = extra(im); K['D'].append(d); K['E'].append(e); d, e = extra(fl); K['Df'].append(d); K['Ef'].append(e)
        K['C'].append(chroma(im)); K['G'].append(fogf(im, m.segment(im)['depth']))
    np.savez(f, **{k: np.stack(v) for k, v in K.items()}, names=np.array(names)); print(f.name, len(names), round(time.perf_counter() - t, 1), 's', flush=True)
def veri():
    for ds, (js, st) in jobs7().items():
        f = OUT / f'oz9_{ds}.npz'
        if f.exists(): continue
        f1 = [j for j in js if j['fog'] == 1]; godot(F7 / ds, f1)
        full_feats([path7(ds, j) for j in f1], [j['name'] for j in f1], f)
    for ds, (js, st) in jobs7().items():   # sis bloğu: tüm kareler, son yollarla
        f = OUT / f'oz9g_{ds}.npz'
        if f.exists(): continue
        m = model(); G = [fogf(im, m.segment(im)['depth']) for im in (load_frame(path7(ds, j)) for j in js)]
        np.savez(f, G=np.stack(G), names=np.array([j['name'] for j in js])); print(f.name, len(js), flush=True)
    js, st = split7(); f = OUT / 'oz9_test7.npz'
    if not f.exists():
        godot(F7 / 'test7', js); full_feats([F7 / 'test7' / (j['name'] + '_img.png') for j in js], [j['name'] for j in js], f)
        json.dump({n: [s[k] for k in KN] for n, s in st.items()}, open(OUT / 'test7_etiket.json', 'w'))
def asm9(z): return h12g.asm(z)
def all_train7():
    X, Xf, C, Y, names = h12g.all_train6(); X6, Xf6, C6, Y6, n6 = h12h.test6_data()
    X, Xf, C, Y, names = np.r_[X, X6], np.r_[Xf, Xf6], np.r_[C, C6], np.r_[Y, Y6], np.r_[names, n6]
    idx = {str(n): i for i, n in enumerate(names)}; G = np.zeros((len(names), 56), 'f4'); k = 0
    for ds in DS:
        z = np.load(OUT / f'oz9_{ds}.npz'); a, af, c = asm9(z)
        for r, n in enumerate(z['names']):
            i = idx[str(n)]; assert Y[i, 3] == 1; X[i], Xf[i], C[i] = a[r], af[r], c[r]; k += 1
        zg = np.load(OUT / f'oz9g_{ds}.npz')
        for r, n in enumerate(zg['names']): G[idx[str(n)]] = zg['G'][r]
    assert k == int((Y[:, 3] == 1).sum())
    return X, Xf, C, G, Y, names
def feat(X, C, G, ug): return np.c_[X, C, G] if ug else np.c_[X, C]
CANDS7 = {'v7': False, 'v7_sis': True}
def cv8():
    X, Xf, C, G, Y, names = all_train7(); W = wid(names); h12b.ND = 4608 + 2304; res = []; PP = {}
    for name, ug in CANDS7.items():
        A, Af = feat(X, C, G, ug), feat(Xf, C, G, ug); P = np.zeros_like(Y); M = np.zeros(Y.shape)
        for w in range(17):
            tr = W != w; md = Ridge(3000, 3., True).fit(np.r_[A[tr], Af[tr]], np.r_[Y[tr], Y[tr]]); P[W == w], M[W == w] = decide_m(md, A[W == w], Af[W == w])
        acc = (P == Y).mean(0); pw = {NAMES[w]: round(float((P[W == w] == Y[W == w]).all(1).mean()), 3) for w in range(17)}
        fw = {NAMES[w]: round(float((P[W == w, 3] == Y[W == w, 3]).mean()), 3) for w in range(17)}
        res.append(dict(aday=name, ort=round(float(acc.mean()), 4), tam=round(float((P == Y).all(1).mean()), 4), ayar={k: round(float(a), 3) for k, a in zip(KN, acc)}, dunya_tam=pw, dunya_sis=fw))
        PP[name] = P; PP[name + '_m'] = M; print(res[-1], flush=True)
    best = max(res, key=lambda r: (r['tam'], r['ort'])); json.dump(dict(secilen=best, hepsi=res), open(OUT / 'cv9.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    np.savez(OUT / 'cv9_tahmin.npz', Y=Y, names=names, **PP); print('SECILEN', best['aday'])
def guven():
    z = np.load(OUT / 'cv9_tahmin.npz'); sel = json.load(open(OUT / 'cv9.json', encoding='utf-8'))['secilen']['aday']
    P, M, Y = z[sel], z[sel + '_m'], z['Y']; res = {}
    for i, k in enumerate(KN):
        ok = P[:, i] == Y[:, i]; m = M[:, i]; qs = np.quantile(m, [0, .1, .25, .5, 1])
        dil = [dict(aralik=[round(float(qs[j]), 2), round(float(qs[j + 1]), 2)], dogru=round(float(ok[(m >= qs[j]) & (m <= qs[j + 1])].mean()), 3)) for j in range(4)]
        thr = next((float(t) for t in np.sort(np.unique(np.round(m, 2))) if ok[m >= t].mean() >= .95), None)
        res[k] = dict(genel=round(float(ok.mean()), 3), dilimler=dil, esik95=thr, kapsama95=round(float((m >= thr).mean()), 3) if thr is not None else None)
        print(k, res[k], flush=True)
    json.dump(res, open(OUT / 'guven.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
def test7():
    assert not (OUT / 'test7_sonuc.json').exists()
    z = np.load(OUT / 'oz9_test7.npz'); X, Xf, C = asm9(z); G = z['G']; names = z['names']
    lab = json.load(open(OUT / 'test7_etiket.json')); Y = np.array([lab[str(n)] for n in names]); W = wid(names); h12b.ND = 4608 + 2304
    A6, Af6, C6, Y6, _ = h12g.all_train6(); use6 = h12g.CANDS6[json.load(open(OUT / 'cv7.json', encoding='utf-8'))['secilen']['aday']][0]
    f6 = (lambda a, c: np.c_[a, c]) if use6 else (lambda a, c: a)
    P6 = decide(Ridge(3000, 3., True).fit(np.r_[f6(A6, C6), f6(Af6, C6)], np.r_[Y6, Y6]), f6(X, C), f6(Xf, C))
    sel = json.load(open(OUT / 'cv9.json', encoding='utf-8'))['secilen']['aday']; ug = CANDS7[sel]
    A, Af, CC, GG, Yb, _ = all_train7(); md = Ridge(3000, 3., True).fit(np.r_[feat(A, CC, GG, ug), feat(Af, CC, GG, ug)], np.r_[Yb, Yb])
    P7, M7 = decide_m(md, feat(X, C, G, ug), feat(Xf, C, G, ug))
    def sc(P):
        out = {}
        for nm, k in [('hepsi', np.ones(len(Y), bool))] + [(NAMES[w], W == w) for w in (17, 18)]:
            acc = (P[k] == Y[k]).mean(0); out[nm] = dict(ort=round(float(acc.mean()), 4), tam=round(float((P[k] == Y[k]).all(1).mean()), 4), ayar={kk: round(float(x), 3) for kk, x in zip(KN, acc)})
        return out
    res = dict(v6=dict(model='v6', **sc(P6)), v7=dict(model=sel, **sc(P7)))
    h, h6 = res['v7']['hepsi'], res['v6']['hepsi']
    res['kabul'] = bool(h['tam'] > h6['tam'] and h['ayar']['fog'] > h6['ayar']['fog'] and h['ort'] >= .90)
    np.savez(OUT / 'test7_tahmin.npz', P6=P6, P7=P7, M7=M7, Y=Y, names=names)
    json.dump(res, open(OUT / 'test7_sonuc.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))
if __name__ == '__main__':
    for c in sys.argv[1:]: globals()[c]()
