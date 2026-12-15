# Hibrit12 v6: yuvarlak tasarim kapsul (motor), yalniz tasarim=2 kareleri yeniden cizilir (PLAN Ek 7)
import json, sys, time, random
import numpy as np
from PIL import Image
import h12b, h12c, h12d, h12f
from h12b import *
from h12c import extra, assemble
from h12d import wid
from h12f import chroma, withc, load6

F6 = H12 / 'kareler6'
def sets():
    return {'egitim': h12b.split2('egitim'), 'egitim2': h12d.split4('egitim2'), 'test4': h12d.split4('test4'), 'egitim3': h12f.split5('egitim3')}
def split6():
    r = random.Random(18); js, st = [], {}
    for w in (15, 16):
        for p in range(1800, 1880):
            s = rand_style(r); n = f'w{w}_p{p}'; st[n] = s; js.append(job(n, w, p, s, 50000 + w * 1000 + p))
    return js, st
def feats(F, js, f):
    K = {k: [] for k in ('X', 'Xf', 'D', 'Df', 'E', 'Ef', 'C')}; t = time.perf_counter()
    for j in js:
        im = load_frame(F / (j['name'] + '_img.png')); fl = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        K['X'].append(h12b.f3(im)); K['Xf'].append(h12b.f3(fl))
        d, e = extra(im); K['D'].append(d); K['E'].append(e); d, e = extra(fl); K['Df'].append(d); K['Ef'].append(e)
        K['C'].append(chroma(im))
    np.savez(f, **{k: np.stack(v) for k, v in K.items()}, names=np.array([j['name'] for j in js]))
    print(f.name, len(js), 'kare', round(time.perf_counter() - t, 1), 's', flush=True)
def veri():
    for nm, (js, st) in sets().items():
        d2 = [j for j in js if j['design'] == 2]; f = OUT / f'oz7_{nm}.npz'
        if f.exists(): continue
        godot(F6 / nm, d2); feats(F6 / nm, d2, f)
    js, st = split6(); f = OUT / 'oz7_test6.npz'
    if not f.exists():
        godot(F6 / 'test6', js); feats(F6 / 'test6', js, f)
        json.dump({n: [s[k] for k in KN] for n, s in st.items()}, open(OUT / 'test6_etiket.json', 'w'))
def asm(z): return assemble(z['X'], z['D'], z['E']), assemble(z['Xf'], z['Df'], z['Ef']), z['C']
def all_train6():
    X, Xf, C, Y, names = h12f.all_train5(); idx = {str(n): i for i, n in enumerate(names)}; k = 0
    for nm in ('egitim', 'egitim2', 'test4', 'egitim3'):
        z = np.load(OUT / f'oz7_{nm}.npz'); a, af, c = asm(z)
        for r, n in enumerate(z['names']):
            i = idx[str(n)]; assert Y[i, 2] == 2; X[i], Xf[i], C[i] = a[r], af[r], c[r]; k += 1
    assert k == int((Y[:, 2] == 2).sum()), (k, int((Y[:, 2] == 2).sum()))
    return X, Xf, C, Y, names
CANDS6 = {'renk_l3000_w3': (True, 3000), 'v4oz_l3000_w3': (False, 3000)}
def cv6():
    X, Xf, C, Y, names = all_train6(); W = wid(names); h12b.ND = 4608 + 2304; res = []
    for name, (use, lam) in CANDS6.items():
        A, Af = withc(X, C, use), withc(Xf, C, use); P = np.zeros_like(Y)
        for w in range(15):
            tr = W != w; md = Ridge(lam, 3., True).fit(np.r_[A[tr], Af[tr]], np.r_[Y[tr], Y[tr]]); P[W == w] = decide(md, A[W == w], Af[W == w])
        acc = (P == Y).mean(0); pw = {NAMES[w]: round(float((P[W == w] == Y[W == w]).all(1).mean()), 3) for w in range(15)}
        res.append(dict(aday=name, ort=round(float(acc.mean()), 4), tam=round(float((P == Y).all(1).mean()), 4), ayar={k: round(float(a), 3) for k, a in zip(KN, acc)}, dunya_tam=pw))
        print(res[-1], flush=True)
    best = max(res, key=lambda r: (r['tam'], r['ort'])); json.dump(dict(secilen=best, hepsi=res), open(OUT / 'cv7.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('SECILEN', best['aday'])
def test6():
    assert not (OUT / 'test6_sonuc.json').exists()
    z = np.load(OUT / 'oz7_test6.npz'); X, Xf, C = asm(z); names = z['names']; lab = json.load(open(OUT / 'test6_etiket.json'))
    Y = np.array([lab[str(n)] for n in names]); W = wid(names); h12b.ND = 4608 + 2304
    a, b, Ya, _ = h12d.all_train(); v4n = json.load(open(OUT / 'cv5.json', encoding='utf-8'))['secilen']['aday']
    P4 = decide(h12c.CANDS3[v4n]().fit(np.r_[a, b], np.r_[Ya, Ya]), X, Xf)
    sel = json.load(open(OUT / 'cv7.json', encoding='utf-8'))['secilen']['aday']; use, lam = CANDS6[sel]
    A, Af, CC, Yb, _ = all_train6(); md = Ridge(lam, 3., True).fit(np.r_[withc(A, CC, use), withc(Af, CC, use)], np.r_[Yb, Yb])
    P6 = decide(md, withc(X, C, use), withc(Xf, C, use))
    def sc(P):
        out = {}
        for nm, k in [('hepsi', np.ones(len(Y), bool))] + [(NAMES[w], W == w) for w in (15, 16)]:
            acc = (P[k] == Y[k]).mean(0); out[nm] = dict(ort=round(float(acc.mean()), 4), tam=round(float((P[k] == Y[k]).all(1).mean()), 4), ayar={kk: round(float(x), 3) for kk, x in zip(KN, acc)})
        return out
    res = dict(v4_paket=dict(model=v4n, **sc(P4)), v6=dict(model=sel, **sc(P6)))
    h = res['v6']['hepsi']; res['kabul'] = bool(h['ort'] >= .90 and h['tam'] >= .70 and res['v6']['Fabrika']['ayar']['design'] >= .90)
    np.savez(OUT / 'test6_tahmin.npz', P4=P4, P6=P6, Y=Y, names=names)
    json.dump(res, open(OUT / 'test6_sonuc.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))
if __name__ == '__main__':
    for c in sys.argv[1:]: globals()[c]()
