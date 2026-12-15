# Hibrit12 v5: renk oranı özellikleri + 15 dünya eğitim; test5 = dünya 15 Fabrika, 16 Bataklık (PLAN Ek 6)
import json, sys, time, random
import numpy as np
from PIL import Image
import h12b, h12c, h12d
from h12b import *
from h12c import extra, assemble, CANDS3
from h12d import wid, load5

def split5(name):
    js, st = [], {}
    if name == 'egitim3': r = random.Random(24); plan = [(w, range(1600, 1640)) for w in range(15)]
    else: r = random.Random(17); plan = [(w, range(1700, 1780)) for w in (15, 16)]
    for w, poses in plan:
        for p in poses:
            s = rand_style(r); n = f'w{w}_p{p}'; st[n] = s; js.append(job(n, w, p, s, 50000 + w * 1000 + p))
    return js, st
FOLD5 = {'egitim3': H12 / 'kareler5' / 'egitim3', 'test5': H12 / 'kareler5' / 'test5'}

def chroma(im):
    """Ton için renk oranı: kırpılmamış piksellerde log(R/G), log(B/G) 8x8 histogramı (tüm kare + uzak bant) ve kırpılma oranları."""
    m = model(); dep = m.segment(im)['depth']
    a = np.asarray(im, 'f4') / 255.; H, W = a.shape[:2]
    gh, gw = dep.shape; D = np.kron(dep, np.ones((H // gh, W // gw)))[:H, :W]
    far = D >= np.quantile(D, .6)
    ok = (a > .03).all(2) & (a < .97).all(2)
    lr = np.log(a[..., 0] + 1e-3) - np.log(a[..., 1] + 1e-3); lb = np.log(a[..., 2] + 1e-3) - np.log(a[..., 1] + 1e-3)
    f = []
    for reg in (ok, ok & far):
        n = max(reg.sum(), 1)
        h = np.histogram2d(np.clip(lr[reg], -2, 2), np.clip(lb[reg], -2, 2), 8, [[-2, 2], [-2, 2]])[0] / n
        f += list(h.ravel()) + [lr[reg].mean() if reg.any() else 0., lb[reg].mean() if reg.any() else 0.,
                                np.median(lr[reg]) if reg.any() else 0., np.median(lb[reg]) if reg.any() else 0., reg.mean()]
    f += list((a > .97).mean((0, 1))) + list((a < .03).mean((0, 1)))
    return np.array(f, 'f4')

def extract5(name):
    js, st = split5(name); F = FOLD5[name]; godot(F, js); f = OUT / f'oz6_{name}.npz'
    if f.exists(): return
    K = {k: [] for k in ('X', 'Xf', 'D', 'Df', 'E', 'Ef', 'C')}; t = time.perf_counter()
    for j in js:
        im = load_frame(F / (j['name'] + '_img.png')); fl = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        K['X'].append(h12b.f3(im)); K['Xf'].append(h12b.f3(fl))
        d, e = extra(im); K['D'].append(d); K['E'].append(e); d, e = extra(fl); K['Df'].append(d); K['Ef'].append(e)
        K['C'].append(chroma(im))
    np.savez(f, **{k: np.stack(v) for k, v in K.items()}, names=np.array([j['name'] for j in js]), Y=np.array([[st[j['name']][k] for k in KN] for j in js]))
    print(name, len(js), 'kare', round(time.perf_counter() - t, 1), 's', flush=True)

def chroma_old():
    """Eski karelerin (egitim, egitim2, test4) renk oranı özellikleri; ayna renk histogramını değiştirmez."""
    srcs = [('egitim', h12b.FOLD['egitim'], np.load(OUT / 'oz4_egitim.npz')['names']),
            ('egitim2', h12d.FOLD4['egitim2'], np.load(OUT / 'oz5_egitim2.npz')['names']),
            ('test4', h12d.FOLD4['test4'], np.load(OUT / 'oz5_test4.npz')['names'])]
    for nm, F, names in srcs:
        f = OUT / f'oz6c_{nm}.npz'
        if f.exists(): continue
        t = time.perf_counter(); C = np.stack([chroma(load_frame(F / (str(n) + '_img.png'))) for n in names])
        np.savez(f, C=C, names=names); print(nm, len(names), round(time.perf_counter() - t, 1), 's', flush=True)

def load6(name):
    z = np.load(OUT / f'oz6_{name}.npz'); return assemble(z['X'], z['D'], z['E']), assemble(z['Xf'], z['Df'], z['Ef']), z['C'], z['Y'], z['names']
def all_train5():
    X, Xf, Y, n, _, _ = h12c.data('egitim'); C = np.load(OUT / 'oz6c_egitim.npz')['C']
    X2, Xf2, Y2, n2 = load5('egitim2'); C2 = np.load(OUT / 'oz6c_egitim2.npz')['C']
    X3, Xf3, Y3, n3 = load5('test4'); C3 = np.load(OUT / 'oz6c_test4.npz')['C']
    X4, Xf4, C4, Y4, n4 = load6('egitim3')
    return np.r_[X, X2, X3, X4], np.r_[Xf, Xf2, Xf3, Xf4], np.r_[C, C2, C3, C4], np.r_[Y, Y2, Y3, Y4], np.r_[n, n2, n3, n4]
def withc(X, C, use): return np.c_[X, C] if use else X
CANDS5 = {'v4oz_l3000_w3': (False, 3000), 'renk_l3000_w3': (True, 3000), 'renk_l1000_w3': (True, 1000)}

def cv5():
    X, Xf, C, Y, names = all_train5(); W = wid(names); h12b.ND = 4608 + 2304; res = []; PP = {}
    for name, (use, lam) in CANDS5.items():
        A, Af = withc(X, C, use), withc(Xf, C, use); P = np.zeros_like(Y)
        for w in range(15):
            tr = W != w; md = Ridge(lam, 3., True).fit(np.r_[A[tr], Af[tr]], np.r_[Y[tr], Y[tr]]); P[W == w] = decide(md, A[W == w], Af[W == w])
        acc = (P == Y).mean(0); pw = {NAMES[w]: round(float((P[W == w] == Y[W == w]).all(1).mean()), 3) for w in range(15)}
        gt = {KNOBS['theme'][t]: round(float((P[Y[:, 0] == t, 4] == Y[Y[:, 0] == t, 4]).mean()), 3) for t in range(5)}
        res.append(dict(aday=name, ort=round(float(acc.mean()), 4), tam=round(float((P == Y).all(1).mean()), 4), ayar={k: round(float(a), 3) for k, a in zip(KN, acc)}, ton_tema=gt, dunya_tam=pw))
        PP[name] = P; print(res[-1], flush=True)
    best = max(res, key=lambda r: (r['tam'], r['ort'])); json.dump(dict(secilen=best, hepsi=res), open(OUT / 'cv6.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    np.savez(OUT / 'cv6_tahmin.npz', Y=Y, names=names, **PP); print('SECILEN', best['aday'])

def test5():
    assert not (OUT / 'test5_sonuc.json').exists()
    X, Xf, C, Y, names = load6('test5'); W = wid(names); h12b.ND = 4608 + 2304
    a, b, Ya, _ = h12d.all_train(); v4n = json.load(open(OUT / 'cv5.json', encoding='utf-8'))['secilen']['aday']
    P4 = decide(CANDS3[v4n]().fit(np.r_[a, b], np.r_[Ya, Ya]), X, Xf)
    sel = json.load(open(OUT / 'cv6.json', encoding='utf-8'))['secilen']['aday']; use, lam = CANDS5[sel]
    A, Af, CC, Yb, _ = all_train5(); md = Ridge(lam, 3., True).fit(np.r_[withc(A, CC, use), withc(Af, CC, use)], np.r_[Yb, Yb])
    P5 = decide(md, withc(X, C, use), withc(Xf, C, use))
    def sc(P):
        out = {}
        for nm, k in [('hepsi', np.ones(len(Y), bool))] + [(NAMES[w], W == w) for w in (15, 16)]:
            acc = (P[k] == Y[k]).mean(0); out[nm] = dict(ort=round(float(acc.mean()), 4), tam=round(float((P[k] == Y[k]).all(1).mean()), 4), ayar={kk: round(float(x), 3) for kk, x in zip(KN, acc)})
        out['ton_gun_batimi'] = round(float((P[Y[:, 0] == 4, 4] == Y[Y[:, 0] == 4, 4]).mean()), 3)
        return out
    res = dict(v4=dict(model=v4n, **sc(P4)), v5=dict(model=sel, **sc(P5)))
    res['kabul'] = bool(res['v5']['hepsi']['tam'] > res['v4']['hepsi']['tam'] and res['v5']['hepsi']['ort'] >= .90)
    np.savez(OUT / 'test5_tahmin.npz', P4=P4, P5=P5, Y=Y, names=names)
    json.dump(res, open(OUT / 'test5_sonuc.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))

if __name__ == '__main__':
    for c in sys.argv[1:]:
        if c == 'veri': chroma_old(); extract5('egitim3'); extract5('test5')
        else: globals()[c]()
