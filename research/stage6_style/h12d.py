import json, sys, time, random
import numpy as np
from PIL import Image
import h12b, h12c
from h12b import *
from h12c import extra, assemble, CANDS3
def split4(name):
    js, st = [], {}
    if name == 'egitim2': r = random.Random(23); plan = [(w, range(1200, 1320)) for w in (8, 9, 10, 11, 12)]
    else: r = random.Random(16); plan = [(w, range(1400, 1480)) for w in (13, 14)]
    for w, poses in plan:
        for p in poses:
            s = rand_style(r); n = f'w{w}_p{p}'; st[n] = s; js.append(job(n, w, p, s, 50000 + w * 1000 + p))
    return js, st
FOLD4 = {'egitim2': H12 / 'kareler4' / 'egitim2', 'test4': H12 / 'kareler4' / 'test4'}
def extract4(name):
    js, st = split4(name); F = FOLD4[name]; godot(F, js); f = OUT / f'oz5_{name}.npz'
    if f.exists(): return
    K = {k: [] for k in ('X', 'Xf', 'D', 'Df', 'E', 'Ef')}; t = time.perf_counter()
    for j in js:
        im = load_frame(F / (j['name'] + '_img.png')); fl = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        K['X'].append(h12b.f3(im)); K['Xf'].append(h12b.f3(fl))
        d, e = extra(im); K['D'].append(d); K['E'].append(e); d, e = extra(fl); K['Df'].append(d); K['Ef'].append(e)
    np.savez(f, **{k: np.stack(v) for k, v in K.items()}, names=np.array([j['name'] for j in js]), Y=np.array([[st[j['name']][k] for k in KN] for j in js]))
    print(name, len(js), 'kare', round(time.perf_counter() - t, 1), 's', flush=True)
def load5(name):
    z = np.load(OUT / f'oz5_{name}.npz'); return assemble(z['X'], z['D'], z['E']), assemble(z['Xf'], z['Df'], z['Ef']), z['Y'], z['names']
def wid(names): return np.array([int(n.split('_')[0][1:]) for n in names])
def all_train():
    X, Xf, Y, n, _, _ = h12c.data('egitim'); X2, Xf2, Y2, n2 = load5('egitim2')
    return np.r_[X, X2], np.r_[Xf, Xf2], np.r_[Y, Y2], np.r_[n, n2]
CANDS4 = {k: v for k, v in CANDS3.items() if 'l10000' not in k}
def cv4():
    X, Xf, Y, names = all_train(); W = wid(names); h12b.ND = 4608 + 2304; res = []
    for name, mk in CANDS4.items():
        P = np.zeros_like(Y)
        for w in range(13):
            tr = W != w; md = mk().fit(np.r_[X[tr], Xf[tr]], np.r_[Y[tr], Y[tr]]); P[W == w] = decide(md, X[W == w], Xf[W == w])
        acc = (P == Y).mean(0); pw = {NAMES[w]: round(float((P[W == w] == Y[W == w]).all(1).mean()), 3) for w in range(13)}
        res.append(dict(aday=name, ort=round(float(acc.mean()), 4), tam=round(float((P == Y).all(1).mean()), 4), ayar={k: round(float(a), 3) for k, a in zip(KN, acc)}, dunya_tam=pw))
        print(res[-1], flush=True)
    best = max(res, key=lambda r: (r['tam'], r['ort'])); json.dump(dict(secilen=best, hepsi=res), open(OUT / 'cv5.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('SECILEN', best['aday'])
def test4():
    assert not (OUT / 'test4_sonuc.json').exists()
    X, Xf, Y, names = load5('test4'); W = wid(names); h12b.ND = 4608 + 2304
    v3n = json.load(open(OUT / 'cv4.json', encoding='utf-8'))['secilen']['aday']; a, b, Ya, _, _, _ = h12c.data('egitim')
    P3 = decide(CANDS3[v3n]().fit(np.r_[a, b], np.r_[Ya, Ya]), X, Xf)
    v4n = json.load(open(OUT / 'cv5.json', encoding='utf-8'))['secilen']['aday']; a, b, Ya, _ = all_train()
    P4 = decide(CANDS4[v4n]().fit(np.r_[a, b], np.r_[Ya, Ya]), X, Xf)
    def sc(P):
        out = {}
        for nm, k in [('hepsi', np.ones(len(Y), bool))] + [(NAMES[w], W == w) for w in (13, 14)]:
            acc = (P[k] == Y[k]).mean(0); out[nm] = dict(ort=round(float(acc.mean()), 4), tam=round(float((P[k] == Y[k]).all(1).mean()), 4), ayar={kk: round(float(x), 3) for kk, x in zip(KN, acc)})
        return out
    res = dict(v3=dict(model=v3n, **sc(P3)), v4=dict(model=v4n, **sc(P4)))
    res['kabul'] = bool(res['v4']['hepsi']['tam'] > res['v3']['hepsi']['tam'] and res['v4']['hepsi']['ort'] >= .88)
    np.savez(OUT / 'test4_tahmin.npz', P3=P3, P4=P4, Y=Y, names=names)
    json.dump(res, open(OUT / 'test4_sonuc.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))
if __name__ == '__main__':
    for c in sys.argv[1:]:
        if c == 'veri': extract4('egitim2'); extract4('test4')
        else: globals()[c]()
