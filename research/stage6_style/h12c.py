import json, sys, time, random
import numpy as np
from PIL import Image
import h12b
from h12b import *
def split3():
    r = random.Random(15); js, st = [], {}
    for w, poses in [(11, range(1100, 1160)), (12, range(1100, 1160)), (8, range(1000, 1040)), (9, range(1000, 1040)), (10, range(1000, 1040))]:
        for p in poses:
            s = rand_style(r); n = f'w{w}_p{p}'; st[n] = s; js.append(job(n, w, p, s, 50000 + w * 1000 + p))
    return js, st
def boxf(x, r):
    c = np.cumsum(np.cumsum(np.pad(x, ((r + 1, r), (r + 1, r)), mode='edge'), 0), 1); k = 2 * r + 1
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / k ** 2
def dstats(im):
    m = model(); torch = m.torch
    a0 = (np.asarray(im.resize(tuple(m.cfg['dino_input']), Image.Resampling.BICUBIC), 'f4') / 255. - np.array([.485, .456, .406], 'f4')) / np.array([.229, .224, .225], 'f4')
    x = torch.from_numpy(a0[None]).permute(0, 3, 1, 2).contiguous().to(m.device)
    with torch.inference_mode(): hs = m.dino(pixel_values=x, output_hidden_states=True).hidden_states
    out = []
    for i in m.cfg['dino_layers']:
        t = hs[i][0, 1:].float(); out += [t.mean(0).cpu().numpy(), t.std(0).cpu().numpy()]
    return np.concatenate(out)
def extra(im):
    m = model(); cls = m.segment(im)['classes']; prop = np.kron(cls == 2, np.ones((20, 20), bool))
    a = np.asarray(im, 'f4') / 255.; med = float(np.median(a @ LUMA)); g = float(np.clip(np.log(.42) / np.log(max(med, .01)), .35, 1.))
    ae = np.clip(a ** g, 0, 1); ime = Image.fromarray((ae * 255).astype('u1')); L = ae @ LUMA
    gy, gx = np.gradient(L); mag = np.hypot(gx, gy); ang = np.mod(np.arctan2(gy, gx), np.pi)
    J = [gx * gx, gy * gy, gx * gy]
    def coh(r):
        xx, yy, xy = [boxf(j, r) for j in J]; return np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / (xx + yy + 1e-6)
    cs, cl = coh(2), coh(10); edge = mag > .02; f = []
    for reg in (np.ones_like(prop), prop):
        e = edge & reg; n = max(e.sum(), 1)
        f += list(np.histogram(ang[e], 12, (0, np.pi), weights=mag[e])[0] / (mag[e].sum() + 1e-6))
        f += [cs[e].sum() / n, cl[e].sum() / n, (cl[e] / (cs[e] + 1e-3)).sum() / n, e.mean() / max(reg.mean(), 1e-3)]
        rr = reg.astype(bool); mm = mag[rr] if rr.any() else mag.ravel()
        f += list(np.histogram(np.log10(mm + 1e-4), 10, (-4, 0))[0] / mm.size) + [((mm > .002) & (mm < .02)).mean(), (mm <= .002).mean()]
    f += [g, med, prop.mean()]
    return dstats(ime), np.array(f, 'f4')
def extract3(name):
    if name == 'test3':
        js, st = split3(); F = H12 / 'kareler3' / 'test3'; godot(F, js)
    else:
        js, st = h12b.split2('egitim'); F = h12b.FOLD['egitim']
    f = OUT / f'oz4_{name}.npz'
    if f.exists(): return
    D, E, Df, Ef, B, Bf = [], [], [], [], [], []; t = time.perf_counter()
    for j in js:
        im = load_frame(F / (j['name'] + '_img.png')); fl = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        d, e = extra(im); D.append(d); E.append(e); d, e = extra(fl); Df.append(d); Ef.append(e)
        if name == 'test3': B.append(h12b.f3(im)); Bf.append(h12b.f3(fl))
    kw = dict(D=np.stack(D), E=np.stack(E), Df=np.stack(Df), Ef=np.stack(Ef), names=np.array([j['name'] for j in js]), Y=np.array([[st[j['name']][k] for k in KN] for j in js]))
    if B: kw.update(X=np.stack(B), Xf=np.stack(Bf))
    np.savez(f, **kw); print(name, len(js), 'kare', round(time.perf_counter() - t, 1), 's', flush=True)
def assemble(X3, D, E):   # dino(4608) | pozlama dino(2304) | renk(110) | yeni el yapimi
    return np.c_[X3[:, :4608], D, X3[:, 4608:], E]
def data(name):
    z4 = np.load(OUT / f'oz4_{name}.npz'); z3 = z4 if name == 'test3' else np.load(OUT / f'oz3_{name}.npz')
    return assemble(z3['X'], z4['D'], z4['E']), assemble(z3['Xf'], z4['Df'], z4['Ef']), z4['Y'], z4['names'], z3['X'], z3['Xf']
CANDS3 = {f'v3_l{l}_w{w}': (lambda l=l, w=w: Ridge(l, w, True)) for l in (1000, 3000, 10000) for w in (3., 6.)}
def cv3():
    X, Xf, Y, names, _, _ = data('egitim'); W = np.array([int(n.split('_')[0][1:]) for n in names]); h12b.ND = 4608 + 2304; res = []
    for name, mk in CANDS3.items():
        P = np.zeros_like(Y)
        for w in range(8):
            tr = W != w; md = mk().fit(np.r_[X[tr], Xf[tr]], np.r_[Y[tr], Y[tr]]); P[W == w] = decide(md, X[W == w], Xf[W == w])
        acc = (P == Y).mean(0); res.append(dict(aday=name, ort=round(float(acc.mean()), 4), tam=round(float((P == Y).all(1).mean()), 4), ayar={k: round(float(a), 3) for k, a in zip(KN, acc)}))
        print(res[-1], flush=True)
    best = max(res, key=lambda r: (r['tam'], r['ort'])); json.dump(dict(secilen=best, hepsi=res, v2_cv_tam=.6188), open(OUT / 'cv4.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('SECILEN', best)
def score(P, Y, W):
    res = {}
    groups = [('yeni_dunyalar', np.isin(W, (11, 12))), ('eski_test_dunyalari', np.isin(W, (8, 9, 10))), ('hepsi', np.ones(len(Y), bool))] + [(NAMES[w], W == w) for w in (8, 9, 10, 11, 12)]
    for nm, k in groups:
        acc = (P[k] == Y[k]).mean(0); res[nm] = dict(ort=round(float(acc.mean()), 4), tam=round(float((P[k] == Y[k]).all(1).mean()), 4), ayar={kk: round(float(a), 3) for kk, a in zip(KN, acc)})
    return res
def test3():
    assert not (OUT / 'test3_sonuc.json').exists()
    X, Xf, Y, names, X3, X3f = data('test3'); W = np.array([int(n.split('_')[0][1:]) for n in names])
    md2, _ = h12b.final_model(); P2 = decide(md2, X3, X3f)
    sel = json.load(open(OUT / 'cv4.json', encoding='utf-8'))['secilen']['aday']; a, b, Ya, _, _, _ = data('egitim')
    h12b.ND = 4608 + 2304; md3 = CANDS3[sel]().fit(np.r_[a, b], np.r_[Ya, Ya]); P3 = decide(md3, X, Xf)
    res = dict(model=sel, v2=score(P2, Y, W), v3=score(P3, Y, W))
    n = res['v3']['yeni_dunyalar']; res['kabul'] = bool(n['ort'] >= .85 and n['tam'] >= .5 and res['v3']['hepsi']['tam'] > res['v2']['hepsi']['tam'])
    np.savez(OUT / 'test3_tahmin.npz', P2=P2, P3=P3); json.dump(res, open(OUT / 'test3_sonuc.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    for v in ('v2', 'v3'): print(v, {k: (x['ort'], x['tam']) for k, x in res[v].items()})
    print('ayar v3 yeni:', res['v3']['yeni_dunyalar']['ayar'], 'KABUL', res['kabul'])
if __name__ == '__main__':
    for c in sys.argv[1:]:
        if c == 'veri': extract3('egitim'); extract3('test3')
        else: globals()[c]()
