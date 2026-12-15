# Hibrit12 v7: sis bloğu (derinlik bandına göre kontrast/renk dağılımı) + güven kalibrasyonu (PLAN Ek 8-9)
import json, sys, time, random
import numpy as np
from PIL import Image
import h12b, h12c, h12d, h12f, h12g
from h12b import *
from h12d import wid
from h12f import withc

def fogf(im, depth):
    """Sisin izi: uzaklıkla kontrast, renk çeşitliliği, doygunluk ve kenar gücünün azalması. Ham ve pozlama dengelenmiş."""
    a0 = np.asarray(im, 'f4') / 255.; med = float(np.median(a0 @ LUMA)); g = float(np.clip(np.log(.42) / np.log(max(med, .01)), .35, 1.))
    out = []
    for a in (a0, np.clip(a0 ** g, 0, 1)):
        L = a @ LUMA; gy, gx = np.gradient(L); G = np.hypot(gx, gy)
        mx, mn = a.max(2), a.min(2); S = (mx - mn) / (mx + 1e-4)
        T = lambda x: x.reshape(30, 20, 48, 20, *x.shape[2:]).swapaxes(1, 2).reshape(30, 48, 400, *x.shape[2:])
        tl, tg, ts, tc = T(L), T(G), T(S), T(a)
        st = dict(kstd=tl.std(2), kmean=tl.mean(2), sat=ts.mean(2), grad=tg.mean(2), col=tc.mean(2))
        glob = None; band = []
        for b in range(3):
            k = depth == b
            if k.sum() < 4: k = np.ones_like(depth, bool)
            col = st['col'][k]; band.append([st['kstd'][k].mean(), st['kmean'][k].std(), st['sat'][k].mean(), st['grad'][k].mean(),
                                             np.linalg.norm(col - col.mean(0), axis=1).mean()])
        band = np.array(band) + 1e-4
        out += list(band.ravel()) + [(depth == b).mean() for b in range(3)]
        out += list(np.log(band[2] / band[0])) + list(np.log(band[1] / band[0]))
    return np.array(out, 'f4')

def frame_path(nm, name, design):
    if nm == 'test6': return h12g.F6 / 'test6' / (name + '_img.png')
    if design == 2: return h12g.F6 / nm / (name + '_img.png')
    base = {'egitim': h12b.FOLD['egitim'], 'egitim2': h12d.FOLD4['egitim2'], 'test4': h12d.FOLD4['test4'], 'egitim3': h12f.FOLD5['egitim3']}[nm]
    return base / (name + '_img.png')

def fog_feats(nm, names, designs, F=None):
    f = OUT / f'oz8_{nm}.npz'
    if f.exists():
        z = np.load(f); assert list(z['names']) == [str(n) for n in names]; return z['G']
    m = model(); t = time.perf_counter(); G = []
    for n, d in zip(names, designs):
        p = (F / (str(n) + '_img.png')) if F is not None else frame_path(nm, str(n), int(d))
        im = load_frame(p); G.append(fogf(im, m.segment(im)['depth']))
    G = np.stack(G); np.savez(f, G=G, names=np.array([str(n) for n in names])); print(nm, len(names), round(time.perf_counter() - t, 1), 's', flush=True)
    return G

def test6_data():
    z = np.load(OUT / 'oz7_test6.npz'); X, Xf, C = h12g.asm(z); names = z['names']; lab = json.load(open(OUT / 'test6_etiket.json'))
    return X, Xf, C, np.array([lab[str(n)] for n in names]), names

def all_train7():
    """v6 eğitimi (dünya 0-14) + test6 kareleri (15-16); sis bloğu ile."""
    X, Xf, C, Y, names = h12g.all_train6()
    off = 0; Gs = []
    for nm, L in (('egitim', 1440), ('egitim2', 600), ('test4', 160), ('egitim3', 600)):
        Gs.append(fog_feats(nm, names[off:off + L], Y[off:off + L, 2])); off += L
    assert off == len(names)
    X6, Xf6, C6, Y6, n6 = test6_data(); G6 = fog_feats('test6', n6, Y6[:, 2])
    return np.r_[X, X6], np.r_[Xf, Xf6], np.r_[C, C6], np.r_[np.concatenate(Gs), G6], np.r_[Y, Y6], np.r_[names, n6]

def feat(X, C, G, use_c, use_g):
    out = [X] + ([C] if use_c else []) + ([G] if use_g else []); return np.concatenate(out, 1)

def decide_m(md, X, Xf):
    S, Sf = md.scores(X), md.scores(Xf); P, M = [], []
    for a, b in zip(S, Sf):
        s = a + b; o = np.sort(s, 1); P.append(s.argmax(1)); M.append(o[:, -1] - o[:, -2])
    return np.stack(P, 1), np.stack(M, 1)

def veri():
    all_train7()

def cv7(cands=None):
    X, Xf, C, G, Y, names = all_train7(); W = wid(names); h12b.ND = 4608 + 2304
    sel6 = json.load(open(OUT / 'cv7.json', encoding='utf-8'))['secilen']['aday']; use_c = h12g.CANDS6[sel6][0]
    cands = cands or {'v6oz': (use_c, False), 'v6oz_sis': (use_c, True)}; res = []; PP = {}
    worlds = sorted(set(W.tolist()))
    for name, (uc, ug) in cands.items():
        A, Af = feat(X, C, G, uc, ug), feat(Xf, C, G, uc, ug); P = np.zeros_like(Y); M = np.zeros(Y.shape)
        for w in worlds:
            tr = W != w; md = Ridge(3000, 3., True).fit(np.r_[A[tr], Af[tr]], np.r_[Y[tr], Y[tr]]); P[W == w], M[W == w] = decide_m(md, A[W == w], Af[W == w])
        acc = (P == Y).mean(0); pw = {NAMES[w]: round(float((P[W == w] == Y[W == w]).all(1).mean()), 3) for w in worlds}
        fw = {NAMES[w]: round(float((P[W == w, 3] == Y[W == w, 3]).mean()), 3) for w in worlds}
        res.append(dict(aday=name, ort=round(float(acc.mean()), 4), tam=round(float((P == Y).all(1).mean()), 4), ayar={k: round(float(a), 3) for k, a in zip(KN, acc)}, dunya_tam=pw, dunya_sis=fw))
        PP[name] = P; PP[name + '_m'] = M; print(res[-1], flush=True)
    best = max(res, key=lambda r: (r['tam'], r['ort'])); json.dump(dict(secilen=best, hepsi=res), open(OUT / 'cv8.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    np.savez(OUT / 'cv8_tahmin.npz', Y=Y, names=names, **PP); print('SECILEN', best['aday'])

def guven():
    """CV dışı margin'e göre doğruluk: her ayar için margin dilimleri ve %95 doğruluk eşiği."""
    z = np.load(OUT / 'cv8_tahmin.npz'); sel = json.load(open(OUT / 'cv8.json', encoding='utf-8'))['secilen']['aday']
    P, M, Y = z[sel], z[sel + '_m'], z['Y']; res = {}
    for i, k in enumerate(KN):
        ok = P[:, i] == Y[:, i]; m = M[:, i]; qs = np.quantile(m, [0, .1, .25, .5, 1])
        dil = [dict(aralik=[round(float(qs[j]), 2), round(float(qs[j + 1]), 2)], dogru=round(float(ok[(m >= qs[j]) & (m <= qs[j + 1])].mean()), 3)) for j in range(4)]
        thr = None
        for t in np.sort(np.unique(np.round(m, 2))):
            if ok[m >= t].mean() >= .95 and (m >= t).mean() > 0: thr = float(t); break
        res[k] = dict(dilimler=dil, esik95=thr, kapsama95=round(float((m >= thr).mean()), 3) if thr is not None else None)
        print(k, res[k], flush=True)
    json.dump(res, open(OUT / 'guven.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

if __name__ == '__main__':
    for c in sys.argv[1:]: globals()[c]()
