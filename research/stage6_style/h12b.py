import json, sys, time, random
import numpy as np
from PIL import Image
from h12 import *
import h12
def split2(name):
    if name == 'egitim':
        js, st = split('egitim'); r = random.Random(22); worlds, poses = range(8), range(660, 780)
    else:
        js, st = [], {}; r = random.Random(14); worlds, poses = (8, 9, 10), range(900, 960)
    for w in worlds:
        for p in poses:
            s = rand_style(r); n = f'w{w}_p{p}'; st[n] = s; js.append(job(n, w, p, s, 50000 + w * 1000 + p))
    return js, st
FOLD = {'egitim': H12 / 'kareler2' / 'egitim', 'test2': H12 / 'kareler3' / 'test2'}
def f3(im):
    m = model(); torch = m.torch
    seg = m.segment(im); depth = seg['depth'].reshape(1440); cls = seg['classes'].reshape(1440)
    a0 = (np.asarray(im.resize(tuple(m.cfg['dino_input']), Image.Resampling.BICUBIC), 'f4') / 255. - np.array([.485, .456, .406], 'f4')) / np.array([.229, .224, .225], 'f4')
    x = torch.from_numpy(a0[None]).permute(0, 3, 1, 2).contiguous().to(m.device)
    with torch.inference_mode():
        hs = m.dino(pixel_values=x, output_hidden_states=True).hidden_states
    toks = [hs[i][0, 1:].float().cpu().numpy() for i in m.cfg['dino_layers']]
    d = []
    for t in toks: d += [t.mean(0), t.std(0)]
    for t in toks[1:]:
        for c in range(3):
            k = cls == c; d.append(t[k].mean(0) if k.sum() >= 5 else t.mean(0))
    a = np.asarray(im, 'f4') / 255.; lum = a @ LUMA
    mx, mn = a.max(2), a.min(2); s = (mx - mn) / (mx + 1e-4); hue = np.asarray(im.convert('HSV'), 'f4')[..., 0] / 255.
    hh = np.histogram(hue, 12, (0, 1), weights=s)[0] / (s.sum() + 1e-4)
    gx, gy = np.abs(np.diff(lum, axis=1))[:-1], np.abs(np.diff(lum, axis=0))[:, :-1]; g = np.sqrt(gx ** 2 + gy ** 2)
    gh = np.histogram(np.log10(g + 1e-4), 10, (-4, 0))[0] / g.size
    col = np.concatenate([a.reshape(-1, 3).mean(0), a.reshape(-1, 3).std(0), np.percentile(lum, [5, 25, 50, 75, 95]),
                          np.histogram(lum, 12, (0, 1))[0] / lum.size, np.histogram(s, 8, (0, 1))[0] / s.size, hh, gh,
                          [s.mean(), (lum < .06).mean(), (g > .2).mean(), lum[:200].mean() - lum[400:].mean(), lum[:200].std(), lum[400:].std()],
                          m._global(a), m._bands(a, depth), [m.tone(im, depth)]])
    return np.concatenate(d + [col]).astype('f4')
ND = 384 * 12
def extract(name):
    js, st = split2(name); F = FOLD[name]; godot(F, js)
    f = OUT / f'oz3_{name}.npz'
    if f.exists(): return
    X, Xf = [], []; t = time.perf_counter()
    for j in js:
        im = load_frame(F / (j['name'] + '_img.png')); X.append(f3(im)); Xf.append(f3(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
    np.savez(f, X=np.stack(X), Xf=np.stack(Xf), names=np.array([j['name'] for j in js]), Y=np.array([[st[j['name']][k] for k in KN] for j in js]))
    print(name, len(js), 'kare', round(time.perf_counter() - t, 1), 's', flush=True)
# ---------- modeller
NK = [len(KNOBS[k]) for k in KN]
def std_fit(X, wcol):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    def tr(A):
        Z = (A - mu) / sd; Z[:, ND:] *= wcol; return Z
    return tr
def ridge_w(Z, T, lam):
    Z1 = np.c_[Z, np.ones(len(Z))]; A = Z1.T @ Z1 + lam * np.eye(Z1.shape[1]); A[-1, -1] -= lam
    return np.linalg.solve(A, Z1.T @ T)
def ridge_s(Z, W): return np.c_[Z, np.ones(len(Z))] @ W
def onehot(y, n): return np.eye(n)[y] * 2 - 1
def ridge_all(Z, Y, lam):   # tum ayarlar tek cozumde (ayni A matrisi); ayar basina ridge_w ile ayni sonuc
    T = np.concatenate([onehot(Y[:, i], n) for i, n in enumerate(NK)], 1); Wt = ridge_w(Z, T, lam)
    return np.split(Wt, np.cumsum(NK)[:-1], axis=1)
class Ridge:
    def __init__(s, lam, wcol, cond=False): s.lam, s.wcol, s.cond = lam, wcol, cond
    def fit(s, X, Y):
        s.tr = std_fit(X, s.wcol); Z = s.tr(X)
        s.W = ridge_all(Z, Y, s.lam)
        if s.cond:
            s.Wc = {}
            for t in range(5):
                k = Y[:, 0] == t
                s.Wc[t] = ridge_all(Z[k], Y[k], s.lam)
        return s
    def scores(s, X):
        Z = s.tr(X); S = [ridge_s(Z, w) for w in s.W]
        if s.cond:
            th = S[0].argmax(1)
            for i in range(1, 5):
                C = np.stack([ridge_s(Z, s.Wc[t][i]) for t in range(5)])
                S[i] = .5 * S[i] + .5 * C[th, np.arange(len(Z))]
        return S
class MLP:
    def __init__(s, hid=512, drop=.3, wd=1e-2, ep=300, n=5, wcol=3.): s.h, s.d, s.wd, s.ep, s.n, s.wcol = hid, drop, wd, ep, n, wcol
    def fit(s, X, Y):
        import torch; s.torch = torch; s.tr = std_fit(X, s.wcol); Z = torch.tensor(s.tr(X), device='cuda'); Yt = torch.tensor(Y, device='cuda')
        s.nets = []
        for seed in range(s.n):
            torch.manual_seed(seed)
            net = torch.nn.Sequential(torch.nn.Dropout(.1), torch.nn.Linear(Z.shape[1], s.h), torch.nn.GELU(), torch.nn.Dropout(s.d), torch.nn.Linear(s.h, sum(NK))).cuda()
            opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=s.wd)
            for e in range(s.ep):
                o = net(Z); loss = 0; c = 0
                for i, n in enumerate(NK): loss = loss + torch.nn.functional.cross_entropy(o[:, c:c + n], Yt[:, i]); c += n
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval(); s.nets.append(net)
        return s
    def scores(s, X):
        torch = s.torch; Z = torch.tensor(s.tr(X), device='cuda')
        with torch.inference_mode(): P = sum(torch.cat([torch.softmax(o[:, c:c + n], 1) for c, n in zip(np.cumsum([0] + NK[:-1]), NK)], 1) for o in [net(Z) for net in s.nets]) / s.n
        P = P.cpu().numpy(); out = []; c = 0
        for n in NK: out.append(P[:, c:c + n]); c += n
        return out
def decide(md, X, Xf):
    S, Sf = md.scores(X), md.scores(Xf); return np.stack([(a + b).argmax(1) for a, b in zip(S, Sf)], 1)
CANDS = {**{f'ridge_l{l}_w{w}': (lambda l=l, w=w: Ridge(l, w)) for l in (300, 1000, 3000) for w in (1., 3.)},
         **{f'kosullu_l{l}_w{w}': (lambda l=l, w=w: Ridge(l, w, True)) for l in (1000, 3000) for w in (1., 3.)},
         **{f'mlp_h{h}_d{d}': (lambda h=h, d=d: MLP(h, d)) for h in (256, 512) for d in (.3, .5)}}
def cv():
    z = np.load(OUT / 'oz3_egitim.npz'); X, Xf, Y = z['X'], z['Xf'], z['Y']; W = np.array([int(n.split('_')[0][1:]) for n in z['names']])
    res = []
    for name, mk in CANDS.items():
        P = np.zeros_like(Y); t = time.perf_counter()
        for w in range(8):
            tr = W != w; md = mk().fit(np.r_[X[tr], Xf[tr]], np.r_[Y[tr], Y[tr]]); P[W == w] = decide(md, X[W == w], Xf[W == w])
        acc = (P == Y).mean(0)
        res.append(dict(aday=name, ort=round(float(acc.mean()), 4), tam=round(float((P == Y).all(1).mean()), 4), ayar={k: round(float(a), 3) for k, a in zip(KN, acc)}, sn=round(time.perf_counter() - t)))
        print(res[-1], flush=True)
    best = max(res, key=lambda r: (r['tam'], r['ort'])); json.dump(dict(secilen=best, hepsi=res), open(OUT / 'cv3.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('SECILEN', best)
def final_model():
    sel = json.load(open(OUT / 'cv3.json', encoding='utf-8'))['secilen']['aday']
    z = np.load(OUT / 'oz3_egitim.npz'); return CANDS[sel]().fit(np.r_[z['X'], z['Xf']], np.r_[z['Y'], z['Y']]), sel
def test():
    assert not (OUT / 'test2_sonuc.json').exists()
    md, sel = final_model(); z = np.load(OUT / 'oz3_test2.npz'); P = decide(md, z['X'], z['Xf']); Y = z['Y']
    W = np.array([int(n.split('_')[0][1:]) for n in z['names']]); res = dict(model=sel)
    for nm, k in [('genel', np.ones(len(Y), bool))] + [(NAMES[w], W == w) for w in (8, 9, 10)]:
        acc = (P[k] == Y[k]).mean(0); res[nm] = dict(ort=round(float(acc.mean()), 4), tam=round(float((P[k] == Y[k]).all(1).mean()), 4), ayar={kk: round(float(a), 3) for kk, a in zip(KN, acc)})
    res['kabul'] = bool(res['genel']['ort'] >= .85 and res['genel']['tam'] >= .5)
    np.save(OUT / 'test2_tahmin.npy', P); json.dump(res, open(OUT / 'test2_sonuc.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
if __name__ == '__main__':
    for c in sys.argv[1:]:
        if c == 'veri': extract('egitim'); extract('test2')
        else: globals()[c]()
