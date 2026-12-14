import json, sys, time, random
import numpy as np
from PIL import Image
from ortak import *
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from scene_tone_match.model import SceneToneMatch, load_frame, LUMA
OUT = H12 / 'sonuc'; OUT.mkdir(exist_ok=True)
KN = list(KNOBS)
def rand_style(r): return {k: r.randrange(len(v)) for k, v in KNOBS.items()}
def split(name):
    r = random.Random({'egitim': 12, 'test': 13}[name]); js = []; st = {}
    worlds, poses = ((range(8), range(600, 660)) if name == 'egitim' else ((8, 9, 10), range(700, 730)))
    for w in worlds:
        for p in poses:
            s = rand_style(r); n = f'w{w}_p{p}'; st[n] = s; js.append(job(n, w, p, s, 50000 + w * 1000 + p))
    return js, st
M = None
def model():
    global M
    if M is None: M = SceneToneMatch(dino=__import__('os').environ.get('DINO', 'facebook/dinov2-small'))
    return M
def feats(path):
    m = model(); torch = m.torch; im = load_frame(path)
    a0 = (np.asarray(im.resize(tuple(m.cfg['dino_input']), Image.Resampling.BICUBIC), 'f4') / 255. - np.array([.485, .456, .406], 'f4')) / np.array([.229, .224, .225], 'f4')
    x = torch.from_numpy(a0[None]).permute(0, 3, 1, 2).contiguous().to(m.device)
    with torch.inference_mode():
        hs = m.dino(pixel_values=x, output_hidden_states=True).hidden_states
    d = []
    for i in m.cfg['dino_layers']:
        t = hs[i][0, 1:].float(); d += [t.mean(0).cpu().numpy(), t.std(0).cpu().numpy()]
    a = np.asarray(im, 'f4') / 255.; lum = a @ LUMA
    mx, mn = a.max(2), a.min(2); s = (mx - mn) / (mx + 1e-4); hue = np.asarray(im.convert('HSV'), 'f4')[..., 0] / 255.
    hh = np.histogram(hue, 12, (0, 1), weights=s)[0] / (s.sum() + 1e-4)
    gx, gy = np.abs(np.diff(lum, axis=1))[:-1], np.abs(np.diff(lum, axis=0))[:, :-1]; g = np.sqrt(gx ** 2 + gy ** 2)
    gh = np.histogram(np.log10(g + 1e-4), 10, (-4, 0))[0] / g.size
    top, bot = lum[:200], lum[400:]
    col = np.concatenate([a.reshape(-1, 3).mean(0), a.reshape(-1, 3).std(0), np.percentile(lum, [5, 25, 50, 75, 95]),
                          np.histogram(lum, 12, (0, 1))[0] / lum.size, np.histogram(s, 8, (0, 1))[0] / s.size, hh, gh,
                          [s.mean(), (lum < .06).mean(), (g > .2).mean(), top.mean() - bot.mean(), top.std(), bot.std()],
                          m._global(a), m._bands(a, m.segment(im)['depth'].reshape(1440)), [m.tone(im)]])
    return np.concatenate(d + [col * 1.0]).astype('f4'), len(np.concatenate(d))
def extract(name):
    js, st = split(name); F = H12 / 'kareler2' / name; godot(F, js)
    f = OUT / f'oz2_{name}.npz'
    if f.exists(): return
    X = []; t = time.perf_counter()
    for j in js: X.append(feats(F / (j['name'] + '_img.png'))[0])
    np.savez(f, X=np.stack(X), names=np.array([j['name'] for j in js]), Y=np.array([[st[j['name']][k] for k in KN] for j in js]))
    print(name, len(js), 'kare', round(time.perf_counter() - t, 1), 's', flush=True)
def fit(X, Y, lam, nd, wcol):
    mu, sd = X.mean(0), X.std(0) + 1e-6; Z = (X - mu) / sd; Z[:, nd:] *= wcol
    Z1 = np.c_[Z, np.ones(len(Z))]; A = Z1.T @ Z1 + lam * np.eye(Z1.shape[1]); A[-1, -1] -= lam
    W = [np.linalg.solve(A, Z1.T @ (np.eye(len(KNOBS[k]))[Y[:, i]] * 2 - 1)) for i, k in enumerate(KN)]
    return dict(mu=mu, sd=sd, nd=nd, wcol=wcol, W=W)
def predict(md, X):
    Z = (X - md['mu']) / md['sd']; Z[:, md['nd']:] *= md['wcol']; Z1 = np.c_[Z, np.ones(len(Z))]
    return np.stack([(Z1 @ w).argmax(1) for w in md['W']], 1)
def cv():
    z = np.load(OUT / 'oz2_egitim.npz'); X, Y = z['X'], z['Y']; W = np.array([int(n.split('_')[0][1:]) for n in z['names']])
    nd = 384 * 6; res = []
    for lam in (10, 30, 100, 300, 1000, 3000):
        for wcol in (1., 3., 6.):
            P = np.zeros_like(Y)
            for w in range(8):
                md = fit(X[W != w], Y[W != w], lam, nd, wcol); P[W == w] = predict(md, X[W == w])
            acc = (P == Y).mean(0); res.append(dict(lam=lam, wcol=wcol, ort=round(float(acc.mean()), 4), tam=round(float((P == Y).all(1).mean()), 4),
                                                   ayar={k: round(float(a), 3) for k, a in zip(KN, acc)}))
            print(res[-1], flush=True)
    best = max(res, key=lambda r: (r['ort'], r['tam'])); json.dump(dict(secilen=best, hepsi=res), open(OUT / 'cv.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    md = fit(X, Y, best['lam'], nd, best['wcol']); np.savez(OUT / 'tarz_basligi.npz', mu=md['mu'], sd=md['sd'], nd=nd, wcol=md['wcol'], **{f'W{i}': w for i, w in enumerate(md['W'])})
    print('SECILEN', best)
def load_head():
    z = np.load(OUT / 'tarz_basligi.npz'); return dict(mu=z['mu'], sd=z['sd'], nd=int(z['nd']), wcol=float(z['wcol']), W=[z[f'W{i}'] for i in range(5)])
def test():
    assert not (OUT / 'test_sonuc.json').exists()
    z = np.load(OUT / 'oz2_test.npz'); P = predict(load_head(), z['X']); Y = z['Y']
    W = np.array([int(n.split('_')[0][1:]) for n in z['names']]); res = {}
    for nm, k in [('genel', np.ones(len(Y), bool))] + [(NAMES[w], W == w) for w in (8, 9, 10)]:
        acc = (P[k] == Y[k]).mean(0); res[nm] = dict(ort=round(float(acc.mean()), 4), tam=round(float((P[k] == Y[k]).all(1).mean()), 4), ayar={kk: round(float(a), 3) for kk, a in zip(KN, acc)})
    res['kabul'] = bool(res['genel']['ort'] >= .85 and res['genel']['tam'] >= .5)
    np.save(OUT / 'test_tahmin.npy', P); json.dump(res, open(OUT / 'test_sonuc.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
if __name__ == '__main__':
    for c in sys.argv[1:]:
        if c == 'veri': extract('egitim'); extract('test')
        else: globals()[c]()
