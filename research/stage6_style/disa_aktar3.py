# kullanim: python disa_aktar3.py   (v6: dunya 0-14, kapsul tasarim, renk orani ext=2)
import json, sys, numpy as np
import h12b, h12g
from h12f import withc
sel = json.load(open(h12b.OUT / 'cv7.json', encoding='utf-8'))['secilen']['aday']; use, lam = h12g.CANDS6[sel]
X, Xf, C, Y, _ = h12g.all_train6(); h12b.ND = 4608 + 2304
A = np.r_[withc(X, C, use), withc(Xf, C, use)]; md = h12b.Ridge(lam, 3., True).fit(A, np.r_[Y, Y])
mu, sd = A.mean(0), A.std(0) + 1e-6
D = dict(mu=mu.astype('f8'), sd=sd.astype('f8'), nd=h12b.ND, wcol=md.wcol, ext=2 if use else 1)
for i, w in enumerate(md.W): D[f'W{i}'] = w.astype('f4')
for t in range(5):
    for i, w in enumerate(md.Wc[t]): D[f'Wc{t}_{i}'] = w.astype('f4')
R = 'C:/Users/ugrys/Documents/GitHub/scene-tone-match'
np.savez_compressed(R + '/scene_tone_match/weights/style_head.npz', **D); print('v6', sel, 'ext', D['ext'])
sys.path.insert(0, R)
from scene_tone_match.style import StyleReader, NAMES
r = StyleReader(dino='C:/Users/ugrys/Documents/Codex/Sahne-Hibrit/Hibrit5/dino')
z = np.load(h12b.OUT / 'test6_tahmin.npz'); P, names = z['P6'], z['names']; same = 0
for n, p in zip(names, P):
    q = r.read(h12g.F6 / 'test6' / (str(n) + '_img.png'))['levels']; same += all(q[k] == p[i] for i, k in enumerate(NAMES))
print('paket = kilitli tahmin', same, '/', len(P))
