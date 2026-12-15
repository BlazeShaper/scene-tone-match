# v9: dunya 0-20, cel/murekkepte kose tonu (facet .3), kosesli klasik, kapsul, renk orani (ext=2) -> paket; test9 kilitli tahminiyle dogrulama
import sys, numpy as np
import h12b, h12l
X, Xf, C, Y, _ = h12l.train9(); h12b.ND = 4608 + 2304
A = np.r_[np.c_[X, C], np.c_[Xf, C]]; md = h12b.Ridge(3000, 3., True).fit(A, np.r_[Y, Y])
D = dict(mu=A.mean(0).astype('f8'), sd=(A.std(0) + 1e-6).astype('f8'), nd=h12b.ND, wcol=md.wcol, ext=2)
for i, w in enumerate(md.W): D[f'W{i}'] = w.astype('f4')
for t in range(5):
    for i, w in enumerate(md.Wc[t]): D[f'Wc{t}_{i}'] = w.astype('f4')
R = 'C:/Users/ugrys/Documents/GitHub/scene-tone-match'
np.savez_compressed(R + '/scene_tone_match/weights/style_head.npz', **D); print('v9 yazildi', flush=True)
sys.path.insert(0, R)
from scene_tone_match.style import StyleReader, NAMES
r = StyleReader(dino='C:/Users/ugrys/Documents/Codex/Sahne-Hibrit/Hibrit5/dino')
z = np.load(h12b.OUT / 'test9_tahmin.npz'); P, names = z['P9'], z['names']; same = 0
for n, p in zip(names, P):
    q = r.read(h12l.F12 / 'test9' / (str(n) + '_img.png'))['levels']; same += all(q[k] == p[i] for i, k in enumerate(NAMES))
print('paket = kilitli tahmin', same, '/', len(P))
