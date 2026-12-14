import json, sys, numpy as np
import h12b
md, sel = h12b.final_model()
z = np.load(h12b.OUT / 'oz3_egitim.npz'); X = np.r_[z['X'], z['Xf']]
mu, sd = X.mean(0), X.std(0) + 1e-6
D = dict(mu=mu.astype('f8'), sd=sd.astype('f8'), nd=h12b.ND, wcol=md.wcol)
for i, w in enumerate(md.W): D[f'W{i}'] = w.astype('f4')
for t in range(5):
    for i, w in enumerate(md.Wc[t]): D[f'Wc{t}_{i}'] = w.astype('f4')
R = str(__import__('pathlib').Path(__file__).resolve().parents[2])
np.savez_compressed(R + '/weights/style_head.npz', **D); print(sel)
sys.path.insert(0, R)
from scene_tone_match.style import StyleReader, NAMES
r = StyleReader(dino=__import__('os').environ.get('DINO', 'facebook/dinov2-small'), weights=R + '/weights')
t = np.load(h12b.OUT / 'oz3_test2.npz'); P = np.load(h12b.OUT / 'test2_tahmin.npy'); Y = t['Y']; same = 0
for n, p in zip(t['names'], P):
    q = r.read(h12b.FOLD['test2'] / (str(n) + '_img.png'))['levels']; same += all(q[k] == p[i] for i, k in enumerate(NAMES))
print('paket = kilitli tahmin', same, '/', len(P), ' tam dogru', round(float((P == Y).all(1).mean()), 4))
