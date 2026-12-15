# kullanim: python disa_aktar2.py v3|v4   (v3: dunya 0-7, v4: dunya 0-12; genisletilmis ozellikler)
import json, sys, numpy as np
import h12b, h12c, h12d
which = sys.argv[1]
if which == 'v3':
    sel = json.load(open(h12b.OUT / 'cv4.json', encoding='utf-8'))['secilen']['aday']; a, b, Y, _, _, _ = h12c.data('egitim')
    ref = ('test3', h12b.H12 / 'kareler3' / 'test3', np.load(h12b.OUT / 'test3_tahmin.npz')['P3'], h12c.data('test3')[3])
else:
    sel = json.load(open(h12b.OUT / 'cv5.json', encoding='utf-8'))['secilen']['aday']; a, b, Y, _ = h12d.all_train()
    ref = ('test4', h12d.FOLD4['test4'], np.load(h12b.OUT / 'test4_tahmin.npz')['P4'], h12d.load5('test4')[3])
h12b.ND = 4608 + 2304; X = np.r_[a, b]; md = h12c.CANDS3[sel]().fit(X, np.r_[Y, Y])
mu, sd = X.mean(0), X.std(0) + 1e-6
D = dict(mu=mu.astype('f8'), sd=sd.astype('f8'), nd=h12b.ND, wcol=md.wcol, ext=1)
for i, w in enumerate(md.W): D[f'W{i}'] = w.astype('f4')
for t in range(5):
    for i, w in enumerate(md.Wc[t]): D[f'Wc{t}_{i}'] = w.astype('f4')
R = 'C:/Users/ugrys/Documents/GitHub/scene-tone-match'
np.savez_compressed(R + '/weights/style_head.npz', **D); print(which, sel)
sys.path.insert(0, R)
from scene_tone_match.style import StyleReader, NAMES
r = StyleReader(dino='C:/Users/ugrys/Documents/Codex/Sahne-Hibrit/Hibrit5/dino', weights=R + '/weights')
name, F, P, names = ref; same = 0
for n, p in zip(names, P):
    q = r.read(F / (str(n) + '_img.png'))['levels']; same += all(q[k] == p[i] for i, k in enumerate(NAMES))
print('paket = kilitli tahmin', same, '/', len(P))
