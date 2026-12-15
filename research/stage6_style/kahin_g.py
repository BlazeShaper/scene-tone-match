# kahin kareleri icin sis blogu (yerlesim kafasi derinligi) ve renk orani, ayni karelerden
import numpy as np
from h12b import load_frame, model, OUT
from h12f import chroma
from h12h import fogf
import kahin
z = np.load(OUT / 'kahin.npz'); m = model(); G, C = [], []
for n in z['names']:
    im = load_frame(kahin.FK / (str(n) + '_img.png')); G.append(fogf(im, m.segment(im)['depth'])); C.append(chroma(im))
np.savez(OUT / 'kahin_gc.npz', G=np.stack(G), C=np.stack(C), names=z['names']); print('ok', len(G))
