# Kahin deneyi: gercek derinlikle sis egimi ozellikleri sis ayarini ayirir mi? (yalniz kesif, secim degil)
import json, subprocess, sys
import numpy as np
from PIL import Image
from ortak import *
import h12f
from derinlik import read_depth
LUMA = np.array([.299, .587, .114], 'f4'); FK = H12 / 'kareler_kahin'; OUT = H12 / 'sonuc'
BINS = [0, 4, 7, 10, 14, 20, 30, 45, 200]
def slopef(a, z):
    L = a @ LUMA; T = lambda x: x.reshape(30, 20, 48, 20, *x.shape[2:]).swapaxes(1, 2).reshape(1440, 400, *x.shape[2:])
    tl, tz, tc = T(L), T(z), T(a); con = tl.std(1); dz = np.median(tz, 1); col = tc.mean(1)
    ok = dz < 120; f = []
    lc = np.log(con + 1e-3)
    if ok.sum() > 10:
        A = np.c_[dz[ok], np.ones(ok.sum())]; s, b = np.linalg.lstsq(A, lc[ok], rcond=None)[0]
    else: s, b = 0., 0.
    far = ok & (dz >= np.quantile(dz[ok], .8)) if ok.any() else ok
    fc = col[far].mean(0) if far.any() else col.mean(0); dist = np.linalg.norm(col - fc, axis=1)
    if ok.sum() > 10: s2 = np.linalg.lstsq(np.c_[dz[ok], np.ones(ok.sum())], np.log(dist[ok] + 1e-3), rcond=None)[0][0]
    else: s2 = 0.
    bc, bd = [], []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        k = ok & (dz >= lo) & (dz < hi); bc.append(lc[k].mean() if k.sum() >= 3 else np.nan); bd.append(np.log(dist[k].mean() + 1e-3) if k.sum() >= 3 else np.nan)
    bc, bd = np.array(bc), np.array(bd)
    ref = bc[~np.isnan(bc)][0] if (~np.isnan(bc)).any() else 0.; refd = bd[~np.isnan(bd)][0] if (~np.isnan(bd)).any() else 0.
    bc = np.nan_to_num(bc - ref, nan=0.); bd = np.nan_to_num(bd - refd, nan=0.)
    return np.r_[s, b, s2, bc, bd, np.median(dz[ok]) if ok.any() else 0., np.quantile(dz[ok], .9) if ok.any() else 0.].astype('f4')
def run():
    js, st = h12f.split5('egitim3'); jd = [dict(j, depth=True) for j in js]
    FK.mkdir(exist_ok=True); todo = [j for j in jd if not (FK / (j['name'] + '_depth6.png')).exists()]
    if todo:
        jf = FK / 'jobs.json'; jf.write_text(json.dumps(todo))
        subprocess.run([GODOT, '--path', str(H12 / 'world_v9'), '--position', '-32000,-32000', '--audio-driver', 'Dummy', '--', str(FK), str(jf)], capture_output=True, timeout=7200)
    S, Y, W = [], [], []
    for j in js:
        a = np.asarray(Image.open(FK / (j['name'] + '_img.png')).convert('RGB'), 'f4') / 255.; z = read_depth(str(FK / j['name']))
        S.append(slopef(a, z)); Y.append(st[j['name']]['fog']); W.append(j['world'])
    np.savez(OUT / 'kahin.npz', S=np.stack(S), Y=np.array(Y), W=np.array(W), names=np.array([j['name'] for j in js])); print('kahin ozellik', len(S), flush=True)
def ridge_cls(Xtr, ytr, Xte, lam):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Z = (Xtr - mu) / sd; Zt = (Xte - mu) / sd
    Z1 = np.c_[Z, np.ones(len(Z))]; T = np.eye(3)[ytr] * 2 - 1; A = Z1.T @ Z1 + lam * np.eye(Z1.shape[1]); A[-1, -1] -= lam
    return (np.c_[Zt, np.ones(len(Zt))] @ np.linalg.solve(A, Z1.T @ T)).argmax(1)
def degerlendir():
    z = np.load(OUT / 'kahin.npz'); S, Y, W, n = z['S'], z['Y'], z['W'], z['names']
    g = np.load(OUT / 'kahin_gc.npz'); assert list(g['names']) == list(n); G, C = g['G'], g['C']
    for name, X in (('sis blogu (bant)', G), ('kahin egim', S), ('kahin + blok', np.c_[S, G]), ('renk orani + blok', np.c_[C, G]), ('kahin + renk + blok', np.c_[S, C, G])):
        for lam in (1., 10., 100.):
            P = np.zeros_like(Y)
            for w in np.unique(W):
                k = W == w; P[k] = ridge_cls(X[~k], Y[~k], X[k], lam)
            print(f'{name:<22} lam {lam:>5}: sis {np.mean(P == Y):.3f}  kisa dunyalar (2,3,11) {np.mean(P[np.isin(W,(2,3,11))] == Y[np.isin(W,(2,3,11))]):.3f}', flush=True)
if __name__ == '__main__':
    for c in sys.argv[1:]: globals()[c]()
