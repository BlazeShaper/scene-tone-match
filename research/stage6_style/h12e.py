import json, sys, random, time
import numpy as np
from PIL import Image
import h12b, h12c
from h12b import *
from h12c import extra, assemble, CANDS3
F5 = H12 / 'kareler5' / 'ton'
def tjobs():
    js = []
    for w in (13, 14):
        for p in range(1500, 1510):
            for c in range(2):
                for t in range(3):
                    js.append(job(f'w{w}_p{p}_c{c}_t{t}', w, p, dict(theme=0, shade=0, design=0, fog=1, grade=t), 71000 + w * 1000 + p * 10 + c))
    return js
def cases(mode, seed=2028):
    rng = random.Random(seed); out = []
    for w in (13, 14):
        for p in range(1500, 1510):
            c = rng.randrange(2)
            for tc in range(3):
                for tr in range(3):
                    rw = w if mode == 'ayni' else (27 - w)
                    rp = rng.choice([q for q in range(1500, 1510) if q != p or rw != w])
                    out.append(dict(cur=[w, p, c, tc], ref=f'w{rw}_p{rp}_c{rng.randrange(2)}_t{tr}'))
    return out
def tone_of(n): return int(n.rsplit('_t', 1)[1])
def reader_levels(js):
    f = OUT / 'oz6_ton.npz'
    if not f.exists():
        K = {k: [] for k in ('X', 'Xf', 'D', 'Df', 'E', 'Ef')}
        for j in js:
            im = load_frame(F5 / (j['name'] + '_img.png')); fl = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            K['X'].append(h12b.f3(im)); K['Xf'].append(h12b.f3(fl))
            d, e = extra(im); K['D'].append(d); K['E'].append(e); d, e = extra(fl); K['Df'].append(d); K['Ef'].append(e)
        np.savez(f, **{k: np.stack(v) for k, v in K.items()}, names=np.array([j['name'] for j in js]))
    z = np.load(f); X, Xf = assemble(z['X'], z['D'], z['E']), assemble(z['Xf'], z['Df'], z['Ef'])
    sel = json.load(open(OUT / 'cv4.json', encoding='utf-8'))['secilen']['aday']; a, b, Y, _, _, _ = h12c.data('egitim')
    h12b.ND = 4608 + 2304; md = CANDS3[sel]().fit(np.r_[a, b], np.r_[Y, Y]); P = decide(md, X, Xf)
    return dict(zip([str(n) for n in z['names']], P[:, 4].tolist()))
def ctrl_reader(L, case):
    w, p, c, tc = case['cur']; lr = L[case['ref']]; g = tc; steps = []
    E = lambda q: L[f'w{w}_p{p}_c{c}_t{q}']
    for _ in range(2):
        lg = E(g)
        if lg == lr: break
        s = 1 if lr > lg else -1
        if not 0 <= g + s <= 2: return tc, [], 'dur'
        if abs(lr - E(g + s)) >= abs(lr - lg): return tc, [], 'geri'
        steps.append(s); g += s
    return g, steps, 'bitti'
def ctrl_pkg(m, case):
    w, p, c, tc = case['cur']
    r = m.correct(F5 / (case['ref'] + '_img.png'), lambda q: F5 / f'w{w}_p{p}_c{c}_t{q}_img.png', tc)
    return r['level'], r['steps'], 'bitti' if r['status'] == 'done' else r['status']
def grade(rs):
    n = len(rs); ok = sum(r['son'] == r['cur'][3] + r['hedef'] and r['durum'] == 'bitti' for r in rs)
    wr = sum(any(np.sign(s) != np.sign(r['hedef']) for s in r['adim']) for r in rs)
    return dict(n=n, dogru=ok, oran=round(ok / n, 4), yanlis_yon=int(wr))
def test():
    assert not (OUT / 'ton5_sonuc.json').exists()
    js = tjobs(); godot(F5, js); L = reader_levels(js)
    sys.path.insert(0, 'C:/Users/ugrys/Documents/GitHub/scene-tone-match')
    from scene_tone_match import SceneToneMatch
    m = SceneToneMatch(dino='C:/Users/ugrys/Documents/Codex/Sahne-Hibrit/Hibrit5/dino')
    res = {'okuyucu_tek_kare_ton': round(float(np.mean([L[j['name']] == tone_of(j['name']) for j in js])), 4)}
    for mode in ('ayni', 'farkli'):
        for nm, fn in (('okuyucu', lambda cs: ctrl_reader(L, cs)), ('paket', lambda cs: ctrl_pkg(m, cs))):
            rs = []
            for cs in cases(mode):
                g, st, du = fn(cs); rs.append(dict(cs, son=g, adim=st, durum=du, hedef=tone_of(cs['ref']) - cs['cur'][3]))
            res[f'{mode}_{nm}'] = grade(rs)
    f, k = res['farkli_okuyucu'], res['farkli_paket']
    res['kabul'] = bool(f['oran'] > k['oran'] and f['yanlis_yon'] <= k['yanlis_yon'])
    json.dump(res, open(OUT / 'ton5_sonuc.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print(json.dumps(res, ensure_ascii=False))
if __name__ == '__main__': test()
