import json, numpy as np
from PIL import Image, ImageDraw, ImageFont
from h12 import *
import h12b
from scene_tone_match.model import load_frame
F = H12 / 'gosterim2'; FN = 'C:/Windows/Fonts/'
f_b = ImageFont.truetype(FN + 'arialbd.ttf', 30); f_m = ImageFont.truetype(FN + 'arial.ttf', 22); f_s = ImageFont.truetype(FN + 'arial.ttf', 19)
DEF = dict(theme=0, shade=0, design=0, fog=1, grade=1)
REFS = [('A', 8, 801, dict(theme=1, shade=2, design=2, fog=0, grade=1)),
        ('B', 9, 802, dict(theme=2, shade=1, design=2, fog=2, grade=1)),
        ('C', 10, 803, dict(theme=3, shade=2, design=1, fog=2, grade=1)),
        ('D', 8, 804, dict(theme=4, shade=0, design=1, fog=1, grade=2))]
TARGET = {'A': (10, 811), 'B': (8, 812), 'C': (9, 813), 'D': (10, 814)}   # baska dunya, baska kamera
ALL = [(4, 821), (5, 822), (6, 823), (8, 824), (9, 825), (10, 826)]
def desc(s): return ', '.join(KNOBS[k][s[k]] for k in KN)
def main():
    md, _ = h12b.final_model()
    jobs = [job(f'ref{n}', w, p, s, 70000 + i) for i, (n, w, p, s) in enumerate(REFS)]
    jobs += [job(f'cur{n}', *TARGET[n], DEF, 71000 + i) for i, (n, *_ ) in enumerate(REFS)]
    godot(F, jobs)
    read = {}
    for n, w, p, s in REFS:
        im = load_frame(F / f'ref{n}_img.png'); P = h12b.decide(md, h12b.f3(im)[None], h12b.f3(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT))[None])[0]; read[n] = {k: int(v) for k, v in zip(KN, P)}
    jobs = [job(f'out{n}', *TARGET[n], read[n], 71000 + i) for i, (n, *_ ) in enumerate(REFS)]
    jobs += [job(f'all_{w}', w, p, read['A'], 72000 + w) for w, p in ALL] + [job(f'allc_{w}', w, p, read['C'], 72000 + w) for w, p in ALL]
    godot(F, jobs)
    log = []
    W, H, M = 640, 400, 16
    fig = Image.new('RGB', (3 * W + 4 * M, 90 + len(REFS) * (H + 110)), (18, 18, 20)); d = ImageDraw.Draw(fig)
    d.text((M, 20), 'Tek referanstan tarz aktarma: model referansa bakar, motor başka bir dünyayı o tarzda yeniden çizer', fill=(240, 240, 240), font=f_b)
    y = 90
    for n, w, p, s in REFS:
        ok = [read[n][k] == s[k] for k in KN]; log.append(dict(ref=n, gercek=desc(s), okunan=desc(read[n]), dogru=sum(ok)))
        tw = TARGET[n][0]
        caps = [f'Referans ({NAMES[w]})', f'Önce ({NAMES[tw]}, varsayılan tarz)', f'Model sonrası ({NAMES[tw]})']
        for j, (img, cap) in enumerate(zip([f'ref{n}', f'cur{n}', f'out{n}'], caps)):
            x = M + j * (W + M); fig.paste(Image.open(F / f'{img}_img.png').convert('RGB').resize((W, H), Image.Resampling.LANCZOS), (x, y + 34))
            d.text((x, y), cap, fill=(225, 225, 225), font=f_m)
        d.text((M, y + H + 42), 'Modelin okuduğu: ' + desc(read[n]) + f'   ({sum(ok)}/5 ayar doğru)', fill=(120, 220, 140) if all(ok) else (240, 190, 90), font=f_s)
        y += H + 110
    fig.save(F / 'tarz_aktarma.png')
    for ref, key in (('A', 'all_'), ('C', 'allc_')):
        W2, H2 = 560, 350; g = Image.new('RGB', (W2 + 3 * W2 + 5 * M, 80 + 2 * (H2 + 40)), (18, 18, 20)); d = ImageDraw.Draw(g)
        d.text((M, 18), f'Bir referans görsel, altı dünyaya uygulanan tarz: {desc(read[ref])}', fill=(240, 240, 240), font=f_m)
        g.paste(Image.open(F / f'ref{ref}_img.png').convert('RGB').resize((W2, H2)), (M, 100)); d.text((M, 70), 'Referans', fill=(255, 210, 120), font=f_m)
        for i, (w, p) in enumerate(ALL):
            x = 2 * M + W2 + (i % 3) * (W2 + M); yy = 100 + (i // 3) * (H2 + 40)
            g.paste(Image.open(F / f'{key}{w}_img.png').convert('RGB').resize((W2, H2)), (x, yy)); d.text((x, yy - 30), NAMES[w], fill=(225, 225, 225), font=f_m)
        g.save(F / f'tum_dunyalar_{ref}.png')
    json.dump(log, open(F / 'okuma.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print(json.dumps(log, ensure_ascii=False, indent=1))
if __name__ == '__main__': main()
