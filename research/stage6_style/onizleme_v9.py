from ortak import *
from PIL import Image, ImageDraw
F = H12 / 'onizleme_v9'; jobs = []; rows = []
cols = [('rounded', 2, 0.), ('classic f0', 0, 0.), ('classic f.3', 0, .3), ('classic f.5', 0, .5)]
for w, sh in [(19, 1), (19, 2), (18, 1), (10, 2)]:
    r = []
    for lab, d, fa in cols:
        n = f'w{w}_s{sh}_d{d}_f{int(fa*10)}'; j = job(n, w, 5003, dict(theme=0, shade=sh, design=d, fog=1, grade=1), 99100 + w); j['facet'] = fa; jobs.append(j); r.append(n)
    rows.append((f'{NAMES[w]} sh{sh}', r))
godot(F, jobs)
W, H = 400, 250; fig = Image.new('RGB', (4 * W, len(rows) * H + 24), 'white'); dr = ImageDraw.Draw(fig)
for i, (lab, _, _) in enumerate(cols): dr.text((i * W + 6, 6), lab, fill='black')
for k, (lab, r) in enumerate(rows):
    for i, n in enumerate(r): fig.paste(Image.open(F / f'{n}_img.png').convert('RGB').resize((W, H)), (i * W, 24 + k * H))
    dr.text((6, 30 + k * H), lab, fill='white')
fig.save(F / 'izgara.png'); print('ok')
