from ortak import *
from PIL import Image
F = H12 / 'onizleme_v9' / 'yeni'; jobs = []; rows = []
sts = [dict(theme=0, shade=0, design=0, fog=1, grade=1), dict(theme=0, shade=0, design=2, fog=1, grade=1), dict(theme=1, shade=1, design=0, fog=1, grade=1), dict(theme=3, shade=2, design=1, fog=2, grade=1)]
for w in (21, 22):
    r = []
    for i, s in enumerate(sts):
        n = f'w{w}_{i}'; jobs.append(job(n, w, 9000 + i, s, 99200 + w)); r.append(n)
    rows.append(r)
godot(F, jobs)
W, H = 400, 250; fig = Image.new('RGB', (4 * W, 2 * H))
for k, r in enumerate(rows):
    for i, n in enumerate(r): fig.paste(Image.open(F / f'{n}_img.png').convert('RGB').resize((W, H)), (i * W, k * H))
fig.save(F / 'izgara.png'); print('ok')
