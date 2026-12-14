from ortak import *
from PIL import Image
import sys; F = H12 / ('onizleme' + (sys.argv[1] if len(sys.argv) > 1 else '')); base = dict(theme=0, shade=0, design=0, fog=1, grade=1)
jobs = []
for k, vals in KNOBS.items():
    for v in range(len(vals)):
        st = dict(base); st[k] = v; jobs.append(job(f'{k}{v}', 8, 501, st, 91000))
godot(F, jobs)
W, H = 384, 240; rows = [(k, len(v)) for k, v in KNOBS.items()]
fig = Image.new('RGB', (5 * W, len(rows) * H))
for r, (k, n) in enumerate(rows):
    for v in range(n): fig.paste(Image.open(F / f'{k}{v}_img.png').convert('RGB').resize((W, H)), (v * W, r * H))
fig.save(F / 'izgara.png'); print('ok')
