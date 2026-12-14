import sys, json
from PIL import Image, ImageDraw, ImageFont
R = str(__import__('pathlib').Path(__file__).resolve().parents[2]); sys.path.insert(0, R)
from scene_tone_match import StyleReader, SETTINGS
from gosterim2 import REFS, TARGET, ALL, F
from ortak import KNOBS
EN = ['City', 'Village', 'Library', 'Space station', 'Forest', 'Gothic castle', 'Dungeon', 'Desert bazaar', 'Harbor', 'Snow pass', 'Mine']
KEY = dict(theme='theme', shade='shading', design='design', fog='fog', grade='tone')
FN = 'C:/Windows/Fonts/'; f_b = ImageFont.truetype(FN + 'arialbd.ttf', 30); f_m = ImageFont.truetype(FN + 'arial.ttf', 22); f_s = ImageFont.truetype(FN + 'arial.ttf', 19)
r = StyleReader(dino=__import__('os').environ.get('DINO', 'facebook/dinov2-small'), weights=R + '/weights')
desc = lambda s: ', '.join(s.values())
read = {n: r.read(F / f'ref{n}_img.png') for n, *_ in REFS}
W, H, M = 640, 400, 16
fig = Image.new('RGB', (3 * W + 4 * M, 90 + len(REFS) * (H + 110)), (18, 18, 20)); d = ImageDraw.Draw(fig)
d.text((M, 20), 'Style transfer from one reference: the model reads the style, the engine redraws another world in it', fill=(240, 240, 240), font=f_b)
y = 90; log = []
for n, w, p, s in REFS:
    truth = {KEY[k]: v for k, v in s.items()}; got = read[n]['levels']; ok = sum(got[k] == truth[k] for k in truth)
    log.append(dict(reference=n, truth={k: SETTINGS[k][v] for k, v in truth.items()}, read=read[n]['settings'], correct=ok))
    tw = TARGET[n][0]
    for j, (img, cap) in enumerate(zip([f'ref{n}', f'cur{n}', f'out{n}'], [f'Reference ({EN[w]})', f'Before ({EN[tw]}, default style)', f'After ({EN[tw]})'])):
        x = M + j * (W + M); fig.paste(Image.open(F / f'{img}_img.png').convert('RGB').resize((W, H), Image.Resampling.LANCZOS), (x, y + 34)); d.text((x, y), cap, fill=(225, 225, 225), font=f_m)
    d.text((M, y + H + 42), f'Read by the model: {desc(read[n]["settings"])}   ({ok}/5 settings correct)', fill=(120, 220, 140) if ok == 5 else (240, 190, 90), font=f_s)
    y += H + 110
fig.save(R + '/examples/style_transfer.png')
for ref, key, out in (('A', 'all_', 'style_one_reference_neon.png'), ('C', 'allc_', 'style_one_reference_noir.png')):
    W2, H2 = 560, 350; g = Image.new('RGB', (W2 + 3 * W2 + 5 * M, 80 + 2 * (H2 + 40)), (18, 18, 20)); d = ImageDraw.Draw(g)
    d.text((M, 18), f'One reference frame, six worlds redrawn in the style read from it: {desc(read[ref]["settings"])}', fill=(240, 240, 240), font=f_m)
    g.paste(Image.open(F / f'ref{ref}_img.png').convert('RGB').resize((W2, H2)), (M, 100)); d.text((M, 70), 'Reference', fill=(255, 210, 120), font=f_m)
    for i, (w, p) in enumerate(ALL):
        x = 2 * M + W2 + (i % 3) * (W2 + M); yy = 100 + (i // 3) * (H2 + 40)
        g.paste(Image.open(F / f'{key}{w}_img.png').convert('RGB').resize((W2, H2)), (x, yy)); d.text((x, yy - 30), EN[w], fill=(225, 225, 225), font=f_m)
    g.save(R + '/examples/' + out)
# settings gallery: one harbor frame per setting value
G = __import__('pathlib').Path('onizleme3'); W3, H3 = 384, 240
rows = [('theme', 'Colour theme', 'theme'), ('shade', 'Shading', 'shading'), ('design', 'Prop design', 'design'), ('fog', 'Fog', 'fog'), ('grade', 'Tone', 'tone')]
gal = Image.new('RGB', (170 + 5 * (W3 + 8), len(rows) * (H3 + 34) + 10), (18, 18, 20)); d = ImageDraw.Draw(gal)
for ri, (k, lab, ek) in enumerate(rows):
    yy = 10 + ri * (H3 + 34); d.text((10, yy + H3 // 2), lab, fill=(240, 240, 240), font=f_m)
    for v in range(len(KNOBS[k])):
        x = 170 + v * (W3 + 8); gal.paste(Image.open(G / f'{k}{v}_img.png').convert('RGB').resize((W3, H3)), (x, yy + 26)); d.text((x, yy), SETTINGS[ek][v], fill=(200, 200, 200), font=f_s)
gal.save(R + '/examples/style_settings.png')
json.dump(log, open(R + '/results/h12_style_showcase.json', 'w'), indent=1); print(json.dumps(log, indent=1))
