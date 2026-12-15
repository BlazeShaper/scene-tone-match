# 23 dunya galerisi (0-20 egitim, 21-22 yalniz test9) ve cel/murekkep tasarim karsilastirmasi
import sys, json
sys.path.insert(0, '..'); sys.path.insert(0, '.')
from ortak import *
from PIL import Image, ImageDraw, ImageFont
R = Path('C:/Users/ugrys/Documents/GitHub/scene-tone-match/examples')
EN = ['City','Village','Library','Space station','Forest','Gothic castle','Dungeon','Desert bazaar','Harbor','Snow pass','Mine','Catacomb','Greenhouse','Desert ruins','Sewer','Factory','Swamp','Archive','Canyon','Mushroom forest','Temple court','Ice cave','Rocky coast']
G = H12 / 'onizleme_v8' / 'galeri'; js = json.load(open(G / 'jobs_0.json'))
base = js[0]; jobs = [dict(base, name=f'w{w}_p5020', world=w) for w in (21, 22)]
godot(G, jobs)
f = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 15); W, H, T, P = 300, 188, 30, 6
fig = Image.new('RGB', (5 * (W + P) + P, 5 * (H + T) + P), 'white'); d = ImageDraw.Draw(fig)
for w in range(23):
    x, y = P + (w % 5) * (W + P), P + (w // 5) * (H + T)
    fig.paste(Image.open(G / f'w{w}_p5020_img.png').convert('RGB').resize((W, H)), (x, y))
    d.text((x + 2, y + H + 4), f'{w}  {EN[w]}', fill=(30, 30, 30), font=f)
    t = 'train' if w <= 20 else 'test only'; d.text((x + W - d.textlength(t, font=f) - 2, y + H + 4), t, fill=(110, 110, 110), font=f)
fig.save(R / 'worlds.png')
V = H12 / 'onizleme_v9'; W, H, L = 420, 262, 150
rows = [('Mushroom forest\ncel', 'w19_s1'), ('Mushroom forest\nink', 'w19_s2'), ('Canyon\ncel', 'w18_s1'), ('Mine\nink', 'w10_s2')]
cols = [('rounded toy', 'd2_f0'), ('classic, before (0.5)', 'd0_f0'), ('classic, now (0.6)', 'd0_f3')]
fig = Image.new('RGB', (L + 3 * (W + P), 28 + len(rows) * (H + P)), 'white'); d = ImageDraw.Draw(fig)
for i, (t, _) in enumerate(cols): d.text((L + i * (W + P) + 4, 4), t, fill=(30, 30, 30), font=f)
for k, (t, s) in enumerate(rows):
    y = 28 + k * (H + P); d.multiline_text((8, y + H // 2 - 20), t, fill=(30, 30, 30), font=f)
    for i, (_, c) in enumerate(cols): fig.paste(Image.open(V / f'{s}_{c}_img.png').convert('RGB').resize((W, H)), (L + i * (W + P), y))
fig.save(R / 'design_cel.png'); print('ok')
