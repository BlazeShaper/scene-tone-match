import json, subprocess
from pathlib import Path
import numpy as np
H12 = Path(__file__).resolve().parent
GODOT = 'D:/Araclar/Godot/Godot_v4.6.3-stable_win64_console.exe'
NAMES = ['Şehir','Köy','Kütüphane','Uzay istasyonu','Orman','Gotik şato','Zindan','Çöl çarşısı','Liman','Karlı geçit','Maden','Yeraltı mezarlığı','Sera','Çöl harabesi','Kanalizasyon','Fabrika','Bataklık','Arşiv deposu','Kanyon','Mantar ormanı','Tapınak avlusu','Buz mağarası','Kayalık sahil']
KNOBS = dict(theme=['doğal','neon gece','pastel','noir','gün batımı'], shade=['yumuşak','cel','mürekkep'],
             design=['klasik','çarpık el yapımı','yuvarlak oyuncak'], fog=['açık','normal','yoğun'], grade=['soğuk','nötr','sıcak'])
def palette(seed):
    r = np.random.default_rng(seed).uniform(-.3, .3, 3); r -= r.mean(); return np.exp(r).round(5).tolist()
def job(name, world, pose, style, pal_seed, masks=False):
    return dict(name=name, world=world, pose=pose, palette=palette(pal_seed), masks=masks,
                theme=style['theme'], shade=style['shade'], design=style['design'], fog=style['fog'], grade=style['grade'] - 1)
def godot(folder, jobs, timeout=1800):
    folder = Path(folder).resolve(); folder.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (folder / (j['name'] + '_img.png')).exists()]
    if not todo: return
    todo.sort(key=lambda j: (j['world'], j['design']))
    jf = folder / f'jobs_{len(list(folder.glob("jobs_*.json")))}.json'; jf.write_text(json.dumps(todo))
    si = subprocess.STARTUPINFO(); si.dwFlags |= subprocess.STARTF_USESHOWWINDOW; si.wShowWindow = subprocess.SW_HIDE
    p = subprocess.run([GODOT, '--path', str(H12 / 'world'), '--position', '-32000,-32000', '--audio-driver', 'Dummy',
                        '--log-file', str(folder / 'godot.log'), '--', str(folder), str(jf)], startupinfo=si,
                       creationflags=subprocess.CREATE_NO_WINDOW, timeout=timeout, capture_output=True, text=True, errors='replace')
    miss = [j['name'] for j in todo if not (folder / (j['name'] + '_img.png')).exists()]
    errs = [l for l in p.stderr.splitlines() if 'ERROR' in l and 'certificate' not in l]
    if p.returncode or miss or errs: raise RuntimeError((p.stdout[-400:], p.stderr[-900:], miss[:5]))
