"""Hibrit 8 Deney 1 · hold testi (Orman + Gotik şato).
Sıra PLAN.md'ye göre: kilit -> anonim tahmin -> anahtar.
python test8.py kilit | tahmin | puan
"""
from heads import *
import hashlib
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
MODELS={'kontrol':D/'baseline.npz','secilen':D/'depth_object.npz'}
def lock():
    assert not (D/'model_kilidi.json').exists(),'Model kilidi zaten var; yeniden yazılmaz.'
    files=[*MODELS.values(),D/'training.json',D/'heads.py',D/'base8.py',B/'hold.json',B/'hold.npy',B/'hold_pixels.npy']
    write(D/'model_kilidi.json',dict(zaman=time.strftime('%Y-%m-%d %H:%M:%S'),dosyalar={f.name:h(f) for f in files}))
    print('model kilitlendi')
def guess():
    lockd=read(D/'model_kilidi.json')['dosyalar']
    for f in [*MODELS.values(),B/'hold.npy',B/'hold_pixels.npy',B/'hold.json']:
        assert h(f)==lockd[f.name],f'{f.name} kilitten sonra değişmiş'
    assert not (D/'tahmin_kilidi.json').exists(),'Tahmin zaten kilitli.'
    x,p=data('hold')
    out={};cost={}
    for name,path in MODELS.items():
        m=dict(np.load(path))
        t=time.perf_counter()
        z=np.stack([predict(x[i:i+1],p[i:i+1],m)[0] for i in range(len(x))]).astype('f4')
        cost[name]=round(time.perf_counter()-t,3)
        np.save(D/f'tahmin_{name}.npy',z)
        out[f'tahmin_{name}.npy']=h(D/f'tahmin_{name}.npy')
    write(D/'tahmin_kilidi.json',dict(zaman=time.strftime('%Y-%m-%d %H:%M:%S'),saniye=cost,dosyalar=out))
    print('tahminler kilitlendi',cost)
def score():
    lockd=read(D/'tahmin_kilidi.json')['dosyalar']
    for f,v in lockd.items():assert h(D/f)==v,f'{f} kilitten sonra değişmiş'
    y,g=truth('hold')   # anahtar burada açılır
    res={}
    for name in MODELS:
        z=np.load(D/f'tahmin_{name}.npy')
        r=dict(genel=metrics(z,y))
        for w in sorted(set(g[:,0])):
            k=g[:,0]==w
            r[NAMES[w]]=metrics(z[k],y[k])
        res[name]=r
    a,b=res['kontrol']['genel'],res['secilen']['genel']
    d_iou=100*(b['objects']['mean']-a['objects']['mean'])
    d_acc=100*(b['depth']['acc']-a['depth']['acc'])
    cost=read(B/'cost.json')
    res['karar']=dict(nesne_iou_farki_puan=round(d_iou,2),derinlik_dogruluk_farki_puan=round(d_acc,2),
        esik_puan=3,kabul=bool(d_iou>=3 and d_acc>=3),
        bellek_mib=max(v['torch_peak_mib'] for v in cost.values()),bellek_siniri_mib=5632,
        hold_ozellik_saniye=cost['hold']['seconds'],sure_siniri_saniye=600)
    write(D/'test_sonuc.json',res)
    for name in MODELS:
        for k,v in res[name].items():
            print(f"{name:8} {k:12} IoU {v['objects']['mean']:.4f}  derinlik acc {v['depth']['acc']:.4f}  derinlik IoU {v['depth']['mean']:.4f}")
    print(res['karar'])
if __name__=='__main__':
    {'kilit':lock,'tahmin':guess,'puan':score}[sys.argv[1]]()
