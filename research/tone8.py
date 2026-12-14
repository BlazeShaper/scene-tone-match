"""Hibrit 8 Deney 2 · yüzey tonu düzeltmesi.
Ton tahmincisi yalnız görüntüden çalışır (motor maskesi kullanmaz).
Kademeler: 0 soğuk mavi (grade -1), 1 nötr (0), 2 sıcak kehribar (+1).
python tone8.py egit | kilit | test | puan
"""
from base8 import *
import hashlib,random
T=D/'ton';T.mkdir(exist_ok=True)
RUNS=D/'ton'/'render'
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rgb(p):
    with Image.open(p) as im:return np.asarray(im.convert('RGB').resize((240,150),Image.Resampling.BOX),dtype='f')/255.
def feats(a):
    """Yalnız görüntü: siyah arka plan ve parlak ışık kaynakları dışarıda, logaritmik renk oranları."""
    lum=a@np.array([.213,.715,.072],'f')
    ok=(lum>.03)&(lum<.85)&~((a[...,0]>.9)&(a[...,1]>.7))
    e=.02
    r,g,b=[a[...,i][ok]+e for i in range(3)]
    l=lum[ok]
    rows=[]
    for q in (np.log(r/b),np.log(g/b),np.log(r/g)):
        rows+= [q.mean(),*np.percentile(q,[10,25,50,75,90])]
        # parlaklığa göre: sis karışmış koyu / orta / açık
        for lo,hi in ((0,.25),(.25,.5),(.5,1)):
            k=(l>=lo)&(l<hi)
            rows.append(q[k].mean() if k.sum()>20 else q.mean())
    rows+=[l.mean(),l.std(),ok.mean()]
    return np.array(rows,'f')
def table(worlds):
    X,y,meta=[],[],[]
    for w in worlds:
        for p in range(10):
            for t in range(3):
                X.append(feats(rgb(FRAMES/f'w{w}_{p:02}_{t}.png')));y.append(t-1.);meta.append((w,p,t))
    return np.array(X),np.array(y),meta
def fit(X,y,lam,cols):
    X=X[:,cols];mu=X.mean(0);sd=X.std(0)+1e-6
    Z=(X-mu)/sd
    A=Z.T@Z+lam*np.eye(Z.shape[1])
    w=np.linalg.solve(A,Z.T@(y-y.mean()))
    return dict(mu=mu,sd=sd,w=w,b=y.mean(),cols=np.array(cols),lam=lam)
def est(m,x):
    x=np.atleast_2d(x)[:,m['cols']]
    return ((x-m['mu'])/m['sd'])@m['w']+m['b']
FEATURE_SETS={'tum':list(range(30)),'r_b':list(range(9)),'oran':list(range(27))}
def decide(dist,margin):
    """dist = ref - güncel (kademe). 'yok' / 'dur' / +1 / -1"""
    a=abs(dist)
    if a<.5-margin:return 'yok'
    if a<=.5+margin:return 'dur'
    return 1 if dist>0 else -1
def simulate(m,margin,cases,image):
    """Render yerine hazır kareleri kullanan dev simülasyonu (motor deterministik, doğrulandı)."""
    out=[]
    for (w,p,tc),(rw,rp,tr) in cases:
        ref=float(est(m,feats(image(rw,rp,tr)))[0])
        g=tc;steps=[];status='bitti'
        for _ in range(2):
            d=ref-float(est(m,feats(image(w,p,g)))[0])
            a=decide(d,margin)
            if a=='yok':break
            if a=='dur' or not 0<=g+a<=2:status='dur';break
            nd=ref-float(est(m,feats(image(w,p,g+a)))[0])
            if abs(nd)>=abs(d):status='geri';g=tc;steps=[];break
            steps.append(a);g+=a
        out.append(dict(hedef=tr-tc,son=g-tc,adim=steps,durum=status))
    return out
def grade(rs):
    n=len(rs)
    ok=sum(r['son']==r['hedef'] and r['durum']=='bitti' for r in rs)
    wrong=sum(any(np.sign(s)!=np.sign(r['hedef']) for s in r['adim']) for r in rs)
    return dict(n=n,yon_ve_durma=ok/n,dogru=ok,yanlis_yon=wrong,dur=sum(r['durum']!='bitti' for r in rs))
def cases_for(worlds,refworlds,seed):
    rng=random.Random(seed);c=[]
    for w in worlds:
        for p in range(10):
            for tc in range(3):
                for tr in range(3):
                    rw=rng.choice([x for x in refworlds if x!=w] or refworlds)
                    rp=rng.randrange(10)
                    if rw==w and rp==p:rp=(rp+1)%10
                    c.append(((w,p,tc),(rw,rp,tr)))
    return c
def train():
    X,y,_=table(range(3));Xd,yd,_=table([3])
    img=lambda w,p,t:rgb(FRAMES/f'w{w}_{p:02}_{t}.png')
    cache={}
    def cimg(w,p,t):
        if (w,p,t) not in cache:cache[w,p,t]=img(w,p,t)
        return cache[w,p,t]
    dev=cases_for([3],[0,1,2],83)
    runs=[];best=None
    for fs,cols in FEATURE_SETS.items():
        for lam in (.1,1.,10.,100.):
            m=fit(X,y,lam,cols)
            pd=est(m,Xd)
            mae=float(np.abs(pd-yd).mean());acc=float(np.mean(np.clip(np.round(pd),-1,1)==yd))
            for margin in (0.,.1,.2):
                g=grade(simulate(m,margin,dev,cimg))
                r=dict(oznitelik=fs,lam=lam,margin=margin,dev_mae=round(mae,4),dev_kademe_acc=round(acc,4),**g)
                runs.append(r);print(r,flush=True)
                key=(g['yanlis_yon']==0,g['yon_ve_durma'],-margin,-mae)
                if best is None or key>best[0]:best=(key,r,m)
    _,r,m=best
    np.savez(T/'ton_model.npz',**{k:v for k,v in m.items()},margin=r['margin'])
    write(T/'egitim.json',dict(secilen=r,kosular=runs))
    print('SECILEN',r)
def lock():
    assert not (T/'kilit.json').exists()
    write(T/'kilit.json',dict(zaman=time.strftime('%Y-%m-%d %H:%M:%S'),
        dosyalar={f.name:h(f) for f in [T/'ton_model.npz',T/'egitim.json',D/'tone8.py',D/'render.py',D/'world'/'world.gd',D/'world'/'world.gdshader']},
        olcut=dict(yon_ve_durma_min=.8,yanlis_yon=0,koruma_ihlali=0)))
    print('kilitlendi')
def load():
    z=np.load(T/'ton_model.npz');m={k:z[k] for k in z.files}
    return m,float(m.pop('margin'))
def test():
    """Orman (4) ↔ Gotik şato (5): her adım Godot'ta gerçekten render edilir."""
    import importlib.util
    spec=importlib.util.spec_from_file_location('render8',D/'render.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);render=mod.render
    lk=read(T/'kilit.json')['dosyalar']
    for n,f in [('ton_model.npz',T/'ton_model.npz'),('tone8.py',D/'tone8.py'),('render.py',D/'render.py')]:assert h(f)==lk[n],n
    assert not (T/'tahmin.json').exists()
    m,margin=load()
    def shot(w,p,g):
        f=RUNS/f'w{w}_p{p}_g{g}'
        if not (f/'trial.png').exists():render(f,w,p,g-1)
        return f
    cases=cases_for([4,5],[4,5],808)
    log=[];t0=time.perf_counter()
    for (w,p,tc),(rw,rp,tr) in cases:
        # referans: yalnız görüntü dosyası (ayrı tutulur), güncel: motor sahnesi + kendi parametresi
        ref=float(est(m,feats(rgb(FRAMES/f'w{rw}_{rp:02}_{tr}.png')))[0])
        start=shot(w,p,tc)
        keep0=np.asarray(Image.open(start/'keep.png').convert('L'));cls0=np.asarray(Image.open(start/'class.png').convert('RGB'))
        a0=np.asarray(Image.open(start/'trial.png').convert('RGB'));lit=keep0>127
        g=tc;steps=[];status='bitti';ihlal=0;izler=[]
        for _ in range(2):
            cur=float(est(m,feats(rgb(shot(w,p,g)/'trial.png')))[0]);d=ref-cur
            a=decide(d,margin);izler.append(dict(g=g,tahmin=round(cur,3),fark=round(d,3),karar=a))
            if a=='yok':break
            if a=='dur' or not 0<=g+a<=2:status='dur';break
            f=shot(w,p,g+a)
            keep=np.asarray(Image.open(f/'keep.png').convert('L'));cls=np.asarray(Image.open(f/'class.png').convert('RGB'))
            img=np.asarray(Image.open(f/'trial.png').convert('RGB'))
            korundu=bool((keep==keep0).all() and (cls==cls0).all() and (img[lit]==a0[lit]).all())
            nd=ref-float(est(m,feats(rgb(f/'trial.png')))[0])
            if not korundu:ihlal+=1
            if not korundu or abs(nd)>=abs(d):status='geri' if korundu else 'koruma_geri';g=tc;steps=[];break
            steps.append(a);g+=a
        log.append(dict(sahne=[w,p],referans_dosya=f'w{rw}_{rp:02}_{tr}.png',ref_tahmin=round(ref,3),baslangic_g=tc,son_g=g,adim=steps,durum=status,koruma_ihlali=ihlal,izler=izler))
    write(T/'tahmin.json',dict(saniye=round(time.perf_counter()-t0,2),kayit=log))
    write(T/'tahmin_kilidi.json',dict(zaman=time.strftime('%Y-%m-%d %H:%M:%S'),sha=h(T/'tahmin.json')))
    print('tahmin kilitlendi',len(log),'vaka')
def score():
    assert h(T/'tahmin.json')==read(T/'tahmin_kilidi.json')['sha']
    log=read(T/'tahmin.json')['kayit']
    rs=[]
    for r in log:
        tr=int(r['referans_dosya'].split('_')[2][0])  # anahtar burada açılır
        rs.append(dict(hedef=tr-r['baslangic_g'],son=r['son_g']-r['baslangic_g'],adim=r['adim'],denenen=[i['karar'] for i in r['izler'] if i['karar'] in (1,-1)],durum=r['durum'],dunya=r['sahne'][0],ihlal=r['koruma_ihlali']))
    res=dict(genel=grade(rs))
    for w in (4,5):res[NAMES[w]]=grade([r for r in rs if r['dunya']==w])
    for k in (0,1,2):res[f'fark_{k}_kademe']=grade([r for r in rs if abs(r['hedef'])==k])
    res['koruma_ihlali']=sum(r['ihlal'] for r in rs)
    res['denenip_geri_alinan_yanlis_yon']=sum(any(np.sign(s)!=np.sign(r['hedef']) for s in r['denenen']) and not any(np.sign(s)!=np.sign(r['hedef']) for s in r['adim']) for r in rs)
    res['render_sayisi']=len(list(RUNS.glob('*/trial.png')))
    g=res['genel'];res['kabul']=bool(g['yon_ve_durma']>=.8 and g['yanlis_yon']==0 and res['koruma_ihlali']==0)
    write(T/'test_sonuc.json',res);print(json.dumps(res,ensure_ascii=False,indent=1))
if __name__=='__main__':
    {'egit':train,'kilit':lock,'test':test,'puan':score}[sys.argv[1]]()
