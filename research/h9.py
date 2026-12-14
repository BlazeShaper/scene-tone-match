"""Hibrit 9 · paletten bağımsız ton düzeltmesi. PLAN.md'ye bakın.
python h9.py veri | ozellik | egit | kilit | test | puan | analiz
"""
from pathlib import Path
import sys,json,time,hashlib,random,subprocess
H9=Path(__file__).resolve().parent
H8=H9.parent/'Hibrit8'
sys.path.insert(0,str(H8))
import heads as H1          # Deney 1 derinlik başlığı (değişmeden)
from base8 import np,Image,read,write,NAMES
GODOT=Path('D:/Araclar/Godot/Godot_v4.6.3-stable_win64_console.exe')
F=H9/'frames';R=H9/'render';OUT=H9/'sonuc';OUT.mkdir(exist_ok=True)
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
# ---------- veri
def palette(seed):
    r=np.random.default_rng(seed).uniform(-.3,.3,3);r-=r.mean()
    return np.exp(r).round(5).tolist()
SPLITS={'train':dict(worlds=[0,1,2],poses=range(10),pals=4,seed=1000),
        'dev':dict(worlds=[3],poses=range(10),pals=2,seed=2000),
        'test':dict(worlds=[4,5],poses=range(100,110),pals=2,seed=3000)}
def jobs(split):
    s=SPLITS[split];out=[]
    for w in s['worlds']:
        for p in s['poses']:
            for c in range(s['pals']):
                pal=palette(s['seed']+w*1000+p*10+c)
                for t in range(3):
                    out.append(dict(world=w,pose=p,grade=t-1,palette=pal,name=f'w{w}_p{p}_c{c}_t{t}',split=split,c=c,t=t))
    return out
def godot(folder,js,timeout=900):
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=True)
    jf=folder/'jobs.json';jf.write_text(json.dumps(js),encoding='utf-8')
    si=subprocess.STARTUPINFO();si.dwFlags|=subprocess.STARTF_USESHOWWINDOW;si.wShowWindow=subprocess.SW_HIDE
    cmd=[GODOT,'--path',H9/'world','--position','-32000,-32000','--audio-driver','Dummy','--log-file',folder/'godot.log','--',folder,jf]
    p=subprocess.run(cmd,startupinfo=si,creationflags=subprocess.CREATE_NO_WINDOW,timeout=timeout,capture_output=True,text=True,errors='replace')
    miss=[j['name'] for j in js if not (folder/(j['name']+'_img.png')).exists()]
    if p.returncode or miss or f'JOBS {len(js)}' not in p.stdout.replace('JOBS  ','JOBS '):raise RuntimeError((p.stdout[-500:],p.stderr[-800:],miss[:5]))
def data():
    allj=[]
    for s in SPLITS:
        js=jobs(s);godot(F,js);allj+=js;print(s,len(js),flush=True)
    write(H9/'veri.json',allj)
    write(H9/'veri_sha.json',{j['name']:h(F/(j['name']+'_img.png')) for j in allj})
# ---------- öznitelik
def rgb(p):
    with Image.open(p) as im:return np.asarray(im.convert('RGB'),dtype='f')/255.
def tiles(a):
    lum=a@np.array([.213,.715,.072],'f')
    ok=(lum>.03)&(lum<.85)&~((a[...,0]>.9)&(a[...,1]>.7))
    n=ok.reshape(30,20,48,20).sum((1,3))
    s=(a*ok[...,None]).reshape(30,20,48,20,3).sum((1,3))
    m=s/np.maximum(n,1)[...,None]
    return m.reshape(1440,3),(n>=40).reshape(1440)
def global_feats(a):
    lum=a@np.array([.213,.715,.072],'f')
    ok=(lum>.03)&(lum<.85)&~((a[...,0]>.9)&(a[...,1]>.7))
    e=.02;r,g,b=[a[...,i][ok]+e for i in range(3)];l=lum[ok];rows=[]
    for q in (np.log(r/b),np.log(g/b),np.log(r/g)):
        rows+=[q.mean(),*np.percentile(q,[10,25,50,75,90])]
        for lo,hi in ((0,.25),(.25,.5),(.5,1)):
            k=(l>=lo)&(l<hi);rows.append(q[k].mean() if k.sum()>20 else q.mean())
    return np.array(rows,'f')
def band_feats(a,band):
    m,v=tiles(a);e=.02
    q=np.column_stack([np.log((m[:,0]+e)/(m[:,2]+e)),np.log((m[:,1]+e)/(m[:,2]+e)),np.log((m[:,0]+e)/(m[:,1]+e)),m@np.array([.213,.715,.072],'f')])
    allm=q[v].mean(0) if v.any() else np.zeros(4,'f')
    per=[q[v&(band==b)].mean(0) if (v&(band==b)).sum()>=3 else allm for b in range(3)]
    frac=[float((v&(band==b)).mean()) for b in range(3)]
    return np.concatenate([*per,per[2]-per[0],per[1]-per[0],frac]).astype('f')
class Depth:
    """Deney 1 başlığı: görüntüden yakın/orta/uzak bölgeleri."""
    def __init__(s):
        from features import load_model
        s.net=load_model('dino','cuda')
        z=np.load(H8/'depth_object.npz');s.m={k:z[k] for k in z.files}
    def __call__(s,path):
        im=Image.open(path).convert('RGB')
        from base8 import extract,appearance
        f=extract([im],s.net,'cuda');p=appearance([im])
        return H1.predict(f,p,s.m)[0][:,3:6].argmax(1)
def oracle_band(path):
    a=np.asarray(Image.open(path).convert('RGB'),dtype='f')/255.
    c=a.reshape(30,20,48,20,3).mean((1,3)).reshape(-1,3);c[:,2]+=np.maximum(0,1-c.sum(1))
    return c.argmax(1)
def featurize():
    js=read(H9/'veri.json');dep=Depth();rows={};t0=time.perf_counter()
    for j in js:
        img=F/(j['name']+'_img.png');a=rgb(img);pb=dep(img);ob=oracle_band(F/(j['name']+'_range.png'))
        rows[j['name']]=dict(A=global_feats(a).tolist(),B=band_feats(a,pb).tolist(),C=band_feats(a,ob).tolist(),
                              band_acc=float((pb==ob).mean()))
    write(H9/'oznitelik.json',rows)
    print('oznitelik',len(rows),round(time.perf_counter()-t0,1),'sn',flush=True)
# ---------- model
SETS={'A':lambda r:r['A'],'B':lambda r:r['B'],'AB':lambda r:r['A']+r['B']}
ANALIZ={'C':lambda r:r['C'],'yakin':lambda r:r['C'][0:4]}
def fit(X,y,lam):
    mu=X.mean(0);sd=X.std(0)+1e-6;Z=(X-mu)/sd
    w=np.linalg.solve(Z.T@Z+lam*np.eye(Z.shape[1]),Z.T@(y-y.mean()))
    return dict(mu=mu,sd=sd,w=w,b=np.array(y.mean()),lam=np.array(lam))
def est(m,x):return float(((np.asarray(x)-m['mu'])/m['sd'])@m['w']+m['b'])
def decide(d,margin):
    a=abs(d)
    if a<.5-margin:return 'yok'
    if a<=.5+margin:return 'dur'
    return 1 if d>0 else -1
def cases(split,seed):
    """Güncel sahne: (w,p,c,tc). Referans: başka dünya (dev'de tek dünya olduğu için başka poz) ve kendi paleti."""
    s=SPLITS[split];rng=random.Random(seed);out=[]
    for w in s['worlds']:
        for p in s['poses']:
            c=rng.randrange(s['pals'])
            for tc in range(3):
                for tr in range(3):
                    rw=rng.choice([x for x in s['worlds'] if x!=w] or [w])
                    rp=rng.choice([x for x in s['poses'] if x!=p or rw!=w])
                    out.append(dict(cur=[w,p,c,tc],ref=f'w{rw}_p{rp}_c{rng.randrange(s["pals"])}_t{tr}'))
    return out
def loop(m,margin,ref_x,cur_x,tc,render_check=None):
    """cur_x(g) -> öznitelik; render_check(g) -> korundu mu."""
    ref=est(m,ref_x);g=tc;steps=[];status='bitti';izler=[];ihlal=0
    for _ in range(2):
        cur=est(m,cur_x(g));d=ref-cur;a=decide(d,margin);izler.append(dict(g=g,tahmin=round(cur,3),fark=round(d,3),karar=a))
        if a=='yok':break
        if a=='dur' or not 0<=g+a<=2:status='dur';break
        ok=True if render_check is None else render_check(g+a)
        nd=ref-est(m,cur_x(g+a))
        if not ok:ihlal+=1
        if not ok or abs(nd)>=abs(d):status='geri' if ok else 'koruma_geri';g=tc;steps=[];break
        steps.append(a);g+=a
    return dict(ref_tahmin=round(ref,3),son_g=g,adim=steps,durum=status,izler=izler,koruma_ihlali=ihlal)
def tone_of(name):return int(name.split('_t')[1])
def grade(rs):
    n=len(rs);ok=sum(r['son']==r['hedef'] and r['durum']=='bitti' for r in rs)
    wrong=sum(any(np.sign(s)!=np.sign(r['hedef']) for s in r['adim']) for r in rs)
    return dict(n=n,yon_ve_durma=round(ok/n,4),dogru=ok,yanlis_yon=wrong,dur=sum(r['durum']!='bitti' for r in rs))
def simulate(m,margin,key,rows,split,seed):
    rs=[]
    for cs in cases(split,seed):
        w,p,c,tc=cs['cur']
        r=loop(m,margin,key(rows[cs['ref']]),lambda g:key(rows[f'w{w}_p{p}_c{c}_t{g}']),tc)
        rs.append(dict(hedef=tone_of(cs['ref'])-tc,son=r['son_g']-tc,adim=r['adim'],durum=r['durum'],dunya=w))
    return rs
def matrix(names,rows,key):
    return np.array([key(rows[n]) for n in names],'f'),np.array([tone_of(n)-1. for n in names],'f')
def names(split):return [j['name'] for j in read(H9/'veri.json') if j['split']==split]
def train():
    rows=read(H9/'oznitelik.json');runs=[];best=None
    for fs,key in SETS.items():
        X,y=matrix(names('train'),rows,key);Xd,yd=matrix(names('dev'),rows,key)
        for lam in (.1,1.,10.,100.):
            m=fit(X,y,lam);pd=np.array([est(m,x) for x in Xd])
            for margin in (0.,.1,.2):
                g=grade(simulate(m,margin,key,rows,'dev',91))
                r=dict(oznitelik=fs,lam=lam,margin=margin,dev_mae=round(float(np.abs(pd-yd).mean()),4),**g)
                runs.append(r);print(r,flush=True)
                k=(g['yanlis_yon']==0,g['yon_ve_durma'],-margin,-r['dev_mae'])
                if best is None or k>best[0]:best=(k,r,m)
    _,r,m=best
    np.savez(OUT/'ton_model.npz',**m,margin=r['margin'])
    write(OUT/'egitim.json',dict(secilen=r,kosular=runs));print('SECILEN',r)
def lock():
    assert not (OUT/'kilit.json').exists()
    fs=[OUT/'ton_model.npz',OUT/'egitim.json',H9/'h9.py',H9/'PLAN.md',H9/'world'/'world.gd',H9/'world'/'world.gdshader',H8/'depth_object.npz']
    write(OUT/'kilit.json',dict(zaman=time.strftime('%Y-%m-%d %H:%M:%S'),dosyalar={str(f.relative_to(H9.parent)):h(f) for f in fs}))
    print('kilitlendi')
def load():
    z=np.load(OUT/'ton_model.npz');m={k:z[k] for k in z.files};return m,float(m.pop('margin'))
def test():
    for f,v in read(OUT/'kilit.json')['dosyalar'].items():assert h(H9.parent/f)==v,f
    assert not (OUT/'tahmin.json').exists()
    m,margin=load();sel=read(OUT/'egitim.json')['secilen']['oznitelik']
    dep=Depth();rows=read(H9/'oznitelik.json');meta={j['name']:j for j in read(H9/'veri.json')}
    def x_of(path):
        a=rgb(path);r={'A':global_feats(a).tolist()}
        if 'B' in sel:r['B']=band_feats(a,dep(path)).tolist()
        return SETS[sel](r)
    cache={}
    def shot(w,p,c,g):
        k=(w,p,c,g)
        if k not in cache:
            j=dict(meta[f'w{w}_p{p}_c{c}_t{g}']);j['name']=f'w{w}_p{p}_c{c}_g{g}'
            f=R/j['name'];
            if not (f/(j['name']+'_img.png')).exists():godot(f,[j],timeout=120)
            cache[k]=f/j['name']
        return cache[k]
    log=[];t0=time.perf_counter()
    for cs in cases('test',808):
        w,p,c,tc=cs['cur']
        start=shot(w,p,c,tc)
        keep0=np.asarray(Image.open(str(start)+'_keep.png').convert('L'));cls0=np.asarray(Image.open(str(start)+'_class.png').convert('RGB'))
        a0=np.asarray(Image.open(str(start)+'_img.png').convert('RGB'));lit=keep0>127
        def check(g):
            s=shot(w,p,c,g)
            keep=np.asarray(Image.open(str(s)+'_keep.png').convert('L'));cls=np.asarray(Image.open(str(s)+'_class.png').convert('RGB'))
            img=np.asarray(Image.open(str(s)+'_img.png').convert('RGB'))
            return bool((keep==keep0).all() and (cls==cls0).all() and (img[lit]==a0[lit]).all())
        xs={}
        def cur_x(g):
            if g not in xs:xs[g]=x_of(str(shot(w,p,c,g))+'_img.png')
            return xs[g]
        r=loop(m,margin,x_of(F/(cs['ref']+'_img.png')),cur_x,tc,check)
        r.update(sahne=cs['cur'],referans=cs['ref'],baslangic_g=tc);log.append(r)
    write(OUT/'tahmin.json',dict(saniye=round(time.perf_counter()-t0,1),kayit=log))
    write(OUT/'tahmin_kilidi.json',dict(zaman=time.strftime('%Y-%m-%d %H:%M:%S'),sha=h(OUT/'tahmin.json')))
    print('tahmin kilitlendi',len(log))
def score():
    assert h(OUT/'tahmin.json')==read(OUT/'tahmin_kilidi.json')['sha']
    rs=[]
    for r in read(OUT/'tahmin.json')['kayit']:
        tc=r['baslangic_g']
        rs.append(dict(hedef=tone_of(r['referans'])-tc,son=r['son_g']-tc,adim=r['adim'],durum=r['durum'],dunya=r['sahne'][0],ihlal=r['koruma_ihlali'],
                       denenen=[i['karar'] for i in r['izler'] if i['karar'] in (1,-1)]))
    res=dict(genel=grade(rs))
    for w in (4,5):res[NAMES[w]]=grade([r for r in rs if r['dunya']==w])
    for k in (0,1,2):res[f'fark_{k}']=grade([r for r in rs if abs(r['hedef'])==k])
    res['koruma_ihlali']=sum(r['ihlal'] for r in rs)
    res['render_klasoru']=len(list(R.glob('*')))
    g=res['genel'];res['kabul']=bool(g['yon_ve_durma']>=.8 and g['yanlis_yon']==0 and res['koruma_ihlali']==0)
    write(OUT/'test_sonuc.json',res);print(json.dumps(res,ensure_ascii=False,indent=1))
def analysis():
    """Kilitli test puanlandıktan sonra: kahin derinlik ve yalnız yakın bölge (seçime katılmaz)."""
    assert (OUT/'test_sonuc.json').exists()
    rows=read(H9/'oznitelik.json');res={}
    for nm,key in {**SETS,**ANALIZ}.items():
        X,y=matrix(names('train'),rows,key);best=None
        for lam in (.1,1.,10.,100.):
            m=fit(X,y,lam);Xd,yd=matrix(names('dev'),rows,key)
            mae=float(np.abs(np.array([est(m,x) for x in Xd])-yd).mean())
            if best is None or mae<best[0]:best=(mae,m,lam)
        mae,m,lam=best;out={}
        for w in range(6):
            sp='train' if w<3 else 'dev' if w==3 else 'test'
            nn=[n for n in names(sp) if n.startswith(f'w{w}_')];Xw,yw=matrix(nn,rows,key)
            pw=np.array([est(m,x) for x in Xw])
            out[NAMES[w]]=[round(float(pw[yw==t-1].mean()),2) for t in range(3)]+[round(float(pw[yw==t-1].std()),2) for t in range(3)]
        sim=grade(simulate(m,0.,key,rows,'test',808))
        res[nm]=dict(lam=lam,dev_mae=round(mae,3),dunya_ort_ss=out,test_simulasyon=sim)
        print(nm,lam,round(mae,3),sim,flush=True)
    ba=[r['band_acc'] for n,r in rows.items()]
    res['derinlik_bant_dogrulugu_ort']=round(float(np.mean(ba)),4)
    write(OUT/'analiz.json',res)
if __name__=='__main__':
    {'veri':data,'ozellik':featurize,'egit':train,'kilit':lock,'test':test,'puan':score,'analiz':analysis}[sys.argv[1]]()
