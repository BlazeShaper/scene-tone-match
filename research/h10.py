"""Hibrit 10. PLAN.md. python h10.py veri | dino | derinlik | ozellik | egit | kilit | test | puan | analiz"""
from pathlib import Path
import sys,json,time,random,subprocess
H10=Path(__file__).resolve().parent
sys.path.insert(0,str(H10.parent/'Hibrit9'))
import h9
from h9 import np,Image,read,write,NAMES,h,palette,rgb,tiles,global_feats,band_feats,oracle_band,fit,est,decide,loop,tone_of,grade,H1,H8
NAMES=NAMES+['Zindan','Çöl çarşısı']
F=H10/'frames';R=H10/'render';OUT=H10/'sonuc';OUT.mkdir(exist_ok=True);FE=H10/'dino'
SPLITS={'train':dict(worlds=[0,1,2,3],poses=range(10),pals=12,seed=11000,step=20),
        'dev':dict(worlds=[4,5],poses=range(10),pals=3,seed=12000),
        'test':dict(worlds=[6,7],poses=range(200,210),pals=2,seed=13000)}
def jobs(split):
    s=SPLITS[split];out=[]
    for w in s['worlds']:
        for p in s['poses']:
            for c in range(s['pals']):
                pal=palette(s['seed']+w*1000+p*s.get('step',10)+c)
                for t in range(3):out.append(dict(world=w,pose=p,grade=t-1,palette=pal,name=f'w{w}_p{p}_c{c}_t{t}',split=split))
    return out
def godot(folder,js,timeout=900):
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=True)
    jf=folder/'jobs.json';jf.write_text(json.dumps(js),encoding='utf-8')
    si=subprocess.STARTUPINFO();si.dwFlags|=subprocess.STARTF_USESHOWWINDOW;si.wShowWindow=subprocess.SW_HIDE
    cmd=[h9.GODOT,'--path',H10/'world','--position','-32000,-32000','--audio-driver','Dummy','--log-file',folder/'godot.log','--',folder,jf]
    p=subprocess.run(cmd,startupinfo=si,creationflags=subprocess.CREATE_NO_WINDOW,timeout=timeout,capture_output=True,text=True,errors='replace')
    miss=[j['name'] for j in js if not (folder/(j['name']+'_img.png')).exists()]
    if p.returncode or miss:raise RuntimeError((p.stdout[-500:],p.stderr[-800:],miss[:5]))
def names(split):return [j['name'] for j in read(H10/'veri.json') if j['split']==split]
def data():
    allj=[]
    for s in SPLITS:js=jobs(s);godot(F,js);allj+=js;print(s,len(js),flush=True)
    write(H10/'veri.json',allj)
# ---------- derinlik başlığı
def dino():
    """Eğitim ve geliştirme karelerinin DINOv2 öznitelikleri (test hariç)."""
    from features import load_model
    from base8 import extract,appearance
    net=load_model('dino','cuda');FE.mkdir(exist_ok=True)
    for sp in sys.argv[2:] or ('train','dev'):
        nn=names(sp);X=np.lib.format.open_memmap(FE/f'{sp}.npy',mode='w+',shape=(len(nn),1440,1152),dtype='f2');P=[]
        for i in range(0,len(nn),3):
            ims=[Image.open(F/(n+'_img.png')).convert('RGB') for n in nn[i:i+3]]
            X[i:i+len(ims)]=extract(ims,net,'cuda');P.append(appearance(ims))
        X.flush();del X;np.save(FE/f'{sp}_pix.npy',np.concatenate(P));print(sp,len(nn),flush=True)
def band_truth(nn):
    out=[]
    for n in nn:
        a=np.asarray(Image.open(F/(n+'_range.png')).convert('RGB'),dtype='f')/255.
        c=a.reshape(30,20,48,20,3).mean((1,3)).reshape(-1,3);c[:,2]+=np.maximum(0,1-c.sum(1));out.append(c)
    return np.stack(out)
def class_truth(nn):
    out=[]
    for n in nn:
        a=np.asarray(Image.open(F/(n+'_class.png')).convert('RGB'),dtype='f')/255.
        c=a.reshape(30,20,48,20,3).mean((1,3)).reshape(-1,3);c[:,2]+=np.maximum(0,1-c.sum(1));out.append(c)
    return np.stack(out)
def depth():
    x=np.load(FE/'train.npy',mmap_mode='r');p=np.load(FE/'train_pix.npy');nn=names('train')
    y=np.concatenate([class_truth(nn),band_truth(nn)],2)
    xd=np.load(FE/'dev.npy',mmap_mode='r');pd=np.load(FE/'dev_pix.npy');nd=names('dev')
    yd=np.concatenate([class_truth(nd),band_truth(nd)],2)
    def score(m):
        z=np.concatenate([H1.predict(xd[i:i+20],pd[i:i+20],m) for i in range(0,len(nd),20)])
        return H1.metrics(z,yd)
    z=np.load(H8/'depth_object.npz');m8={k:z[k] for k in z.files}
    r8=score(m8);runs=[dict(aday='H8',bant_acc=r8['depth']['acc'],bant_iou=r8['depth']['mean'],nesne_iou=r8['objects']['mean'])]
    print(runs[-1],flush=True);best=(r8['depth']['acc'],'H8',m8)
    for layer in (2,4):
        for c in (.02,.25):
            m=H1.fit(x,p,y,layer,c);r=score(m)
            runs.append(dict(aday=f'L{layer}_c{c}',bant_acc=r['depth']['acc'],bant_iou=r['depth']['mean'],nesne_iou=r['objects']['mean']));print(runs[-1],flush=True)
            if r['depth']['acc']>best[0]:best=(r['depth']['acc'],runs[-1]['aday'],m)
    np.savez(OUT/'derinlik.npz',**best[2]);write(OUT/'derinlik.json',dict(secilen=best[1],kosular=runs));print('SECILEN',best[1])
class Depth(h9.Depth):
    def __init__(s):
        from features import load_model
        s.net=load_model('dino','cuda');z=np.load(OUT/'derinlik.npz');s.m={k:z[k] for k in z.files}
# ---------- ton öznitelikleri
def quad(b):
    far=np.array(b[8:11]);d=np.array(b[12:15])
    return list(b)+list(far**2)+list(far*d)+[far[0]*far[1]]
SETS={'A':lambda r:r['A'],'B':lambda r:r['B'],'AB':lambda r:r['A']+r['B'],'L':lambda r:r['L'],'BL':lambda r:r['B']+r['L'],'ABL':lambda r:r['A']+r['B']+r['L']}
def lin_feats(a,band):
    m,v=tiles(a)
    q=np.column_stack([m,m[:,0]-m[:,2],m[:,1]-m[:,2],m[:,0]-m[:,1]])
    allm=q[v].mean(0) if v.any() else np.zeros(6,'f')
    per=[q[v&(band==b)].mean(0) if (v&(band==b)).sum()>=3 else allm for b in range(3)]
    return np.concatenate([*per,per[2]-per[0],per[1]-per[0]]).astype('f')
def feat_row(path,dep,rng=None):
    a=rgb(path);b=dep(path)
    return dict(A=global_feats(a).tolist(),B=band_feats(a,b).tolist(),L=lin_feats(a,b).tolist())
def featurize():
    dep=Depth();rows={};t0=time.perf_counter()
    for sp in ('train','dev'):
        for n in names(sp):
            img=F/(n+'_img.png');r=feat_row(img,dep);ob=oracle_band(F/(n+'_range.png'));a=rgb(img)
            r['C']=band_feats(a,ob).tolist();r['CL']=lin_feats(a,ob).tolist();rows[n]=r
    write(H10/'oznitelik.json',rows);print('oznitelik',len(rows),round(time.perf_counter()-t0,1),flush=True)
def cases(split,seed):
    s=SPLITS[split];rng=random.Random(seed);out=[]
    for w in s['worlds']:
        for p in s['poses']:
            c=rng.randrange(s['pals'])
            for tc in range(3):
                for tr in range(3):
                    rw=rng.choice([x for x in s['worlds'] if x!=w] or [w]);rp=rng.choice(list(s['poses']))
                    out.append(dict(cur=[w,p,c,tc],ref=f'w{rw}_p{rp}_c{rng.randrange(s["pals"])}_t{tr}'))
    return out
def simulate(m,margin,key,rows,split,seeds):
    rs=[]
    for sd in seeds:
        for cs in cases(split,sd):
            w,p,c,tc=cs['cur']
            r=loop(m,margin,key(rows[cs['ref']]),lambda g:key(rows[f'w{w}_p{p}_c{c}_t{g}']),tc)
            rs.append(dict(hedef=tone_of(cs['ref'])-tc,son=r['son_g']-tc,adim=r['adim'],durum=r['durum'],dunya=w))
    return rs
def mat(nn,rows,key):return np.array([key(rows[n]) for n in nn],'f'),np.array([tone_of(n)-1. for n in nn],'f')
LAMS=(.1,1,10,100,300,1000,3000,10000,30000);MARGINS=(0,.05,.1,.15);TAUS=(.3,.4,.5,.6,.7,.8)
TAU=[.5]
def decide_tau(d,margin):
    a=abs(d);t=TAU[0]
    if a<t-margin:return 'yok'
    if a<=t+margin:return 'dur'
    return 1 if d>0 else -1
h9.decide=decide_tau
def train():
    rows=read(H10/'oznitelik.json');runs=[];best=None
    for fs,key in SETS.items():
        X,y=mat(names('train'),rows,key);Xd,yd=mat(names('dev'),rows,key)
        for lam in LAMS:
            m=fit(X,y,lam);mae=float(np.abs(np.array([est(m,x) for x in Xd])-yd).mean())
            for tau in TAUS:
              TAU[0]=tau
              for mg in MARGINS:
                g=grade(simulate(m,mg,key,rows,'dev',(91,92)))
                r=dict(oznitelik=fs,lam=lam,tau=tau,margin=mg,dev_mae=round(mae,4),**g);runs.append(r)
                k=(g['yanlis_yon']==0,g['yon_ve_durma'],-mg,-abs(tau-.5))
                if best is None or k>best[0]:best=(k,r,m)
        print(fs,'en iyi şimdiye kadar',best[1],flush=True)
    _,r,m=best;np.savez(OUT/'ton_model.npz',**m,margin=r['margin'],tau=r['tau'])
    write(OUT/'egitim.json',dict(secilen=r,kosular=runs));print('SECILEN',r)
def lock():
    assert not (OUT/'kilit.json').exists()
    fs=[OUT/'ton_model.npz',OUT/'egitim.json',OUT/'derinlik.npz',H10/'h10.py',H10.parent/'Hibrit9'/'h9.py',H10/'PLAN.md',H10/'world'/'world.gd',H10/'world'/'world.gdshader']
    write(OUT/'kilit.json',dict(zaman=time.strftime('%Y-%m-%d %H:%M:%S'),dosyalar={str(f.relative_to(H10.parent)):h(f) for f in fs}));print('kilitlendi')
def test():
    for f,v in read(OUT/'kilit.json')['dosyalar'].items():assert h(H10.parent/f)==v,f
    assert not (OUT/'tahmin.json').exists()
    z=np.load(OUT/'ton_model.npz');m={k:z[k] for k in z.files};margin=float(m.pop('margin'));TAU[0]=float(m.pop('tau'))
    key=SETS[read(OUT/'egitim.json')['secilen']['oznitelik']]
    dep=Depth();meta={j['name']:j for j in read(H10/'veri.json')};cache={}
    def shot(w,p,c,g):
        k=(w,p,c,g)
        if k not in cache:
            j=dict(meta[f'w{w}_p{p}_c{c}_t{g}']);j['name']=f'w{w}_p{p}_c{c}_g{g}';f=R/j['name']
            if not (f/(j['name']+'_img.png')).exists():godot(f,[j],timeout=120)
            cache[k]=f/j['name']
        return cache[k]
    xs={};log=[];t0=time.perf_counter()
    def x_of(path):
        if str(path) not in xs:xs[str(path)]=key(feat_row(path,dep))
        return xs[str(path)]
    for cs in cases('test',808):
        w,p,c,tc=cs['cur'];start=shot(w,p,c,tc)
        keep0=np.asarray(Image.open(str(start)+'_keep.png').convert('L'));cls0=np.asarray(Image.open(str(start)+'_class.png').convert('RGB'))
        a0=np.asarray(Image.open(str(start)+'_img.png').convert('RGB'));lit=keep0>127
        def check(g):
            s=shot(w,p,c,g);keep=np.asarray(Image.open(str(s)+'_keep.png').convert('L'));cls=np.asarray(Image.open(str(s)+'_class.png').convert('RGB'))
            img=np.asarray(Image.open(str(s)+'_img.png').convert('RGB'))
            return bool((keep==keep0).all() and (cls==cls0).all() and (img[lit]==a0[lit]).all())
        r=loop(m,margin,x_of(F/(cs['ref']+'_img.png')),lambda g:x_of(str(shot(w,p,c,g))+'_img.png'),tc,check)
        r.update(sahne=cs['cur'],referans=cs['ref'],baslangic_g=tc);log.append(r)
    write(OUT/'tahmin.json',dict(saniye=round(time.perf_counter()-t0,1),kayit=log))
    write(OUT/'tahmin_kilidi.json',dict(zaman=time.strftime('%Y-%m-%d %H:%M:%S'),sha=h(OUT/'tahmin.json')));print('tahmin kilitlendi',len(log))
def score():
    assert h(OUT/'tahmin.json')==read(OUT/'tahmin_kilidi.json')['sha'];rs=[]
    for r in read(OUT/'tahmin.json')['kayit']:
        tc=r['baslangic_g'];rs.append(dict(hedef=tone_of(r['referans'])-tc,son=r['son_g']-tc,adim=r['adim'],durum=r['durum'],dunya=r['sahne'][0],ihlal=r['koruma_ihlali']))
    res=dict(genel=grade(rs))
    for w in (6,7):res[NAMES[w]]=grade([r for r in rs if r['dunya']==w])
    for k in (0,1,2):res[f'fark_{k}']=grade([r for r in rs if abs(r['hedef'])==k])
    res['koruma_ihlali']=sum(r['ihlal'] for r in rs);g=res['genel']
    res['kabul']=bool(g['yon_ve_durma']>=.8 and g['yanlis_yon']==0 and res['koruma_ihlali']==0)
    write(OUT/'test_sonuc.json',res);print(json.dumps(res,ensure_ascii=False,indent=1))
if __name__=='__main__':
    {'veri':data,'dino':dino,'derinlik':depth,'ozellik':featurize,'egit':train,'kilit':lock,'test':test,'puan':score}[sys.argv[1]]()
