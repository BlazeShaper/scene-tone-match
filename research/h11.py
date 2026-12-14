"""Hibrit 11. PLAN.md. python h11.py dino | baslik | ton_oz | ton_cv | kilit | test | puan"""
from pathlib import Path
import sys,json,time,random,itertools
H11=Path(__file__).resolve().parent;S=H11.parent;H10=S/'Hibrit10'
sys.path[:0]=[str(S/'Hibrit9'),str(H10)]
import h9
from h9 import np,Image,read,write,h,palette,global_feats,tiles,H1
NAMES=['Şehir','Köy','Kütüphane','Uzay istasyonu','Orman','Gotik şato','Zindan','Çöl çarşısı','Liman','Karlı geçit','Maden']
OUT=H11/'sonuc';OUT.mkdir(exist_ok=True);DI=H11/'dino';DI.mkdir(exist_ok=True)
TF=H11/'frames_test';R=H11/'render'
def tone_of(n):return int(n.rsplit('_t',1)[1])
def world_of(n):return int(n[1:].split('_')[0])
# ---------------- kayıt
def registry():
    """Havuz: ad -> (klasör, dino kaynağı, satır)."""
    reg={};v=read(H10/'veri.json')
    for sp,src in (('train','h10train'),('dev','h10dev'),('test','h10test')):
        for i,n in enumerate([j['name'] for j in v if j['split']==sp]):reg[n]=dict(dir=str(H10/'frames'),src=src,row=i)
    for i,j in enumerate(read(H10/'veri_jit.json')):reg[j['name']]=dict(dir=str(H10/'frames_jit'),src='jit',row=i)
    return reg
SRC={'h10train':(H10/'dino'/'train.npy',H10/'dino'/'train_pix.npy'),'h10dev':(H10/'dino'/'dev.npy',H10/'dino'/'dev_pix.npy'),
     'h10test':(DI/'h10test.npy',DI/'h10test_pix.npy'),'jit':(DI/'jit.npy',DI/'jit_pix.npy'),'test':(DI/'test.npy',DI/'test_pix.npy')}
_mm={}
def mm(src):
    if src not in _mm:_mm[src]=(np.load(SRC[src][0],mmap_mode='r'),np.load(SRC[src][1],mmap_mode='r'))
    return _mm[src]
def extract_to(src,paths):
    from features import load_model
    from base8 import extract,appearance
    net=load_model('dino','cuda')
    X=np.lib.format.open_memmap(SRC[src][0],mode='w+',shape=(len(paths),1440,1152),dtype='f2');P=[]
    for i in range(0,len(paths),3):
        ims=[Image.open(p).convert('RGB') for p in paths[i:i+3]]
        X[i:i+len(ims)]=extract(ims,net,'cuda');P.append(appearance(ims))
    X.flush();del X;np.save(SRC[src][1],np.concatenate(P).astype('f4'));print(src,len(paths),flush=True)
def dino():
    reg=registry()
    for src in ('h10test','jit'):
        nn=sorted([n for n,r in reg.items() if r['src']==src],key=lambda n:reg[n]['row'])
        extract_to(src,[Path(reg[n]['dir'])/(n+'_img.png') for n in nn])
def soft(path):
    a=np.asarray(Image.open(path).convert('RGB'),dtype='f4')/255.
    c=a.reshape(30,20,48,20,3).mean((1,3)).reshape(-1,3);c[:,2]+=np.maximum(0,1-c.sum(1));return c
def truth(d,n):return np.concatenate([soft(Path(d)/(n+'_class.png')),soft(Path(d)/(n+'_range.png'))],1)
# ---------------- bağlamlı başlık
def torch_mod():
    import torch,torch.nn as nn
    class Head(nn.Module):
        def __init__(s,cin=1167,hd=256,ctx=True):
            super().__init__();s.ctx=ctx
            s.a=nn.Sequential(nn.Conv2d(cin,hd,1),nn.GELU(),nn.Dropout2d(.1))
            if ctx:
                s.b1=nn.Sequential(nn.Conv2d(hd,hd,3,padding=1),nn.GELU())
                s.b2=nn.Sequential(nn.Conv2d(hd,hd,3,padding=2,dilation=2),nn.GELU())
            else:
                s.b1=nn.Sequential(nn.Conv2d(hd,hd,1),nn.GELU())
            s.o=nn.Conv2d(hd,6,1)
        def forward(s,x):
            x=s.a(x);x=x+s.b1(x)
            if s.ctx:x=x+s.b2(x)
            return s.o(x)
    return torch,Head
def batch(items):
    xs=[];ps=[]
    for src,row in items:x,p=mm(src);xs.append(np.asarray(x[row],dtype='f4'));ps.append(np.asarray(p[row],dtype='f4'))
    return np.concatenate([np.stack(xs),np.stack(ps)],2)          # (B,1440,1167)
def stats(items,k=150):
    rng=np.random.default_rng(0);sel=[items[i] for i in rng.choice(len(items),min(k,len(items)),replace=False)]
    a=batch(sel).reshape(-1,1167);return a.mean(0),a.std(0)+1e-3
def to_t(torch,a,mu,sd):
    a=(a-mu)/sd;return torch.from_numpy(a.reshape(-1,30,48,1167).transpose(0,3,1,2).copy()).cuda()
def train_head(items,Y,epochs,ctx,seed=0):
    torch,Head=torch_mod();torch.manual_seed(seed);rng=np.random.default_rng(seed)
    mu,sd=stats(items);m=Head(ctx=ctx).cuda();opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-2)
    steps=epochs*((len(items)+15)//16);sch=torch.optim.lr_scheduler.OneCycleLR(opt,1e-3,total_steps=steps,pct_start=.1)
    Yt=torch.from_numpy(Y.reshape(-1,30,48,6).transpose(0,3,1,2).copy())
    m.train()
    for ep in range(epochs):
        order=rng.permutation(len(items));tot=0
        for i in range(0,len(order),16):
            ix=order[i:i+16];x=to_t(torch,batch([items[j] for j in ix]),mu,sd);y=Yt[ix].cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16):z=m(x).float()
            loss=-(y[:,:3]*torch.log_softmax(z[:,:3],1)).sum(1).mean()-(y[:,3:]*torch.log_softmax(z[:,3:],1)).sum(1).mean()
            opt.zero_grad();loss.backward();opt.step();sch.step();tot+=loss.item()*len(ix)
        print(f'  epoch {ep+1}/{epochs} kayıp {tot/len(items):.4f}',flush=True)
    m.eval();return dict(model=m,mu=mu,sd=sd,ctx=ctx)
def head_predict(hd,items):
    torch,_=torch_mod();out=[]
    with torch.inference_mode():
        for i in range(0,len(items),16):
            z=hd['model'](to_t(torch,batch(items[i:i+16]),hd['mu'],hd['sd'])).float()
            out.append(z.cpu().numpy().transpose(0,2,3,1).reshape(-1,1440,6))
    return np.concatenate(out)
def save_head(hd,path):
    torch,_=torch_mod();torch.save(dict(state=hd['model'].state_dict(),mu=hd['mu'],sd=hd['sd'],ctx=hd['ctx']),path)
def load_head(path):
    torch,Head=torch_mod();d=torch.load(path,weights_only=False);m=Head(ctx=d['ctx']).cuda();m.load_state_dict(d['state']);m.eval()
    return dict(model=m,mu=d['mu'],sd=d['sd'],ctx=d['ctx'])
def ridge_predict(m,items):
    out=[]
    for i in range(0,len(items),20):
        b=batch(items[i:i+20]);out.append(H1.predict(b[:,:,:1152],b[:,:,1152:],m))
    return np.concatenate(out)
def labels(reg,nn):
    cache=H11/'etiket_havuz.npz'
    if cache.exists():
        z=np.load(cache);d=dict(zip(z['names'],z['y']));return np.stack([d[n] for n in nn])
    y=np.stack([truth(reg[n]['dir'],n) for n in reg]).astype('f4');np.savez(cache,names=np.array(list(reg)),y=y)
    return labels(reg,nn)
def baslik():
    reg=registry();allnames=list(reg);Y=labels(reg,allnames);Yd=dict(zip(allnames,Y))
    tr=[n for n in allnames if world_of(n)<=5];va=[n for n in allnames if world_of(n) in (6,7)]
    it=lambda nn:[(reg[n]['src'],reg[n]['row']) for n in nn]
    yv=np.stack([Yd[n] for n in va]);runs=[]
    def rec(name,z):
        r=H1.metrics(z,yv);runs.append(dict(aday=name,nesne_iou=round(r['objects']['mean'],4),derinlik_acc=round(r['depth']['acc'],4),derinlik_iou=round(r['depth']['mean'],4)));print(runs[-1],flush=True)
    for nm,p in (('H8_ridge',S/'Hibrit8'/'depth_object.npz'),('H10_ridge',H10/'sonuc'/'derinlik.npz')):
        z=np.load(p);rec(nm,ridge_predict({k:z[k] for k in z.files},it(va)))
    cands={}
    for ctx in (False,True):
        for ep in (8,):
            hd=train_head(it(tr),np.stack([Yd[n] for n in tr]),ep,ctx);rec(f'conv_ctx{int(ctx)}_ep{ep}',head_predict(hd,it(va)));cands[runs[-1]['aday']]=(ctx,ep)
            del hd
    best=max([r for r in runs if r['aday'] in cands],key=lambda r:r['nesne_iou']+r['derinlik_acc'])
    ctx,ep=cands[best['aday']];print('SECILEN',best,flush=True)
    write(OUT/'baslik_secim.json',dict(secilen=best['aday'],ctx=ctx,epochs=ep,kosular=runs))
    oof={}
    for grp in ((0,1),(2,3),(4,5),(6,7)):
        trn=[n for n in allnames if world_of(n) not in grp];ten=[n for n in allnames if world_of(n) in grp]
        hd=train_head(it(trn),np.stack([Yd[n] for n in trn]),ep,ctx)
        z=head_predict(hd,it(ten));oof.update({n:z[i][:,3:6].argmax(1).astype('i1') for i,n in enumerate(ten)});del hd
        print('OOF grup',grp,flush=True)
    np.savez(OUT/'oof_bant.npz',names=np.array(list(oof)),b=np.stack(list(oof.values())))
    hd=train_head(it(allnames),Y,ep,ctx);save_head(hd,OUT/'baslik_final.pt');print('final başlık kaydedildi')
# ---------------- ton öznitelikleri
EPS=(.02,.005,.001)
def band_e(a,band,e):
    m,v=tiles(a)
    q=np.column_stack([np.log((m[:,0]+e)/(m[:,2]+e)),np.log((m[:,1]+e)/(m[:,2]+e)),np.log((m[:,0]+e)/(m[:,1]+e)),m@np.array([.213,.715,.072],'f')])
    allm=q[v].mean(0) if v.any() else np.zeros(4,'f')
    per=[q[v&(band==b)].mean(0) if (v&(band==b)).sum()>=3 else allm for b in range(3)]
    frac=[float((v&(band==b)).mean()) for b in range(3)]
    return np.concatenate([*per,per[2]-per[0],per[1]-per[0],frac]).astype('f')
def tone_row(path,band):
    a=h9.rgb(path);r={'A':global_feats(a).tolist()}
    for e in EPS:r[f'B{e}']=band_e(a,band,e).tolist()
    return r
def ton_oz():
    reg=registry();z=np.load(OUT/'oof_bant.npz');B=dict(zip(z['names'],z['b']));rows={};t0=time.perf_counter()
    for i,n in enumerate(reg):
        rows[n]=tone_row(Path(reg[n]['dir'])/(n+'_img.png'),B[n])
        if i%500==0:print(i,round(time.perf_counter()-t0),flush=True)
    write(OUT/'ton_oz.json',rows);print('bitti',len(rows))
# ---------------- ton kararı
def fit(X,y,lam):
    mu=X.mean(0);sd=X.std(0)+1e-6;Z=(X-mu)/sd
    w=np.linalg.solve(Z.T@Z+lam*np.eye(Z.shape[1]),Z.T@(y-y.mean()));return dict(mu=mu,sd=sd,w=w,b=np.array(y.mean()))
def est(m,X):return ((np.asarray(X,'f8')-m['mu'])/m['sd'])@m['w']+m['b']
def run_case(ref,E,tc,kind,p1,p2,check=None):
    """E(g)->tahmin. kind 'esik': p1=τ,p2=pay. kind 'karsilastir': p1=δ. Döner son_g, adımlar, durum, ihlal."""
    g=tc;steps=[];ihl=0
    if kind=='esik':
        for _ in range(2):
            d=ref-E(g);a=abs(d)
            if a<p1-p2:break
            s=1 if d>0 else -1
            if a<=p1+p2 or not 0<=g+s<=2:return tc,[],'dur',ihl
            ok=True if check is None else check(g+s)
            if not ok:ihl+=1
            if not ok or abs(ref-E(g+s))>=a:return tc,[],'geri',ihl
            steps.append(s);g+=s
        return g,steps,'bitti',ihl
    cand=[q for q in range(3) if abs(q-tc)<=2]
    dist={q:abs(ref-E(q)) for q in cand};order=sorted(cand,key=lambda q:dist[q]);tgt=order[0]
    if len(order)>1 and dist[order[1]]-dist[order[0]]<p1:
        if tgt!=tc or order[1]!=tc:return tc,[],'dur',ihl
    while g!=tgt:
        s=1 if tgt>g else -1
        ok=True if check is None else check(g+s)
        if not ok:ihl+=1
        if not ok or abs(ref-E(g+s))>=abs(ref-E(g)):return tc,[],'geri',ihl
        steps.append(s);g+=s
    return g,steps,'bitti',ihl
def grade(rs):
    n=len(rs);ok=sum(r['son']==r['hedef'] and r['durum']=='bitti' for r in rs)
    wr=sum(any(np.sign(s)!=np.sign(r['hedef']) for s in r['adim']) for r in rs)
    return dict(n=n,yon_ve_durma=round(ok/max(n,1),4),dogru=ok,yanlis_yon=wr,dur=sum(r['durum']!='bitti' for r in rs))
POSES={w:list(range(10)) for w in range(6)};POSES.update({6:list(range(200,210)),7:list(range(200,210))})
PALS={w:3 for w in range(6)};PALS.update({6:2,7:2})
def cv_cases(w,seed):
    rng=random.Random(seed);out=[]
    for p in POSES[w]:
        c=rng.randrange(PALS[w])
        for tc in range(3):
            for tr in range(3):
                rp=rng.choice([q for q in POSES[w] if q!=p])
                out.append(((w,p,c,tc),f'w{w}_p{rp}_c{c}_t{tr}'))
                out.append(((w,p,c,tc),f'w{w}_p{rp}_c{(c+1+rng.randrange(PALS[w]-1))%PALS[w]}_t{tr}'))
    return out
LAMS=(1,3,10,30,100,300,1000);TAUS=(.4,.5,.6,.65,.7,.8);MGS=(0,.05);DELTAS=(0,.05,.1,.15,.2,.3)
FEATS=lambda e:{f'B{e}':lambda r:r[f'B{e}'],f'AB{e}':lambda r:r['A']+r[f'B{e}']}
def ton_cv():
    rows=read(OUT/'ton_oz.json');res=[]
    for e in EPS:
        for fs,key in FEATS(e).items():
            Fm={n:np.array(key(r),'f8') for n,r in rows.items()}
            for lam in LAMS:
                agg={}
                for w in range(8):
                    tr=[n for n in Fm if world_of(n)!=w];m=fit(np.stack([Fm[n] for n in tr]),np.array([tone_of(n)-1. for n in tr]),lam)
                    te=[n for n in Fm if world_of(n)==w and '_c' in n];P=dict(zip(te,est(m,np.stack([Fm[n] for n in te]))))
                    for (ww,p,c,tc),ref in cv_cases(w,700+w):
                        E=lambda g:P[f'w{ww}_p{p}_c{c}_t{g}'];hd=tone_of(ref)-tc
                        conf=[('esik',t,mg) for t in TAUS for mg in MGS]+[('karsilastir',d,0) for d in DELTAS]
                        for kind,p1,p2 in conf:
                            g,steps,st,_=run_case(P[ref],E,tc,kind,p1,p2)
                            a=agg.setdefault((kind,p1,p2),[0,0,0,{}]);a[0]+=(g-tc==hd and st=='bitti');a[1]+=any(np.sign(s)!=np.sign(hd) for s in steps);a[2]+=1
                            dw=a[3].setdefault(w,[0,0]);dw[0]+=(g-tc==hd and st=='bitti');dw[1]+=1
                for (kind,p1,p2),(ok,wr,n,dw) in agg.items():
                    res.append(dict(oz=fs,lam=lam,karar=kind,p1=p1,p2=p2,acc=round(ok/n,4),yanlis=wr,n=n,dunya={NAMES[k]:round(v[0]/v[1],3) for k,v in dw.items()}))
            print(fs,'bitti',flush=True)
    write(OUT/'ton_cv.json',res)
    for kind in ('esik','karsilastir'):
        z=[r for r in res if r['karar']==kind and r['yanlis']==0]
        b=max(z,key=lambda r:(r['acc'],r['p1'])) if z else None;print(kind,'yanlış 0 en iyi:',b)
    z=[r for r in res if r['yanlis']==0];best=max(z,key=lambda r:(r['acc'],r['p1']))
    write(OUT/'ton_secim.json',best);print('SECILEN',best)
# ---------------- kilit / test / puan
def tjobs():
    out=[]
    for w in (8,9,10):
        for p in range(300,310):
            for c in range(2):
                pal=palette(31000+w*1000+p*10+c)
                for t in range(3):out.append(dict(world=w,pose=p,grade=t-1,palette=pal,name=f'w{w}_p{p}_c{c}_t{t}'))
    return out
def test_cases(mode,seed=2027):
    rng=random.Random(seed);out=[]
    for w in (8,9,10):
        for p in range(300,310):
            c=rng.randrange(2)
            for tc in range(3):
                for tr in range(3):
                    rw=w if mode=='ayni' else rng.choice([x for x in (8,9,10) if x!=w])
                    rp=rng.choice([q for q in range(300,310) if q!=p or rw!=w])
                    out.append(dict(cur=[w,p,c,tc],ref=f'w{rw}_p{rp}_c{rng.randrange(2)}_t{tr}'))
    return out
def kilit():
    assert not (OUT/'kilit.json').exists()
    sel=read(OUT/'ton_secim.json');rows=read(OUT/'ton_oz.json');key=FEATS(float(sel['oz'].lstrip('AB')))[sel['oz']]
    X=np.array([key(r) for r in rows.values()],'f8');y=np.array([tone_of(n)-1. for n in rows])
    np.savez(OUT/'ton_final.npz',**fit(X,y,sel['lam']))
    write(OUT/'test_vakalar.json',dict(ayni=test_cases('ayni'),farkli=test_cases('farkli'),isler=tjobs()))
    fs=[OUT/'ton_final.npz',OUT/'ton_secim.json',OUT/'baslik_final.pt',OUT/'baslik_secim.json',OUT/'test_vakalar.json',H11/'h11.py',H11/'PLAN.md',H11/'world'/'world.gd',H11/'world'/'world.gdshader',H10/'sonuc'/'final_ayni_dunya.npz',H10/'sonuc'/'derinlik.npz',S/'Hibrit8'/'depth_object.npz']
    write(OUT/'kilit.json',dict(zaman=time.strftime('%Y-%m-%d %H:%M:%S'),dosyalar={str(f.relative_to(S)):h(f) for f in fs}));print('kilitlendi')
def godot(folder,js,timeout=900):
    import subprocess
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=True);jf=folder/'jobs.json';jf.write_text(json.dumps(js),encoding='utf-8')
    si=subprocess.STARTUPINFO();si.dwFlags|=subprocess.STARTF_USESHOWWINDOW;si.wShowWindow=subprocess.SW_HIDE
    p=subprocess.run([h9.GODOT,'--path',H11/'world','--position','-32000,-32000','--audio-driver','Dummy','--log-file',folder/'godot.log','--',folder,jf],startupinfo=si,creationflags=subprocess.CREATE_NO_WINDOW,timeout=timeout,capture_output=True,text=True,errors='replace')
    miss=[j['name'] for j in js if not (folder/(j['name']+'_img.png')).exists()]
    if p.returncode or miss:raise RuntimeError((p.stdout[-400:],p.stderr[-600:],miss[:5]))
def test():
    for f,v in read(OUT/'kilit.json')['dosyalar'].items():assert h(S/f)==v,f
    assert not (OUT/'tahmin.json').exists()
    V=read(OUT/'test_vakalar.json');js=V['isler'];godot(TF,js);names=[j['name'] for j in js]
    extract_to('test',[TF/(n+'_img.png') for n in names]);items=[('test',i) for i in range(len(names))]
    # Deney 1: üç başlığın tahminleri (etiketler burada okunmaz)
    hd=load_head(OUT/'baslik_final.pt');zc=head_predict(hd,items)
    z8=np.load(S/'Hibrit8'/'depth_object.npz');z10=np.load(H10/'sonuc'/'derinlik.npz')
    zr8=ridge_predict({k:z8[k] for k in z8.files},items);zr10=ridge_predict({k:z10[k] for k in z10.files},items)
    np.savez(OUT/'d1_tahmin.npz',names=np.array(names),yeni=zc.astype('f4'),h8=zr8.astype('f4'),h10=zr10.astype('f4'))
    bands_new={n:zc[i][:,3:6].argmax(1) for i,n in enumerate(names)};bands_h10={n:zr10[i][:,3:6].argmax(1) for i,n in enumerate(names)}
    sel=read(OUT/'ton_secim.json');e=float(sel['oz'].lstrip('AB'));key=FEATS(e)[sel['oz']]
    z=np.load(OUT/'ton_final.npz');mN={k:z[k] for k in z.files}
    z=np.load(H10/'sonuc'/'final_ayni_dunya.npz');mH={k:z[k] for k in z.files};tauH=float(mH.pop('tau'));mgH=float(mH.pop('margin'))
    meta={j['name']:j for j in js};shots={}
    def shot(w,p,c,g):
        if (w,p,c,g) not in shots:
            j=dict(meta[f'w{w}_p{p}_c{c}_t{g}']);j['name']=f'w{w}_p{p}_c{c}_g{g}';f=R/j['name']
            if not (f/(j['name']+'_img.png')).exists():godot(f,[j],timeout=120)
            shots[w,p,c,g]=f/j['name']
        return shots[w,p,c,g]
    cacheN={};cacheH={}
    def feat_new(n,path):
        if str(path) not in cacheN:cacheN[str(path)]=float(est(mN,np.array(key(tone_row(path,bands_new[n])),'f8')))
        return cacheN[str(path)]
    def feat_h10(n,path):
        if str(path) not in cacheH:cacheH[str(path)]=float(est(mH,np.array(h9.band_feats(h9.rgb(path),bands_h10[n]),'f8')))
        return cacheH[str(path)]
    out={};t0=time.perf_counter()
    for mode in ('ayni','farkli'):
        for sys_,fn,kind,p1,p2 in (('yeni',feat_new,sel['karar'],sel['p1'],sel['p2']),('h10',feat_h10,'esik',tauH,mgH)):
            log=[]
            for cs in V[mode]:
                w,p,c,tc=cs['cur'];s0=shot(w,p,c,tc)
                keep0=np.asarray(Image.open(str(s0)+'_keep.png').convert('L'));cls0=np.asarray(Image.open(str(s0)+'_class.png').convert('RGB'))
                a0=np.asarray(Image.open(str(s0)+'_img.png').convert('RGB'));lit=keep0>127
                def check(g):
                    s=shot(w,p,c,g)
                    return bool((np.asarray(Image.open(str(s)+'_keep.png').convert('L'))==keep0).all() and (np.asarray(Image.open(str(s)+'_class.png').convert('RGB'))==cls0).all() and (np.asarray(Image.open(str(s)+'_img.png').convert('RGB'))[lit]==a0[lit]).all())
                # adayın bantları: aynı kamera, motor geometrisi aynı -> başlangıç karesinin bantları kullanılır
                n0=f'w{w}_p{p}_c{c}_t{tc}'
                E=lambda g:fn(n0,str(shot(w,p,c,g))+'_img.png')
                ref=fn(cs['ref'],TF/(cs['ref']+'_img.png'))
                g,steps,st,ihl=run_case(ref,E,tc,kind,p1,p2,check)
                log.append(dict(sahne=cs['cur'],referans=cs['ref'],ref_tahmin=round(ref,3),son_g=g,adim=steps,durum=st,koruma_ihlali=ihl))
            out[f'{mode}_{sys_}']=log;print(mode,sys_,len(log),flush=True)
    out['saniye']=round(time.perf_counter()-t0,1);out['render']=len(shots)
    write(OUT/'tahmin.json',out)
    write(OUT/'tahmin_kilidi.json',dict(zaman=time.strftime('%Y-%m-%d %H:%M:%S'),tahmin=h(OUT/'tahmin.json'),d1=h(OUT/'d1_tahmin.npz')));print('tahmin kilitlendi')
def puan():
    k=read(OUT/'tahmin_kilidi.json');assert h(OUT/'tahmin.json')==k['tahmin'] and h(OUT/'d1_tahmin.npz')==k['d1']
    z=np.load(OUT/'d1_tahmin.npz');names=list(z['names']);y=np.stack([truth(TF,n) for n in names])   # anahtar burada
    W=np.array([world_of(n) for n in names]);res=dict(deney1={})
    for nm in ('h8','h10','yeni'):
        q={'genel':H1.metrics(z[nm],y)}
        for w in (8,9,10):q[NAMES[w]]=H1.metrics(z[nm][W==w],y[W==w])
        res['deney1'][nm]={k2:dict(nesne_iou=round(v['objects']['mean'],4),derinlik_acc=round(v['depth']['acc'],4),derinlik_iou=round(v['depth']['mean'],4)) for k2,v in q.items()}
    a=res['deney1']['h8']['genel'];b=res['deney1']['yeni']['genel']
    res['deney1']['kabul']=bool(100*(b['nesne_iou']-a['nesne_iou'])>=3 and 100*(b['derinlik_acc']-a['derinlik_acc'])>=3)
    T=read(OUT/'tahmin.json');res['saniye']=T['saniye'];res['render']=T['render']
    for key_ in [k2 for k2 in T if k2.startswith(('ayni','farkli'))]:
        rs=[dict(hedef=tone_of(r['referans'])-r['sahne'][3],son=r['son_g']-r['sahne'][3],adim=r['adim'],durum=r['durum'],dunya=r['sahne'][0],ihlal=r['koruma_ihlali']) for r in T[key_]]
        q=dict(genel=grade(rs));q.update({NAMES[w]:grade([r for r in rs if r['dunya']==w]) for w in (8,9,10)})
        q.update({f'fark_{d}':grade([r for r in rs if abs(r['hedef'])==d]) for d in (0,1,2)})
        q['koruma_ihlali']=sum(r['ihlal'] for r in rs);g=q['genel']
        q['kabul']=bool(g['yon_ve_durma']>=.8 and g['yanlis_yon']==0 and q['koruma_ihlali']==0);res[key_]=q
    write(OUT/'sonuc.json',res);print(json.dumps(res,ensure_ascii=False,indent=1))
if __name__=='__main__':
    {'dino':dino,'baslik':baslik,'ton_oz':ton_oz,'ton_cv':ton_cv,'kilit':kilit,'test':test,'puan':puan}[sys.argv[1]]()
