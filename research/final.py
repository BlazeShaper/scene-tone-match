"""H10 final: kilit | test | puan. PLAN.md Ek 2."""
import sys,json,time,random
cmd=sys.argv[1];sys.argv=sys.argv[:1]
from h10 import H10,F,R,OUT,NAMES,np,Image,read,write,h,godot,Depth,feat_row,tone_of,grade
MODES={'ayni_dunya':dict(lam=3,tau=.65,margin=0.),'farkli_dunya':dict(lam=10000,tau=.8,margin=.05)}
def fitall(lam):
    rows=read(H10/'oznitelik.json');jit=read(H10/'oznitelik_jit.json')
    X=np.array([r['B'] for r in list(rows.values())+list(jit.values())],'f8')
    y=np.array([tone_of(n)-1. for n in list(rows)+list(jit)])
    mu=X.mean(0);sd=X.std(0)+1e-6;Z=(X-mu)/sd
    w=np.linalg.solve(Z.T@Z+lam*np.eye(Z.shape[1]),Z.T@(y-y.mean()))
    return dict(mu=mu,sd=sd,w=w,b=np.array(y.mean()))
def est(m,x):return float(((np.asarray(x)-m['mu'])/m['sd'])@m['w']+m['b'])
def cases(mode,seed=2026):
    rng=random.Random(seed);out=[]
    for w in (6,7):
        for p in range(200,210):
            c=rng.randrange(2)
            for tc in range(3):
                for tr in range(3):
                    rw=w if mode=='ayni_dunya' else 13-w
                    rp=rng.choice([q for q in range(200,210) if q!=p or rw!=w])
                    out.append(dict(cur=[w,p,c,tc],ref=f'w{rw}_p{rp}_c{rng.randrange(2)}_t{tr}'))
    return out
def lock():
    assert not (OUT/'final_kilit.json').exists()
    for k,v in MODES.items():np.savez(OUT/f'final_{k}.npz',**fitall(v['lam']),tau=v['tau'],margin=v['margin'])
    write(OUT/'final_vakalar.json',{k:cases(k) for k in MODES})
    fs=[OUT/'final_ayni_dunya.npz',OUT/'final_farkli_dunya.npz',OUT/'final_vakalar.json',OUT/'derinlik.npz',H10/'final.py',H10/'h10.py',H10/'PLAN.md',H10/'world'/'world.gd',H10/'world'/'world.gdshader']
    write(OUT/'final_kilit.json',dict(zaman=time.strftime('%Y-%m-%d %H:%M:%S'),dosyalar={f.name:h(f) for f in fs}));print('kilitlendi')
def test():
    k=read(OUT/'final_kilit.json')['dosyalar']
    for f in [OUT/'final_ayni_dunya.npz',OUT/'final_farkli_dunya.npz',OUT/'final_vakalar.json',OUT/'derinlik.npz',H10/'final.py',H10/'world'/'world.gd']:assert h(f)==k[f.name],f
    assert not (OUT/'final_tahmin.json').exists()
    dep=Depth();meta={j['name']:j for j in read(H10/'veri.json')};shots={};X={}
    def shot(w,p,c,g):
        if (w,p,c,g) not in shots:
            j=dict(meta[f'w{w}_p{p}_c{c}_t{g}']);j['name']=f'w{w}_p{p}_c{c}_g{g}';f=R/j['name']
            if not (f/(j['name']+'_img.png')).exists():godot(f,[j],timeout=120)
            shots[w,p,c,g]=f/j['name']
        return shots[w,p,c,g]
    def x(path):
        if str(path) not in X:X[str(path)]=feat_row(path,dep)['B']
        return X[str(path)]
    out={};vk=read(OUT/'final_vakalar.json');t0=time.perf_counter()
    for mode in MODES:
        z=np.load(OUT/f'final_{mode}.npz');m={q:z[q] for q in z.files};tau=float(m.pop('tau'));mg=float(m.pop('margin'));log=[]
        for cs in vk[mode]:
            w,p,c,tc=cs['cur'];s0=shot(w,p,c,tc)
            keep0=np.asarray(Image.open(str(s0)+'_keep.png').convert('L'));cls0=np.asarray(Image.open(str(s0)+'_class.png').convert('RGB'))
            a0=np.asarray(Image.open(str(s0)+'_img.png').convert('RGB'));lit=keep0>127
            ref=est(m,x(F/(cs['ref']+'_img.png')));g=tc;steps=[];st='bitti';ihl=0;iz=[]
            for _ in range(2):
                cur=est(m,x(str(shot(w,p,c,g))+'_img.png'));d=ref-cur;a=abs(d);iz.append([g,round(cur,3),round(d,3)])
                if a<tau-mg:break
                sgn=1 if d>0 else -1
                if a<=tau+mg or not 0<=g+sgn<=2:st='dur';break
                s=shot(w,p,c,g+sgn)
                okk=bool((np.asarray(Image.open(str(s)+'_keep.png').convert('L'))==keep0).all() and (np.asarray(Image.open(str(s)+'_class.png').convert('RGB'))==cls0).all() and (np.asarray(Image.open(str(s)+'_img.png').convert('RGB'))[lit]==a0[lit]).all())
                nd=ref-est(m,x(str(s)+'_img.png'))
                if not okk:ihl+=1
                if not okk or abs(nd)>=a:st='geri';g=tc;steps=[];break
                steps.append(sgn);g+=sgn
            log.append(dict(sahne=cs['cur'],referans=cs['ref'],ref_tahmin=round(ref,3),son_g=g,adim=steps,durum=st,koruma_ihlali=ihl,iz=iz))
        out[mode]=log;print(mode,len(log),flush=True)
    out['saniye']=round(time.perf_counter()-t0,1);out['render']=len(shots)
    write(OUT/'final_tahmin.json',out);write(OUT/'final_tahmin_kilidi.json',dict(zaman=time.strftime('%Y-%m-%d %H:%M:%S'),sha=h(OUT/'final_tahmin.json')))
    print('tahmin kilitlendi')
def score():
    assert h(OUT/'final_tahmin.json')==read(OUT/'final_tahmin_kilidi.json')['sha']
    T=read(OUT/'final_tahmin.json');res=dict(saniye=T['saniye'],render=T['render'])
    for mode in MODES:
        rs=[dict(hedef=tone_of(r['referans'])-r['sahne'][3],son=r['son_g']-r['sahne'][3],adim=r['adim'],durum=r['durum'],dunya=r['sahne'][0],ihlal=r['koruma_ihlali']) for r in T[mode]]
        q=dict(genel=grade(rs));q.update({NAMES[w]:grade([r for r in rs if r['dunya']==w]) for w in (6,7)})
        q.update({f'fark_{k}':grade([r for r in rs if abs(r['hedef'])==k]) for k in (0,1,2)})
        q['koruma_ihlali']=sum(r['ihlal'] for r in rs);g=q['genel']
        q['kabul']=bool(g['yon_ve_durma']>=.8 and g['yanlis_yon']==0 and q['koruma_ihlali']==0);res[mode]=q
    write(OUT/'final_sonuc.json',res);print(json.dumps(res,ensure_ascii=False,indent=1))
{'kilit':lock,'test':test,'puan':score}[cmd]()
