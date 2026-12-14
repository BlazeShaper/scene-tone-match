"""H10 · dünya çifti dışarıda bırakmalı çapraz doğrulama (test dünyaları 6/7 hiç kullanılmaz).
6 dünya, 15 çift: 4 dünyada eğit, dışarıdaki iki dünyanın çapraz vakalarında karar döngüsünü simüle et."""
import json,random,itertools
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
rows=json.load(open(D/'oznitelik.json',encoding='utf-8'))
meta=json.load(open(D/'veri.json',encoding='utf-8'))
PALS={0:12,1:12,2:12,3:12,4:3,5:3}
NM={j['name']:j for j in meta if j['split']!='test'}
def tone(n):return int(n.split('_t')[1])
KEYS={'AB':lambda r:r['A']+r['B'],'ABL':lambda r:r['A']+r['B']+r['L'],'B':lambda r:r['B']}
def fit(X,y,lam):
    mu=X.mean(0);sd=X.std(0)+1e-6;Z=(X-mu)/sd
    w=np.linalg.solve(Z.T@Z+lam*np.eye(Z.shape[1]),Z.T@(y-y.mean()))
    return mu,sd,w,y.mean()
def pred(m,X):mu,sd,w,b=m;return ((X-mu)/sd)@w+b
def cases(wa,wb,seed):
    rng=random.Random(seed);out=[]
    for w,o in ((wa,wb),(wb,wa)):
        for p in range(10):
            c=rng.randrange(min(PALS[w],3))
            for tc in range(3):
                for tr in range(3):
                    out.append(((w,p,c,tc),f'w{o}_p{rng.randrange(10)}_c{rng.randrange(min(PALS[o],3))}_t{tr}'))
    return out
def sim(P,cs,tau,mg):
    ok=wrong=0
    for (w,p,c,tc),ref in cs:
        r=P[ref];g=tc;steps=[];st='bitti'
        for _ in range(2):
            d=r-P[f'w{w}_p{p}_c{c}_t{g}'];a=abs(d)
            if a<tau-mg:break
            s=1 if d>0 else -1
            if a<=tau+mg or not 0<=g+s<=2:st='dur';break
            if abs(r-P[f'w{w}_p{p}_c{c}_t{g+s}'])>=a:st='geri';g=tc;steps=[];break
            steps.append(s);g+=s
        hd=tone(ref)-tc;ok+=(g-tc==hd and st=='bitti');wrong+=any(np.sign(s)!=np.sign(hd) for s in steps)
    return ok,wrong,len(cs)
LAMS=(.1,.3,1,3,10,30,100,300,1000,3000,10000);TAUS=(.4,.45,.5,.55,.6,.65,.7,.75,.8);MGS=(0,.05,.1)
def main():
    worlds=range(6);folds=list(itertools.combinations(worlds,2));res={}
    for fs,key in KEYS.items():
        F={n:np.array(key(r),'f') for n,r in rows.items()}
        for lam in LAMS:
            agg={}
            for wa,wb in folds:
                tr=[n for n in F if int(n[1]) not in (wa,wb)];te=[n for n in F if int(n[1]) in (wa,wb)]
                m=fit(np.stack([F[n] for n in tr]),np.array([tone(n)-1. for n in tr]),lam)
                P=dict(zip(te,pred(m,np.stack([F[n] for n in te]))))
                cs=cases(wa,wb,wa*10+wb)
                for tau in TAUS:
                    for mg in MGS:
                        ok,wr,n=sim(P,cs,tau,mg);a=agg.setdefault((tau,mg),[0,0,0,0])
                        a[0]+=ok;a[1]+=wr;a[2]+=n;a[3]+=(wr>0)
            for (tau,mg),(ok,wr,n,fw) in agg.items():res[(fs,lam,tau,mg)]=dict(oz=fs,lam=lam,tau=tau,margin=mg,acc=round(ok/n,4),yanlis=wr,yanlisli_kat=fw,n=n)
        print(fs,'bitti',flush=True)
    R=list(res.values())
    R.sort(key=lambda r:(r['yanlis'],-r['acc']))
    json.dump(R,open(D/'sonuc'/'cv.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
    print('En az yanlış, sonra en yüksek doğruluk:')
    for r in R[:12]:print(r)
    print('Yanlış <= 2 arasında en yüksek doğruluk:')
    for r in sorted([r for r in R if r['yanlis']<=2],key=lambda r:-r['acc'])[:8]:print(r)
if __name__=='__main__':main()
