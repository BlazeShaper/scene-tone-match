"""Son seçim (yalnız test dışı 6 dünya, 15 katlı CV). Aynı dünya referans modu: aynı ve farklı palet koşulları birlikte."""
import json,itertools,random,numpy as np,cv2
from cv import fit,pred,sim,tone,PALS,D
cv2.jit=json.load(open(D/'oznitelik_jit.json',encoding='utf-8'))
def same(wa,wb,seed):
    rng=random.Random(seed);out=[]
    for w in (wa,wb):
        for p in range(10):
            c=rng.randrange(min(PALS[w],3))
            for tc in range(3):
                for tr in range(3):
                    rp=rng.choice([q for q in range(10) if q!=p])
                    out.append(((w,p,c,tc),f'w{w}_p{rp}_c{c}_t{tr}'))
                    out.append(((w,p,c,tc),f'w{w}_p{rp}_c{(c+1+rng.randrange(2))%3}_t{tr}'))
    return out
res=[]
for fs,key in {'B':lambda r:r['B'],'ABL':lambda r:r['A']+r['B']+r['L']}.items():
    F={n:np.array(key(r),'f') for n,r in cv2.rows.items()};J={n:np.array(key(r),'f') for n,r in cv2.jit.items()}
    for lam in (1,3,10,30,100,300,1000,3000):
        agg={}
        for wa,wb in itertools.combinations(range(6),2):
            tr=[(F[n],tone(n)) for n in F if int(n[1]) not in (wa,wb)]+[(J[n],tone(n)) for n in J if int(n[1]) not in (wa,wb)]
            m=fit(np.stack([x for x,_ in tr]),np.array([t-1. for _,t in tr]),lam)
            te=[n for n in F if int(n[1]) in (wa,wb)];P=dict(zip(te,pred(m,np.stack([F[n] for n in te]))))
            cs=same(wa,wb,wa*10+wb+500)
            for tau in (.4,.45,.5,.55,.6,.65,.7):
                for mg in (0,.05,.1):
                    ok,wr,n=sim(P,cs,tau,mg);a=agg.setdefault((tau,mg),[0,0,0,0]);a[0]+=ok;a[1]+=wr;a[2]+=n;a[3]+=wr>0
        for (tau,mg),(ok,wr,n,fk) in agg.items():res.append(dict(oz=fs,lam=lam,tau=tau,margin=mg,acc=round(ok/n,4),yanlis=wr,yanlisli_kat=fk,n=n))
R={(r['oz'],r['lam'],r['tau'],r['margin']):r for r in res}
LAMS=(1,3,10,30,100,300,1000,3000);TAUS=(.4,.45,.5,.55,.6,.65,.7)
rob=[]
for (f,l,t,m),r in R.items():
    li,ti=LAMS.index(l),TAUS.index(t)
    nb=[R[(f,LAMS[a],TAUS[b],m)] for a in (li-1,li,li+1) for b in (ti-1,ti,ti+1) if 0<=a<len(LAMS) and 0<=b<len(TAUS)]
    if all(x['yanlis']==0 for x in nb):rob.append(dict(r,komsu_min=min(x['acc'] for x in nb)))
rob.sort(key=lambda r:(-r['acc'],r['margin']))
json.dump(dict(tum=res,saglam=rob),open(D/'sonuc'/'secim.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
print('n vaka',res[0]['n'])
for r in rob[:8]:print(r)
print('sifir yanlis en iyi (komsuluk sartsiz):',max([r for r in res if r['yanlis']==0],key=lambda r:r['acc']))
