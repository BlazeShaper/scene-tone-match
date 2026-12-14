"""H10 · çeşitlemeli eğitimle 15 katlı dünya çifti çapraz doğrulama. Değerlendirme çeşitlemesiz karelerde."""
import json,itertools,sys
import numpy as np
from cv import D,rows,KEYS,fit,pred,cases,sim,tone
jit=json.load(open(D/'oznitelik_jit.json',encoding='utf-8'))
for r in list(rows.values())+list(jit.values()):pass
KEYS=dict(KEYS);KEYS['L']=lambda r:r['L'];KEYS['BL']=lambda r:r['B']+r['L']
LAMS=(1,10,100,300,1000,3000,10000,30000);TAUS=(.4,.45,.5,.55,.6,.65,.7,.75,.8);MGS=(0,.05,.1)
def run(use_jit,use_orig=True,keys=KEYS):
    res={};folds=list(itertools.combinations(range(6),2))
    for fs,key in keys.items():
        F={n:np.array(key(r),'f') for n,r in rows.items()};J={n:np.array(key(r),'f') for n,r in jit.items()}
        for lam in LAMS:
            agg={}
            for wa,wb in folds:
                tr=[(F[n],tone(n)) for n in F if use_orig and int(n[1]) not in (wa,wb)]
                if use_jit:tr+=[(J[n],tone(n)) for n in J if int(n[1]) not in (wa,wb)]
                m=fit(np.stack([x for x,_ in tr]),np.array([t-1. for _,t in tr]),lam)
                te=[n for n in F if int(n[1]) in (wa,wb)];P=dict(zip(te,pred(m,np.stack([F[n] for n in te]))))
                cs=cases(wa,wb,wa*10+wb)
                for tau in TAUS:
                    for mg in MGS:
                        ok,wr,n=sim(P,cs,tau,mg);a=agg.setdefault((tau,mg),[0,0,0,0]);a[0]+=ok;a[1]+=wr;a[2]+=n;a[3]+=wr>0
            for (tau,mg),(ok,wr,n,fw) in agg.items():res[(fs,lam,tau,mg)]=dict(oz=fs,lam=lam,tau=tau,margin=mg,acc=round(ok/n,4),yanlis=wr,yanlisli_kat=fw)
        print(fs,'bitti',flush=True)
    return list(res.values())
if __name__=='__main__':
    R=run(True);json.dump(R,open(D/'sonuc'/'cv2.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
    for lim in (0,2,5,10,30):
        z=[r for r in R if r['yanlis']<=lim]
        if z:b=max(z,key=lambda r:r['acc']);print(f'yanlis<={lim}:',b)
