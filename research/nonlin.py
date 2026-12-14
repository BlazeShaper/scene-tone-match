"""H10 · doğrusal olmayan ton tahmincileri, yalnız geliştirme (Orman/Gotik şato) ile seçim.
Python 3.13 + scikit-learn. Öznitelik dosyası h10 ozellik çıktısı."""
import json,sys,random,pickle
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
rows=json.load(open(D/'oznitelik.json',encoding='utf-8'))
meta=json.load(open(D/'veri.json',encoding='utf-8'))
def names(sp):return [j['name'] for j in meta if j['split']==sp]
def tone(n):return int(n.split('_t')[1])
KEYS={'AB':lambda r:r['A']+r['B'],'ABL':lambda r:r['A']+r['B']+r['L']}
SPL={'dev':dict(worlds=[4,5],poses=range(10),pals=3)}
def cases(seed):
    s=SPL['dev'];rng=random.Random(seed);out=[]
    for w in s['worlds']:
        for p in s['poses']:
            c=rng.randrange(s['pals'])
            for tc in range(3):
                for tr in range(3):
                    rw=rng.choice([x for x in s['worlds'] if x!=w]);rp=rng.choice(list(s['poses']))
                    out.append(dict(cur=[w,p,c,tc],ref=f'w{rw}_p{rp}_c{rng.randrange(s["pals"])}_t{tr}'))
    return out
CASES=cases(91)+cases(92)
def sim(pred,tau,margin=0.):
    ok=wrong=stop=0
    for cs in CASES:
        w,p,c,tc=cs['cur'];ref=pred[cs['ref']];g=tc;steps=[];st='bitti'
        for _ in range(2):
            d=ref-pred[f'w{w}_p{p}_c{c}_t{g}'];a=abs(d)
            if a<tau-margin:break
            if a<=tau+margin or not 0<=g+(1 if d>0 else -1)<=2:st='dur';break
            s=1 if d>0 else -1;nd=ref-pred[f'w{w}_p{p}_c{c}_t{g+s}']
            if abs(nd)>=abs(d):st='geri';g=tc;steps=[];break
            steps.append(s);g+=s
        hd=tone(cs['ref'])-tc
        ok+=(g-tc==hd and st=='bitti');wrong+=any(np.sign(s)!=np.sign(hd) for s in steps);stop+=st!='bitti'
    return ok/len(CASES),wrong,stop
def models():
    from sklearn.ensemble import HistGradientBoostingRegressor,ExtraTreesRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    out={}
    for lr in (.03,.1):
        for leaf in (15,31):
            out[f'HGB_lr{lr}_l{leaf}']=lambda lr=lr,leaf=leaf:HistGradientBoostingRegressor(learning_rate=lr,max_leaf_nodes=leaf,max_iter=600,l2_regularization=1.,random_state=0)
    out['ET']=lambda:ExtraTreesRegressor(400,min_samples_leaf=3,n_jobs=-1,random_state=0)
    for a in (1e-3,1e-1):
        out[f'MLP_a{a}']=lambda a=a:make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(128,64),alpha=a,max_iter=800,early_stopping=True,random_state=0))
    for g in (.003,.01,.03):
        out[f'KRR_g{g}']=lambda g=g:make_pipeline(StandardScaler(),KernelRidge(alpha=1.,kernel='rbf',gamma=g))
    return out
def main():
    tr=names('train');dv=names('dev');res=[];best=None
    for fs,key in KEYS.items():
        X=np.array([key(rows[n]) for n in tr]);y=np.array([tone(n)-1. for n in tr])
        Xd=np.array([key(rows[n]) for n in dv]);yd=np.array([tone(n)-1. for n in dv])
        for name,mk in models().items():
            m=mk().fit(X,y);pd=m.predict(Xd);pred=dict(zip(dv,pd));mae=float(np.abs(pd-yd).mean())
            for tau in (.3,.4,.5,.6,.7):
                for mg in (0,.05,.1):
                    acc,wr,st=sim(pred,tau,mg);r=dict(oz=fs,model=name,tau=tau,margin=mg,mae=round(mae,4),acc=round(acc,4),yanlis=wr,dur=st);res.append(r)
                    k=(wr==0,acc,-mg)
                    if best is None or k>best[0]:best=(k,r,m)
            print(fs,name,'mae',round(mae,3),'en iyi sifir-yanlis',max([(x['acc'],x['tau'],x['margin']) for x in res if x['oz']==fs and x['model']==name and x['yanlis']==0] or [None]),flush=True)
    json.dump(dict(secilen=best[1],kosular=res),open(D/'sonuc'/'nonlin.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
    pickle.dump(best[2],open(D/'sonuc'/'nonlin.pkl','wb'));print('SECILEN',best[1])
if __name__=='__main__':main()
