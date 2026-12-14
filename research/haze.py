"""H10 · sis çizgileri (haze-lines) ile atmosfer rengi kestirimi. Eğitimsiz, paletten bağımsız.
Doğrusal renkte C = (1-f)·P + f·A. Derinlikle uzaklaşan yüzey pikselleri P'den A'ya giden doğru üzerinde.
Karo başına baskın renk doğrusu (PCA) bulunur; A(g) eğrisi üzerinde doğrulara olan dayanıklı uzaklığı en küçük g aranır.
Test dünyaları (6,7) bu betikte açılmaz."""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent
BLUE=np.array([.16,.223,.31]);AMBER=np.array([.73,.55,.34])
GS=np.linspace(-1.6,1.6,161)
def A(g):return BLUE+(AMBER-BLUE)*(.5+.5*np.asarray(g))[...,None]
def lin(a):return a   # karışım sRGB uzayında (doğrulandı: artık 6,6e-5 vs 6,3e-3)
def lines(path,tile=12,size=(480,300)):
    with Image.open(path) as im:a=np.asarray(im.convert('RGB').resize(size,Image.Resampling.BOX),dtype='f8')/255.
    s=a.sum(2);ok=(s>.06)&~((a[...,0]>.9)&(a[...,1]>.7))&(a.max(2)<.98)
    L=lin(a);H,W=size[1]//tile,size[0]//tile;out=[]
    for i in range(H):
        for j in range(W):
            m=ok[i*tile:(i+1)*tile,j*tile:(j+1)*tile]
            if m.sum()<tile*tile*.8:continue
            x=L[i*tile:(i+1)*tile,j*tile:(j+1)*tile][m]
            mu=x.mean(0);c=np.cov((x-mu).T)
            ev,evec=np.linalg.eigh(c)
            if ev[2]<1e-6 or ev[1]/ev[2]>.08:continue   # tek baskın doğrultu yoksa atla
            out.append((mu,evec[:,2],ev[2]))
    return out
def score(ls,trim=.5):
    if len(ls)<5:return None
    mu=np.array([l[0] for l in ls]);d=np.array([l[1] for l in ls])
    Ag=A(GS)                                   # (G,3)
    v=Ag[:,None,:]-mu[None]                    # (G,N,3)
    proj=(v*d[None]).sum(2,keepdims=True)
    dist=np.linalg.norm(v-proj*d[None],axis=2)/np.maximum(np.linalg.norm(v,axis=2),1e-6)   # açısal uzaklık
    k=max(3,int(len(ls)*trim))
    sc=np.sort(dist,axis=1)[:,:k].mean(1)
    return sc
def estimate(path):
    ls=lines(path);sc=score(ls)
    if sc is None:return dict(g=None,n=len(ls))
    i=int(np.argmin(sc));srt=np.sort(sc)
    return dict(g=float(GS[i]),n=len(ls),keskinlik=float((np.median(sc)-sc[i])/max(np.median(sc),1e-9)))
if __name__=='__main__':
    meta=json.load(open(D/'veri.json',encoding='utf-8'))
    out={}
    sel=[j for j in meta if j['split']!='test' and int(j['name'].split('_c')[1].split('_')[0])<3]
    for k,j in enumerate(sel):
        out[j['name']]=estimate(D/'frames'/(j['name']+'_img.png'))
        if k%120==0:print(k,len(sel),flush=True)
    json.dump(out,open(D/'sonuc'/'haze.json','w',encoding='utf-8'),indent=0)
    for w in range(6):
        for t in range(3):
            g=[v['g'] for n,v in out.items() if n.startswith(f'w{w}_') and n.endswith(f'_t{t}') and v['g'] is not None]
            print(w,t-1,len(g),round(float(np.mean(g)),3) if g else None,round(float(np.std(g)),3) if g else None)
