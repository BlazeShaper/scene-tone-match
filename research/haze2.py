"""Sis düzlemleri: karo pikselleri orijin ve A'dan geçen düzlemde (C = s·X·(1-f) + f·A, sRGB'de).
Karo başına orijinden geçen düzlemin normali; A(g) bu normallere en dik olan g. Eğitimsiz. Test dünyaları açılmaz."""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from haze import A,GS,D
def normals(path,tile=10,size=(480,300)):
    with Image.open(path) as im:a=np.asarray(im.convert('RGB').resize(size,Image.Resampling.BOX),dtype='f8')/255.
    ok=(a.sum(2)>.06)&~((a[...,0]>.9)&(a[...,1]>.7))&(a.max(2)<.98)
    H,W=size[1]//tile,size[0]//tile;out=[]
    for i in range(H):
        for j in range(W):
            m=ok[i*tile:(i+1)*tile,j*tile:(j+1)*tile]
            if m.sum()<tile*tile*.8:continue
            x=a[i*tile:(i+1)*tile,j*tile:(j+1)*tile][m]
            M=x.T@x/len(x);ev,evec=np.linalg.eigh(M)
            # rank-2 yapı: ikinci özdeğer anlamlı, üçüncü küçük
            if ev[1]<1e-5*ev[2] or ev[0]>.15*ev[1]:continue
            out.append((evec[:,0],ev[1]/ev[2]))
    return out
def estimate(path,trim=.6,pw=.5):
    ns=normals(path)
    if len(ns)<5:return dict(g=None,n=len(ns))
    n=np.array([v for v,_ in ns]);w=np.array([q for _,q in ns])**pw
    Ah=A(GS);Ah=Ah/np.linalg.norm(Ah,axis=1,keepdims=True)
    dev=np.abs(Ah@n.T)                    # (G,N)
    k=max(3,int(len(ns)*trim));idx=np.argsort(dev,axis=1)[:,:k]
    sc=np.take_along_axis(dev*w[None],idx,1).sum(1)/np.take_along_axis(np.broadcast_to(w,dev.shape),idx,1).sum(1)
    i=int(np.argmin(sc));return dict(g=float(GS[i]),n=len(ns),sc=float(sc[i]))
if __name__=='__main__':
    meta=json.load(open(D/'veri.json',encoding='utf-8'))
    sel=[j for j in meta if j['split']!='test' and int(j['name'].split('_c')[1].split('_')[0])<3]
    out={j['name']:estimate(D/'frames'/(j['name']+'_img.png')) for j in sel}
    json.dump(out,open(D/'sonuc'/'haze2.json','w',encoding='utf-8'),indent=0)
    for w in range(6):
        print(w,' '.join(f"{np.mean(g):+.2f}±{np.std(g):.2f}" for g in [[v['g'] for nm,v in out.items() if nm.startswith(f'w{w}_') and nm.endswith(f'_t{t}') and v['g'] is not None] for t in range(3)]))
