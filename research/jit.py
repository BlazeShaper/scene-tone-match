"""H10 ek · malzeme bazlı renk çeşitlemesi. Test dünyaları (6,7) kullanılmaz.
python jit.py veri | ozellik"""
import sys,json,time
sys.argv=sys.argv[:2]
from h10 import *
JF=H10/'frames_jit'
def jjobs():
    out=[]
    for w in range(6):
        for p in range(10):
            for v in range(8):
                pal=palette(21000+w*1000+p*20+v);js=50000+w*1000+p*20+v
                for t in range(3):
                    out.append(dict(world=w,pose=p,grade=t-1,palette=pal,jseed=js,jamt=.3,name=f'w{w}_p{p}_j{v}_t{t}',split='jit'))
    return out
def data():
    js=jjobs();godot(JF,js,timeout=1800);write(H10/'veri_jit.json',js);print('jit',len(js))
def feats():
    dep=Depth();rows={};t0=time.perf_counter()
    for i,j in enumerate(read(H10/'veri_jit.json')):
        rows[j['name']]=feat_row(JF/(j['name']+'_img.png'),dep)
        if i%240==0:print(i,round(time.perf_counter()-t0),flush=True)
    write(H10/'oznitelik_jit.json',rows);print('bitti',len(rows),round(time.perf_counter()-t0))
if __name__=='__main__':{'veri':data,'ozellik':feats}[sys.argv[1]]()
