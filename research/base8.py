from pathlib import Path
import os,sys,time,json,hashlib
D=Path(__file__).resolve().parent
H7=D.parent/'Hibrit7'
sys.path.insert(0,str(H7))
from base7 import np,Image,read,write,sha,ROOT,PY
FRAMES=D/'frames'
NAMES=['Şehir','Köy','Kütüphane','Uzay istasyonu','Orman','Gotik şato']
def extract(ims,net,dev):
    import torch
    a=(np.stack([np.asarray(im.resize((672,420),Image.Resampling.BICUBIC)) for im in ims]).astype('f')/255.-np.array([.485,.456,.406],'f'))/np.array([.229,.224,.225],'f')
    with torch.inference_mode():
        layers=net(pixel_values=torch.from_numpy(a).permute(0,3,1,2).contiguous().to(dev),output_hidden_states=True).hidden_states
        return torch.cat([layers[i][:,1:] for i in (5,9,12)],dim=2).cpu().numpy()
def appearance(ims):
    data=[]
    for im in ims:
        a=np.asarray(im.resize((960,600),Image.Resampling.LANCZOS),dtype='f')/255.
        tiles=a.reshape(30,20,48,20,3)
        mean=tiles.mean((1,3));std=np.sqrt(np.maximum(0,(tiles**2).mean((1,3))-mean**2))
        y,x=np.mgrid[-1:1:30j,-1:1:48j].astype('f')
        g=mean@np.array([.213,.715,.072],'f')
        dx,dy=np.gradient(g)
        data.append(np.dstack([mean,std,y,x,np.abs(x),x**2,y**2,x*y,abs(dx),abs(dy),g]).reshape(1440,-1))
    return np.stack(data)
def opening(p):
    from PIL import ImageOps
    with Image.open(p) as im:return ImageOps.exif_transpose(im).convert('RGB')
def inventory():
    import random
    bank=D/'bank';bank.mkdir(exist_ok=True)
    assert len(list(FRAMES.glob('*.png')))==360
    for split,worlds in [('train',range(3)),('dev',[3]),('hold',[4,5])]:
        entries={}
        for w in worlds:
            for pose in range(10):
                for tone in range(3):
                    prefix=f'w{w}_{pose:02}_'
                    p=FRAMES/(prefix+str(tone)+'.png')
                    key=sha(p)
                    assert key not in entries
                    entries[key]=[w,pose,tone]
        keys=list(entries)
        random.Random(808).shuffle(keys)
        write(bank/(split+'.json'),keys)
        write(bank/(split+'_key.json'),entries)
    write(bank/'index.json',{sha(p):p.name for p in FRAMES.glob('*.png') if p.stem[-1].isdigit()})
    write(bank/'sources.json',{p.name:sha(p) for p in FRAMES.glob('*.png')})
def featurize():
    from features import load_model,torch
    bank=D/'bank'
    model=load_model('dino','cuda')
    table=read(bank/'index.json')
    log={}
    for split in ('train','dev','hold'):
        start=time.perf_counter()
        ids=read(bank/(split+'.json'))
        dest=np.lib.format.open_memmap(bank/(split+'.npy'),mode='w+',shape=(len(ids),1440,1152),dtype='f2')
        ci=[]
        for i in range(0,len(ids),3):
            batch=[opening(FRAMES/table[k]) for k in ids[i:i+3]]
            dest[i:i+len(batch)]=extract(batch,model,'cuda')
            ci.append(appearance(batch))
        dest.flush()
        del dest
        np.save(bank/(split+'_pixels.npy'),np.concatenate(ci))
        log[split]=dict(n=len(ids),seconds=round(time.perf_counter()-start,3),torch_peak_mib=torch.cuda.max_memory_allocated()//1048576)
        write(bank/'cost.json',log)
        print(split,log[split],flush=True)
if __name__=='__main__':
    if 'index' in sys.argv:inventory()
    else:featurize()
