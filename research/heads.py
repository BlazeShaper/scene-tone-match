from base8 import *
B=D/'bank'
def truth(split):
    key=read(B/(split+'_key.json'))
    ids=read(B/(split+'.json'))
    g=[key[k] for k in ids]
    cache={}
    def mask(w,p,axis):
        if (w,p,axis) not in cache:
            a=np.asarray(opening(FRAMES/f'w{w}_{p:02}_{axis}.png'),dtype='f')/255.
            c=a.reshape(30,20,48,20,3).mean((1,3)).reshape(-1,3)
            c[:,2]+=np.maximum(0,1-c.sum(1))
            cache[w,p,axis]=c
        return cache[w,p,axis]
    y=np.stack([np.column_stack([mask(w,p,k) for k in ['class','range']]) for w,p,t in g])
    return y,np.array(g)
def data(s):
    return np.load(B/(s+'.npy'),mmap_mode='r'),np.load(B/(s+'_pixels.npy'))
def design(x,p,layer):
    base=np.concatenate([p,p[:,:,:3]-p[:,:,:3].mean(1,keepdims=True)],2)
    if layer==0:return base
    a=x.astype('f')
    if layer==1:a=a[:,:,768:]
    elif layer==2:a=a[:,:,384:768]
    a=a.reshape(*a.shape[:2],-1,384)
    a=a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-5)
    a=a.reshape(*a.shape[:2],-1)
    if layer==4:a=a-a.mean(1,keepdims=True)
    return np.concatenate([a,base],2)
def fit(x,p,y,layer,c):
    from numpy.linalg import solve
    rng=np.random.default_rng(88)
    ix=rng.integers(0,1440,size=(len(x),370))
    i=np.arange(len(x))[:,None]
    z=design(x[i,ix],p[i,ix],layer)
    z=z.reshape(-1,z.shape[-1])
    target=y[i,ix].reshape(-1,6)
    mu=z.mean(0);scale=1/np.maximum(z.std(0),.001)
    if layer:scale[:-18]/=np.sqrt((len(scale)-18)/60)
    v=(z-mu)*scale
    a=v.T@v/len(v)
    a.flat[::a.shape[0]+1]+=c
    bias=target.mean(0)
    coef=solve(a,v.T@(target-bias)/len(v))
    return dict(layer=layer,c=c,mu=mu,scale=scale,coef=coef,bias=bias)
def predict(x,p,m):
    z=design(x,p,int(m['layer']))
    return ((z-m['mu'])*m['scale'])@m['coef']+m['bias']
def metrics(z,y):
    def part(pos):
        cls=z[:,:,pos:pos+3].argmax(2)
        ref=y[:,:,pos:pos+3].argmax(2)
        matrix=np.bincount((ref*3+cls).ravel(),minlength=9).reshape(3,3)
        iou=matrix.diagonal()/np.maximum(1,matrix.sum(0)+matrix.sum(1)-matrix.diagonal())
        return dict(iou=iou.round(5).tolist(),mean=float(iou.mean()),acc=float(np.mean(cls==ref)),matrix=matrix.tolist())
    return dict(objects=part(0),depth=part(3))
def train():
    x,p=data('train'); y,g=truth('train')
    test,pixels=data('dev');labels,_=truth('dev')
    tests=[]
    for layer in range(5):
        for c in (.02,.25):
            t=time.perf_counter()
            m=fit(x,p,y,layer,c)
            pred=predict(test,pixels,m)
            r=metrics(pred,labels)
            r.update(layer=layer,c=c,seconds=round(time.perf_counter()-t,3))
            tests.append(r)
            print(layer,c,round(r['objects']['mean'],4),round(r['depth']['acc'],4),flush=True)
            def rank(r):return r['objects']['mean']+r['depth']['acc']
            if not layer and (len(tests)==1 or rank(r)>rank(base)):
                base=r;np.savez(D/'baseline.npz',**m)
            if layer and (len(tests)==3 or rank(r)>rank(best)):
                best=r;np.savez(D/'depth_object.npz',**m)
    write(D/'training.json',dict(runs=tests,baseline=base,selected=best))
if __name__=='__main__':train()
