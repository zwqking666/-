"""UCI Concrete. Run python swarm.py then python compare.py then python report.py."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys, time, hashlib, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'concrete+compressive+strength'/'Concrete_Data.xls'
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
SEEDS=list(range(42,52))
D,H=8,15
W=D*H
A=W+H
DIM=A+H+1
POP,GEN=80,4000
WINDOW=100
def prepare():
    import pandas as pd
    import xlrd
    data=pd.read_excel(SOURCE).to_numpy(dtype=float)
    assert data.shape==(1030,9) and np.isfinite(data).all()
    # Keep identical recipes together even when ages differ. No target used to balance splits.
    mixes,group=np.unique(data[:,:7],axis=0,return_inverse=True)
    order=np.random.RandomState(42).permutation(len(mixes))
    sizes=np.bincount(group)[order].cumsum()
    i,j=[np.argmin(abs(sizes-len(data)*p))+1 for p in (.6,.8)]
    parts=[np.flatnonzero(np.isin(group,g)) for g in np.split(order,[i,j])]
    tr,va,te=parts
    assert len(np.unique(np.concatenate(parts)))==len(data)
    assert sum(len(np.unique(group[x])) for x in parts)==len(mixes)
    mu=data[tr].mean(0); sd=data[tr].std(0)
    z=(data-mu)/sd
    np.savez(OUT/'dataset.npz',z=z,mu=mu,sd=sd,tr=tr,va=va,te=te,y=data[:,-1])
    labels=np.empty(len(data),dtype='U10')
    for subset,idx in zip(('train','validation','test'),parts): labels[idx]=subset
    pd.DataFrame(dict(excel_row=np.arange(len(data))+2,recipe=group,subset=labels)).to_csv(OUT/'split.csv',index=False)
    meta=dict(sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),features=D,hidden=H,params=DIM,
              rows=list(map(len,parts)),recipes=[len(np.unique(group[x])) for x in parts],
              seeds=SEEDS,python=sys.version,numpy=np.__version__,pandas=pd.__version__,xlrd=xlrd.__version__)
    print(meta,flush=True)
    (OUT/'dataset.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
def inputs():
    with np.load(OUT/'dataset.npz') as a:
        z=a['z']
        return [(np.ascontiguousarray(z[a[k],:D]),z[a[k],D]) for k in ['tr','va']],a['sd'][-1]
def hidden(p,x):
    return np.tanh(x@p[:W].reshape(D,H)+p[W:A])
def predict(p,x):
    return hidden(p,x)@p[A:-1]+p[-1]
def mse(p,x,y):
    r=predict(p,x)-y
    return (r@r)/len(y)
def swarm(seed):
    (tr,va),scale=inputs()
    rng=np.random.RandomState(seed)
    tic=time.perf_counter()
    pos=rng.uniform(-4,4,(POP,DIM))
    vel=np.zeros_like(pos)
    pb=pos.copy()
    fit=np.array([mse(p,*tr) for p in pos])
    best=pb[fit.argmin()].copy()
    f=fit.min()
    def diversity():
        return np.linalg.norm(pos-pos.mean(0),axis=1).mean()
    div0=diversity()
    hist=[]; weights=[]; switch=None; count=0
    for t in range(GEN+1):
        if t:
            w=.9-.4*(t-1)/GEN
            randoms=rng.rand(POP,2,DIM)
            for i,(r1,r2) in enumerate(randoms):
                vel[i]=np.clip(.7298*(w*vel[i]+1.4962*r1*(pb[i]-pos[i])+1.4962*r2*(best-pos[i])),-2.5,2.5)
                pos[i]=np.clip(pos[i]+vel[i],-4,4)
                loss=mse(pos[i],*tr)
                if loss<fit[i]:
                    pb[i]=pos[i];fit[i]=loss
                    if loss<f:
                        best=pos[i].copy(); f=loss
        if t%WINDOW==0:
            div=diversity()/div0
            change=(hist[-1][1]-f)/(hist[-1][1]+1e-12) if t else 1.
            count=count+1 if change<.01 and div<.1 else 0
            if switch is None and count>=2: switch=t
            hist.append((t,f,mse(best,*va),div,change,time.perf_counter()-tic))
            weights.append(best.copy())
    switch=switch or GEN
    np.savez(OUT/f'swarm_{seed}.npz',history=np.array(hist),weights=np.array(weights),switch=switch)
    print(f'PSO {seed}: switch={switch}, val RMSE={np.sqrt(hist[-1][2])*scale:.4f}, sec={hist[-1][-1]:.1f}',flush=True)
if __name__=='__main__':
    prepare()
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(swarm,SEEDS))
