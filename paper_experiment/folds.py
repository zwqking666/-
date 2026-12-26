"""Paired group folds. Cache the complete original PSO trajectories once."""
import sys,os,time,json,hashlib,platform
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'pso_experiment'))
import swarm as s
from swarm import np, ProcessPoolExecutor
REPEAT=int(os.getenv('CONCRETE_REPEAT','1'))
assert REPEAT in (1,2)
SPLIT_SEED=2027 if REPEAT==1 else 9173
OUT=ROOT/('results' if REPEAT==1 else 'replication')
OUT.mkdir(exist_ok=True)
SEEDS=(101,202,303) if REPEAT==1 else (404,505,606)
TASKS=[(f,i) for i in SEEDS for f in range(5)]
def prepare():
    import pandas as pd
    import scipy,xlrd
    a=pd.read_excel(s.SOURCE).to_numpy(dtype=float)
    assert a.shape==(1030,9) and np.isfinite(a).all()
    keys,groups=np.unique(a[:,:7],axis=0,return_inverse=True)
    assert len(keys)==428
    perm=np.random.RandomState(SPLIT_SEED).permutation(len(keys))
    size=np.bincount(groups)[perm].cumsum()
    cuts=[np.argmin(abs(size-len(a)*j/5))+1 for j in range(1,5)]
    fold=np.empty(len(a),int)
    for i,g in enumerate(np.split(perm,cuts)):
        fold[np.isin(groups,g)]=i
    meta={'source':hashlib.sha256(s.SOURCE.read_bytes()).hexdigest(),'fold_seed':SPLIT_SEED,'seeds':SEEDS,'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__,'xlrd':xlrd.__version__}
    (OUT/'meta.json').write_text(json.dumps(meta,indent=2))
    pd.DataFrame(dict(excel_row=np.arange(len(a))+2,recipe=groups,test_fold=fold+1,validation_fold=(fold-1)%5+1)).to_csv(OUT/'folds.csv',index=False)
    for f in range(5):
        base=OUT/str(f+1)
        base.mkdir(exist_ok=True)
        tr,va,te=[np.where(c)[0] for c in (~np.isin(fold,[f,(f+1)%5]),fold==(f+1)%5,fold==f)]
        assert sum(len(np.unique(groups[ids])) for ids in [tr,va,te])==len(keys)
        mu=a[tr].mean(0);sd=a[tr].std(0)
        np.savez(base/'dataset.npz',z=(a-mu)/sd,mu=mu,sd=sd,tr=tr,va=va,te=te,y=a[:,-1])
        print('fold',f+1,'sizes',len(tr),len(va),len(te),flush=True)
def run(t):
    f,seed=t
    s.OUT=OUT/str(f+1)
    s.swarm(seed)
if __name__=='__main__':
    prepare()
    with ProcessPoolExecutor(5) as pool: list(pool.map(run,TASKS))
