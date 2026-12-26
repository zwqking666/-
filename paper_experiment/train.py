"""Training stage. Do not use test-set metrics for choosing models or settings."""
from solvers import *
from compare import fit
GRID=(.0001,.001,.01)
OLD=['PSO-Adam','AS-PSO-LSAdam','PSO1500-LSAdam','Adam-0.01','GD']
METHODS={
'Adam-stop':('random','Adam',(0.,)),
'Adam-L2':('random','Adam',GRID),
'LSAdam-L2':('random','LS',GRID),
'LBFGS-L2':('random','BFGS',GRID),
'AS-LSAdam-L2':('auto','LS',GRID),
'Short-LSAdam-L2':('short','LS',GRID),
'VP-LSAdam':('vp','LS',GRID),
'VP-LBFGS':('vp','BFGS',GRID),
'Short-VP-Adam':('vpso','Adam',GRID),
'Short-VP-LSAdam':('vpso','LS',GRID),
'Short-VP-LBFGS':('vpso','BFGS',GRID),
'RS-VP-LSAdam':('rs','LS',GRID)}
EXTRA={'Short-Adam-L2':('short','Adam',GRID),
       'Short-LSAdam-noL2':('short','LS',(0.,)),
       'Short-Adam-noL2':('short','Adam',(0.,)),
       'RS-LSAdam-L2':('rs_full','LS',GRID),
       'Short-LSAdam-long':('short','LS',GRID)}
METHODS.update(EXTRA)
def random_search(tr,seed,lam,vp):
    t=time.perf_counter()
    pts=np.random.RandomState(seed).uniform(-1,1,(1220,DIM))[:,:(A if vp else DIM)]
    b=min(pts,key=lambda q:objective(q,tr,lam)[0])
    return b.copy(),time.perf_counter()-t,1220,0
def train(task):
    f,seed=task; s.OUT=OUT/str(f+1)
    (tr,va),sd=s.inputs()
    with np.load(s.OUT/f'swarm_{seed}.npz') as a:
        hist,weights,sw=a['history'],a['weights'],int(a['switch'])
    init=np.random.RandomState(seed).uniform(-1,1,DIM)
    cache={};vals={};states={}
    path=s.OUT/f'fit_{seed}.npz'
    if path.exists() and '--append' in sys.argv:
        with np.load(path) as a:states=dict(a)
        vals=json.loads(str(states.pop('info')))
        del states['picked']
    def add(name,key,res):
        p,log,info=res
        assert abs(mse(p,*va)-info['val'])<1e-10
        vals.setdefault(name,[]).append({**info,'key':key})
        states[key]=p;states[key+'_curve']=log
    for name in np.random.RandomState(100*f+seed).permutation(OLD+list(METHODS)).tolist():
        if name in vals:continue
        if name in OLD:
            fixed=name=='PSO1500-LSAdam'
            p,last,trace,info=fit('AS-PSO-LSAdam' if fixed else name,seed,init,hist,weights,1500 if fixed else sw,tr,va)
            ps=int(trace[-1,0]);sub=trace[trace[:,6]>0]
            log=np.column_stack((sub[:,1],.5*sub[:,3],sub[:,3:5],sub[:,7:],sub[:,2],sub[:,5:7]))
            data=dict(lam=0.,val=mse(p,*va),k=8000,bestk=info['best_step'],seconds=trace[-1,2],
                      pso_sec=hist[ps//100,-1] if ps else 0.,nf=int(trace[-1,5]),ng=int(trace[-1,6]),
                      rises=info['rises'],resets=info['resets'],bt=info['backtracks'],ps=ps,first=info['first_ratio'],status='limit')
            add(name,name,(p,log,data))
            continue
        mode,method,grid=METHODS[name]
        for l in grid:
            if (mode,l) not in cache:
                if mode=='auto': start=(weights[sw//100],hist[sw//100,-1],80*(sw+1),sw)
                elif mode in ['short','vpso']: start=short_swarm(tr,seed,l,mode=='vpso')
                elif mode.startswith('rs'): start=random_search(tr,seed,l,mode=='rs')
                else: start=(init[:A] if mode=='vp' else init,0.,0,0)
                cache[mode,l]=start
            add(name,name+'_'+str(l),local(cache[mode,l],tr,va,l,method,patience=10000 if name=='Short-LSAdam-long' else 10))
    best={name:min(opt,key=lambda r:r['val'])['key'] for name,opt in vals.items()}
    states['info']=json.dumps(vals);states['picked']=json.dumps(best)
    np.savez_compressed(s.OUT/f'fit_{seed}.npz',**states)
    print('fold',f+1,'seed',seed,'methods',len(best),'candidates',sum(map(len,vals.values())),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:list(pool.map(train,TASKS))
