"""Fit models without reading test labels. All methods minimize half the standardized MSE."""
from swarm import (np,OUT,SEEDS,D,H,W,A,DIM,GEN,POP,WINDOW,inputs,mse,hidden,time,ProcessPoolExecutor)
STEPS=8000
METHODS=['GD','Adam','PSO','PSO-Adam','AS-PSO-Adam','LSAdam','PSO-LSAdam','AS-PSO-LSAdam','Adam-0.01']
def value_grad(p,x,y):
    h=hidden(p,x)
    r=h@p[A:-1]+p[-1]-y
    n=len(y)
    u=r[:,None]*p[A:-1]*(1-h*h)
    g=np.empty(DIM)
    g[:W]=(x.T@u).ravel()
    g[W:A]=u.sum(0)
    g[A:-1]=h.T@r
    g[-1]=r.sum()
    return .5*(r@r)/n,g/n
def check():
    (tr,_),_=inputs()
    rng=np.random.RandomState(22)
    p=rng.uniform(-1,1,DIM)
    f,g=value_grad(p,*tr)
    assert abs(2*f-mse(p,*tr))<1e-12
    delta=np.eye(DIM)*1e-5
    approx=np.array([(mse(p+d,*tr)-mse(p-d,*tr))/4e-5 for d in delta])
    print('gradient check max absolute error:',np.max(abs(approx-g)),flush=True)
    assert np.max(abs(approx-g))<1e-7

def fit(name,seed,init,sw_hist,weights,switch,tr,va):
    pso=GEN if 'PSO' in name else 0
    if name.startswith('AS-'): pso=switch
    q=pso//WINDOW
    base_t=sw_hist[q,-1] if pso else 0.
    base_f=POP*(pso+1) if pso else 0
    p=weights[q].copy() if pso else init.copy()
    trace=[]
    if pso:
        for t,ft,fv,div,rel,ts in sw_hist[:q+1]:
            trace.append([int(t),0,ts,ft,fv,POP*(int(t)+1),0,np.nan,np.nan])
    if name=='PSO':
        j=np.argmin(sw_hist[:,2])
        return weights[j],p,np.array(trace),dict(best_pso=int(sw_hist[j,0]),best_step=0,backtracks=0,
            resets=0,rises=0,first_ratio=None,first_alpha=None)
    tic=time.perf_counter()
    ls='LSAdam' in name
    m=np.zeros_like(p); v=m.copy()
    lr=.01 if name=='Adam-0.01' else .3
    nf,ng,bt,reset,up=0,0,0,0,0
    best_val=np.inf
    alpha=.3
    f,g=value_grad(p,*tr)
    nf+=1;ng+=1
    for k in range(STEPS+1):
        if k%100==0:
            fv=mse(p,*va)
            if fv<best_val:
                best_val=fv; best_p=p.copy(); best_k=k
            trace.append([pso,k,base_t+time.perf_counter()-tic,2*f,fv,base_f+nf,ng,
                          np.linalg.norm(g),alpha if k else np.nan])
        if k==STEPS: break
        if name=='GD':
            d=-g;alpha=.1
        else:
            m=.9*m+.1*g
            v=.999*v+.001*g*g
            d=-(m/(1-.9**(k+1)))/(np.sqrt(v/(1-.999**(k+1)))+1e-8)
            if ls:
                gg=g@g
                if d@d>1e8*gg:
                    d*=1e4*np.sqrt(gg/(d@d))
                if g@d > -1e-4*gg:
                    d=-g;reset+=1
                slope=g@d
                alpha=min(.3,alpha*2)
                for _ in range(80):
                    trial=.5*mse(p+alpha*d,*tr);nf+=1
                    if trial<=f+1e-4*alpha*slope: break
                    alpha*=.5;bt+=1
                else: raise ArithmeticError((name,seed,k,f))
            else: alpha=lr*(1-k/STEPS)**.5+1e-5
        p=p+alpha*d
        prev=f
        f,g=value_grad(p,*tr)
        nf+=1;ng+=1
        if k==0: first_ratio=f/prev; first_alpha=alpha
        if f>prev+1e-13: up+=1
    assert np.isfinite(f) and (not ls or up==0)
    return best_p,p,np.array(trace),dict(best_pso=pso,best_step=best_k,backtracks=bt,
                   resets=reset,rises=up,first_ratio=first_ratio,first_alpha=first_alpha)
def worker(seed):
    import json
    (tr,va),s=inputs()
    init=np.random.RandomState(seed).uniform(-1,1,DIM)
    with np.load(OUT/f'swarm_{seed}.npz') as a:
        hist,weights,switch=a['history'],a['weights'],int(a['switch'])
    states={}
    for name in np.random.RandomState(73+seed).permutation(METHODS).tolist():
        bp,last,log,extra=fit(name,seed,init,hist,weights,switch,tr,va)
        states[name+'_best']=bp
        states[name+'_last']=last
        states[name+'_trace']=log
        states[name+'_info']=json.dumps(extra)
        print(f'{seed} {name} validation RMSE {np.sqrt(mse(bp,*va))*s:.4f}, total {log[-1,2]:.1f}s',flush=True)
    np.savez(OUT/f'models_{seed}.npz',**states)
if __name__=='__main__':
    check()
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(worker,SEEDS))
