"""Reduced and full objectives. A positive penalty applies to all 151 parameters."""
from folds import *
from swarm import DIM,H,D,W,A,hidden,mse,predict
from compare import value_grad
from scipy.optimize import minimize
def objective(q,tr,lam,grad=False):
    x,y=tr
    vp=len(q)==A
    if vp:
        h=hidden(q,x)
        Z=np.column_stack((h,np.ones(len(y))))
        b=np.linalg.solve(Z.T@Z+(len(y)*lam)*np.eye(H+1),Z.T@y)
        p=np.concatenate((q,b))
        r=Z@b-y
        f=.5*((r@r)/len(y)+lam*(p@p))
        if grad:
            u=r[:,None]*b[:-1]*(1-h*h)
            g=np.concatenate(((x.T@u).ravel(),u.sum(0)))/len(y)+lam*q
    else:
        p=q
        if grad:
            loss,g=value_grad(p,*tr)
            f=loss+.5*lam*(p@p);g+=lam*p
        else:
            f=.5*(mse(p,*tr)+lam*(p@p))
    return f,(g if grad else None),p
def short_swarm(tr,seed,lam,vp):
    tic=time.perf_counter()
    rng=np.random.RandomState(seed)
    pop=20;budget=60
    dim=A if vp else DIM
    pos=rng.uniform(-1,1,(pop,DIM))[:,:dim].copy()
    vel=np.zeros_like(pos);pb=pos.copy()
    vals=np.array([objective(q,tr,lam)[0] for q in pos])
    b=pb[vals.argmin()].copy();bv=min(vals)
    for t in range(budget):
        w=.9-.4*t/budget
        for i,(r,u) in enumerate(rng.rand(pop,2,DIM)[:,:,:dim]):
            vel[i]=np.clip(.7298*(w*vel[i]+1.4962*r*(pb[i]-pos[i])+1.4962*u*(b-pos[i])),-.6,.6)
            pos[i]=np.clip(pos[i]+vel[i],-2.,2.)
            v=objective(pos[i],tr,lam)[0]
            if v<vals[i]:
                pb[i]=pos[i];vals[i]=v
                if v<bv: bv=v;b=pos[i].copy()
    return b, time.perf_counter()-tic, pop*(budget+1), budget
def local(start,tr,va,lam,method,patience=10):
    q,ts,nf,ps=start
    tic=time.perf_counter(); q=q.copy()
    ng=bt=resets=rises=stale=0
    log=[];best=np.inf;bestp=None;bestk=-1;first=None
    def valgrad(x):
        nonlocal nf,ng
        nf+=1;ng+=1
        return objective(x,tr,lam,True)
    def save(k,p,f,g,step):
        nonlocal best,bestp,bestk,stale
        v=mse(p,*va)
        stale+=1
        if v<best:
            bestp=p.copy();best=v;bestk=k;stale=0
        log.append([k,f,mse(p,*tr),v,np.linalg.norm(g),step,ts+time.perf_counter()-tic,nf,ng])
        return stale>=patience
    f,g,p=valgrad(q)
    save(0,p,f,g,0.)
    if method=='BFGS':
        # Limited-memory BFGS with no box constraints. Cache the accepted evaluation.
        cache={};k=0;prev=f
        def fun(x):
            v,h,p=valgrad(x)
            cache.update(x=x.copy(),v=v,h=h,p=p.copy())
            return v,h
        def callback(x):
            nonlocal k,rises,prev,first
            k+=1
            assert np.array_equal(x,cache['x'])
            v=cache['v']
            if k==1:first=v/prev
            rises+=int(v>prev+1e-12);prev=v
            if k%10==0 and save(k,cache['p'],v,cache['h'],np.nan): raise StopIteration
        opt=minimize(fun,q,method='L-BFGS-B',jac=True,callback=callback,options=dict(maxiter=800,ftol=1e-12,gtol=1e-7,maxls=40))
        if opt.status not in (0,1,99): raise RuntimeError(opt.message)
        if k!=log[-1][0]:
            f,g,p=valgrad(opt.x)
            save(k,p,f,g,np.nan)
        status=str(opt.message)
    else:
        m=np.zeros_like(q);v=m.copy();alpha=.3
        status='limit'
        for k in range(1,4001):
            if method=='GD': d=-g;alpha=.1
            else:
                m=.9*m+.1*g;v=.999*v+.001*g*g
                d=-(m/(1-.9**k))/(np.sqrt(v/(1-.999**k))+1e-8)
                if method=='Adam':
                    alpha=.01*(1-(k-1)/4000)**.5+1e-5
                elif method=='LS':
                    gg=g@g
                    if d@d>1e8*gg:d*=1e4*np.sqrt(gg/(d@d))
                    if g@d > -1e-4*gg:
                        d=-g;resets+=1
                    alpha=min(.3,alpha*2)
                    slope=g@d
                    for trial in range(80):
                        nf+=1
                        if objective(q+alpha*d,tr,lam)[0]<=f+1e-4*alpha*slope:break
                        alpha*=.5;bt+=1
                    else: raise ArithmeticError('backtracking failed')
                else: raise ValueError(method)
            q=q+alpha*d
            old=f;f,g,p=valgrad(q)
            if k==1:first=f/old
            rises+=int(f>old+1e-12)
            if k%25==0 and save(k,p,f,g,alpha):
                status='patience';break
    elapsed=ts+time.perf_counter()-tic
    assert np.isfinite(best) and (method!='LS' or not rises)
    return bestp,np.array(log),dict(lam=lam,val=best,k=k,bestk=bestk,seconds=elapsed,pso_sec=ts,nf=nf,ng=ng,rises=rises,resets=resets,bt=bt,ps=ps,first=first,status=status)
def checks():
    s.OUT=OUT/'1';(tr,va),_=s.inputs()
    for dim in (DIM,A):
        q=np.random.RandomState(7).uniform(-1,1,dim)
        for l in (1e-4,1e-3,1e-2):
            f,g,p=objective(q,tr,l,True)
            if dim==A:
                f0,g0,_=objective(p,tr,l,True)
                assert abs(f-f0)<1e-11 and max(abs(g0[A:]))<1e-10
            num=[(objective(q+e,tr,l)[0]-objective(q-e,tr,l)[0])/2e-5 for e in np.eye(dim)*1e-5]
            err=max(abs(num-g));assert err<1e-7
            print('finite differences',dim,l,err)
    for m in ['LS','BFGS','Adam']:
        _,_,d=local((q,0.,0,0),tr,va,.001,m)
        print(m,d)
if __name__=='__main__':checks()
