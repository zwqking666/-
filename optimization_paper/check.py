"""Audit fold assignments, saved weights, selected configurations and primary training runs."""
from pathlib import Path
import sys,json,hashlib
here=Path(__file__).resolve().parent
D=here.parent/'paper_experiment'
sys.path.insert(0,str(D))
import solvers as S
from solvers import np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
main='Short-LSAdam-L2'
old='PSO-Adam'
def checktask(arg):
    folder,k,seed=arg
    path=D/folder/str(k)
    S.s.OUT=path
    (tr,va),sd=S.s.inputs()
    with np.load(path/f'fit_{seed}.npz') as z:
        key=json.loads(str(z['picked']))[main]
        item=next(x for x in json.loads(str(z['info']))[main] if x['key']==key)
        p=z[key];curve=z[key+'_curve']
    l=item['lam']
    start=S.short_swarm(tr,seed,l,False)
    # Reconstruct all iterates. Log the direction tests and minimum Armijo margin.
    q=start[0].copy();m=q*0;v=q*0;step=.3
    f,g,_=S.objective(q,tr,l,True)
    nclip=nreset=bt=0;cos=[];margin=[];steps=[];jlist=[]
    hist=[(0,f,S.mse(q,*va))]
    if item['bestk']==0:np.testing.assert_allclose(q,p)
    for t in range(1,item['k']+1):
        m=.9*m+.1*g;v=.999*v+.001*g*g
        d=-(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        gg=g@g
        if d@d>1e8*gg:
            d*=1e4*np.sqrt(gg/(d@d));nclip+=1
        if g@d > -1e-4*gg:
            d=-g;nreset+=1
        slope=g@d
        assert slope<=-1e-4*gg and d@d<=1.00000001e8*gg
        cos.append(-slope/np.sqrt(gg*(d@d)))
        step=min(.3,2*step)
        for j in range(80):
            trial=S.objective(q+step*d,tr,l)[0]
            rhs=f+1e-4*step*slope
            if trial<=rhs:break
            step/=2
        assert trial<=rhs
        margin.append(rhs-trial);steps.append(step);bt+=j;jlist.append(j)
        q=q+step*d
        f,g,_=S.objective(q,tr,l,True)
        if t==item['bestk']:np.testing.assert_allclose(q,p,atol=1e-9,rtol=0)
        if t%25==0:hist.append((t,f,S.mse(q,*va)))
    np.testing.assert_allclose(hist,curve[:,[0,1,3]],rtol=1e-9,atol=1e-12)
    assert nreset==item['resets'] and bt==item['bt']
    depth=np.rint(np.log2(.3/np.array(steps))).astype(int)
    assert bt==depth[-1]+np.count_nonzero(depth[:-1])
    return dict(last_depth=depth[-1],hits_cap=int((depth[:-1]==0).sum()),**{'j'+str(i):jlist.count(i) for i in range(max(jlist)+1)},**{'h'+str(i):int((depth==i).sum()) for i in range(max(depth)+1)},split=folder,fold=k,seed=seed,updates=item['k'],backtracks=bt,most_backtracks=max(jlist),clips=nclip,resets=nreset,min_cos=min(cos),min_Armijo_slack=min(margin),min_step=min(steps))
def audit():
    source=here.parent/'concrete+compressive+strength'/'Concrete_Data.xls'
    raw=pd.read_excel(source).to_numpy(float)
    assert raw.shape==(1030,9) and np.isfinite(raw).all() and len(np.unique(raw,axis=0))==1005
    mixes,group=np.unique(raw[:,:7],axis=0,return_inverse=True)
    assert len(mixes)==428
    tasks=[];allpred=[];nc=0
    for folder in ['results','replication']:
        base=D/folder
        meta=json.loads((base/'meta.json').read_text())
        assert hashlib.sha256(source.read_bytes()).hexdigest()==meta['source']
        folds=pd.read_csv(base/'folds.csv');pred=pd.read_csv(base/'predictions.csv')
        assert np.array_equal(group,folds.recipe) and folds.groupby('recipe').test_fold.nunique().max()==1
        print(folder,'fold sizes',flush=True)
        for k in range(1,6):
            a=base/str(k)
            with np.load(a/'dataset.npz') as data:
                tr,va,te=[data[x] for x in ['tr','va','te']]
                for ids,col,mask in [(tr,'train',(folds.test_fold!=k)&(folds.validation_fold!=k)),(va,'val',folds.validation_fold==k),(te,'test',folds.test_fold==k)]:
                    assert np.array_equal(np.where(mask)[0],ids)
                assert sum(len(np.unique(group[i])) for i in (tr,va,te))==428
                mu=raw[tr].mean(0);std=raw[tr].std(0)
                Z=(raw-mu)/std
                np.testing.assert_allclose(Z,data['z'],rtol=0,atol=1e-12)
                print(k,len(tr),len(va),len(te))
            def out(p,ids):
                return np.tanh(Z[ids,:8]@p[:120].reshape(8,15)+p[120:135])@p[135:150]+p[-1]
            for seed in meta['seeds']:
                tasks.append((folder,k,seed))
                with np.load(a/f'fit_{seed}.npz') as fit:
                    info=json.loads(str(fit['info']));picked=json.loads(str(fit['picked']))
                    part=pred[(pred.seed==seed)&(pred.fold==k)]
                    assert len(info)==22
                    for name,choices in info.items():
                        for it in choices:
                            nc+=1
                            p=fit[it['key']];log=fit[it['key']+'_curve']
                            val=np.mean((out(p,va)-Z[va,-1])**2)
                            assert abs(val-it['val'])<1e-10 and abs(val-log[:,3].min())<1e-10
                            assert it['bestk']==log[log[:,3].argmin(),0]
                            if name=='Short-LSAdam-L2':assert it['nf']==1221+2*it['k']+it['bt'] and it['ng']==it['k']+1
                        best=min(choices,key=lambda a:a['val'])['key']
                        assert best==picked[name]
                        rows=part[part.method==name]
                        assert np.array_equal(te+2,rows.excel_row)
                        np.testing.assert_allclose(out(fit[best],te)*std[-1]+mu[-1],rows.predicted,atol=1e-8,rtol=0)
                        np.testing.assert_allclose(raw[te,-1],rows.actual,atol=1e-8,rtol=0)
        allpred.append(pred)
    print(nc,'validation picks checked')
    p=pd.concat(allpred,ignore_index=True);assert len(p)==135960 and p.groupby(['method','excel_row']).size().eq(6).all()
    p['r']=p.predicted-p.actual;p['sq']=p.r**2
    ss=pd.read_csv(D/'paper'/'summary.csv',index_col=0)
    for name,h in p.groupby('method'):
        y=h.actual.to_numpy()
        np.testing.assert_allclose([np.sqrt(h.sq.mean()),abs(h.r).mean(),1-h.sq.mean()/np.var(y)],ss.loc[name,['rmse','mae','r2']],atol=1e-10,rtol=0)
        assert abs(np.sqrt(h[h.seed<400].sq.mean())-ss.loc[name,'rmse_1'])<1e-10
        assert abs(np.sqrt(h[h.seed>400].sq.mean())-ss.loc[name,'rmse_2'])<1e-10
    m=p.groupby(['recipe','method']).sq.sum().unstack()
    n=p[p.method==main].groupby('recipe').size().to_numpy()
    w=np.random.default_rng(513).multinomial(len(n),np.ones(len(n))/len(n),size=10000).astype(float)
    boot=pd.DataFrame(np.sqrt((w@m.values)/(w@n)[:,None]),columns=m.columns)
    for it in pd.read_csv(D/'paper'/'comparisons.csv').itertuples():
        np.testing.assert_allclose((boot[main]-boot[it.baseline]).quantile([.025,.975]),[it.lo,it.hi],rtol=0,atol=1e-10)
    print('All predictions, groupings and estimates match',flush=True)
    with ProcessPoolExecutor(4) as pool: results=list(pool.map(checktask,tasks))
    results=pd.DataFrame(results).fillna(0)
    results.to_csv(here/'review_data'/'step_checks.csv',index=False)
    print(results.drop(columns=['split','fold','seed']).agg(['min','max','sum']).T)
    print('All accepted steps and stopping points verified')
if __name__=='__main__':audit()
