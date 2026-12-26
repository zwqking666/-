"""Audit individual predictions against raw inputs, summarize paired results, and write figures."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np, pandas as pd
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
REPORT=ROOT/'paper'
REPORT.mkdir(exist_ok=True)
MAIN='Short-LSAdam-L2';OLD='PSO-Adam'
def save(df,name):
    df.to_csv(REPORT/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.12g')
def audit():
    raw=pd.read_excel(ROOT.parent/'concrete+compressive+strength'/'Concrete_Data.xls').to_numpy(float)
    merged=[]
    for i,d in enumerate(('results','replication'),1):
        path=ROOT/d
        folds=pd.read_csv(path/'folds.csv')
        pred=pd.read_csv(path/'predictions.csv')
        r=pd.read_csv(path/'runs.csv')
        v=pd.read_csv(path/'validation.csv')
        assert len(pred)==67980 and len(r)==330 and len(v)==750
        assert folds.groupby('recipe').test_fold.nunique().max()==1
        assert np.array_equal(folds.recipe.values,np.unique(raw[:,:7],axis=0,return_inverse=True)[1])
        assert (v.groupby(['method','fold','seed']).chosen.sum()==1).all()
        assert (r[r.method.str.contains('LSAdam')].rises==0).all()
        for (fold,seed),part in pred.groupby(['fold','seed']):
            ids=np.where(folds.test_fold==fold)[0];tr=np.where((folds.test_fold!=fold)&(folds.validation_fold!=fold))[0]
            mu=raw[tr].mean(0);sd=raw[tr].std(0)
            x=(raw[ids,:8]-mu[:8])/sd[:8];y=raw[ids,-1]
            with np.load(path/str(fold)/f'fit_{seed}.npz') as z:
                picked=json.loads(str(z['picked']))
                for method,group in part.groupby('method'):
                    p=z[picked[method]]
                    assert np.array_equal(ids+2,group.excel_row.values)
                    got=(np.tanh(x@p[:120].reshape(8,15)+p[120:135])@p[135:150]+p[-1])*sd[-1]+mu[-1]
                    np.testing.assert_allclose(group.predicted.values,got,atol=1e-8,rtol=0)
                    np.testing.assert_allclose(group.actual,y,atol=1e-8,rtol=0)
                    row=r[(r.method==method)&(r.fold==fold)&(r.seed==seed)].iloc[0]
                    e=got-y
                    np.testing.assert_allclose([row.rmse,row.mae,row.r2,row.mse],[np.sqrt((e*e).mean()),abs(e).mean(),1-(e@e)/((y-y.mean())@(y-y.mean())),(e*e).mean()],rtol=1e-8)
        for df in [pred,r,v]:df['repeat']=i
        merged.append((pred,r,v))
    p,r,v=(pd.concat(a,ignore_index=True) for a in zip(*merged))
    assert p.groupby(['method','excel_row']).size().eq(6).all()
    save(r,'runs')
    save(v.groupby(['method','lam']).agg(val_mean=('val_rmse','mean'),val_sd=('val_rmse','std'),n_selected=('chosen','sum')).reset_index(),'sensitivity')
    p['sq']=(p.predicted-p.actual)**2
    p['ae']=(p.predicted-p.actual).abs()
    costs=v.groupby(['method','repeat','fold','seed']).agg(grid_nf=('nf','sum'),grid_ng=('ng','sum')).reset_index()
    # AS-LSAdam-L2 shares one unregularized swarm for all lambda trials.
    r=r.merge(costs,on=['method','repeat','fold','seed'],validate='one_to_one')
    keep=r.method=='AS-LSAdam-L2'
    r.loc[keep,'grid_nf']-=2*80*(r.loc[keep,'ps']+1)
    save(r,'runs')
    means=r.groupby('method')[['train_rmse','val_rmse','grid_seconds','seconds','nf','ng','grid_nf','grid_ng','first','rises','bestk','k','bt','resets','ps']].mean()
    means['mse']=p.groupby('method').sq.mean();means['rmse']=np.sqrt(means.mse)
    means['mae']=p.groupby('method').ae.mean()
    means['r2']=1-means.mse/np.var(raw[:,-1])
    means['run_rmse_sd']=r.groupby('method').rmse.std()
    for i in (1,2):means[f'rmse_{i}']=np.sqrt(p[p.repeat==i].groupby('method').sq.mean())
    means=means.sort_values('rmse')
    save(means.reset_index(),'summary')
    # Resample mixes as clusters, keeping both partitions and all seeds together per mix.
    mat=p.groupby(['recipe','method']).sq.sum().unstack()
    n=p[p.method==MAIN].groupby('recipe').size().to_numpy()
    w=np.random.default_rng(513).multinomial(len(n),np.ones(len(n))/len(n),size=10000).astype(float)
    boot=pd.DataFrame(np.sqrt((w@mat.values)/(w@n)[:,None]),columns=mat.columns)
    byfold=r.groupby(['repeat','fold','method']).rmse.mean().unstack()
    save(byfold.reset_index(),'fold_rmse')
    pairs=[]
    for base in means.index:
        if base==MAIN: continue
        d=boot[MAIN]-boot[base]
        diff=means.loc[MAIN,'rmse']-means.loc[base,'rmse']
        pairs.append(dict(baseline=base,difference=diff,lo=d.quantile(.025),hi=d.quantile(.975),wins=(byfold[MAIN]<byfold[base]).sum()))
    cmp=pd.DataFrame(pairs).set_index('baseline')
    save(cmp.reset_index(),'comparisons')
    print('Verified',len(p),'predictions. Candidate fits:',len(v))
    print(means[['rmse_1','rmse_2','rmse','mae','r2','grid_seconds','grid_nf']].round(4).to_string())
    print(cmp.round(4).to_string())
    print(means.loc[[MAIN,OLD]].T.to_string())
    return means,cmp,byfold,r,p
if __name__=='__main__':audit()
