"""Compute out-of-fold metrics for frozen models. Keep a separate validation audit."""
from train import *
import pandas as pd
def write(df,name):
    df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.12g')
def metrics(y,p):
    r=y-p
    return dict(rmse=np.sqrt(np.mean(r*r)),mae=np.mean(abs(r)),r2=1-(r@r)/np.sum((y-y.mean())**2),mse=np.mean(r*r))
def evaluate():
    folds=pd.read_csv(OUT/'folds.csv')
    assert folds.groupby('recipe').test_fold.nunique().max()==1
    pred=[];runs=[];candidates=[];curves=[];psolog=[]
    for f,seed in TASKS:
        s.OUT=OUT/str(f+1)
        (tr,va),sd=s.inputs()
        with np.load(s.OUT/f'fit_{seed}.npz') as ff:
            vals=json.loads(str(ff['info']))
            pick=json.loads(str(ff['picked']))
            assert set(vals)==set(OLD+list(METHODS))
            for name,options in vals.items():
                assert pick[name]==min(options,key=lambda a:a['val'])['key']
                for opt in options:
                    assert np.isclose(mse(ff[opt['key']],*va),opt['val'],rtol=1e-10)
                    candidates.append(dict(fold=f+1,seed=seed,method=name,**opt,val_rmse=sd*np.sqrt(opt['val']),chosen=pick[name]==opt['key']))
            selected={k:(ff[x],ff[x+'_curve']) for k,x in pick.items()}
        with np.load(s.OUT/f'swarm_{seed}.npz') as a:
            hist=a['history'];sw=int(a['switch'])
            tdf=pd.DataFrame(hist,columns=['gen','norm_train_mse','norm_val_mse','div','progress','sec'])
            tdf['fold']=f+1;tdf['seed']=seed;tdf['switch']=sw
            psolog.append(tdf)
        with np.load(s.OUT/'dataset.npz') as a:
            te=a['te']; ids=folds.iloc[te]; y=a['y'][te]; mu=a['mu'][-1]
            assert (ids.test_fold==f+1).all() and (folds.iloc[a['va']].validation_fold==f+1).all()
            x=a['z'][te,:-1]
        for name,(p,log) in selected.items():
            options=vals[name];o=min(options,key=lambda a:a['val'])
            out=predict(p,x)*sd+mu
            assert np.isfinite(out).all() and abs(log[:,3].min()-o['val'])<1e-10
            if 'LSAdam' in name:assert o['rises']==0
            pred.append(pd.DataFrame(dict(method=name,seed=seed,fold=f+1,excel_row=te+2,recipe=ids.recipe.values,actual=y,predicted=out)))
            row=dict(method=name,seed=seed,fold=f+1,**o,**metrics(y,out),
                     train_rmse=sd*np.sqrt(mse(p,*tr)),val_rmse=sd*np.sqrt(o['val']),
                     grid_seconds=sum(a['seconds'] for a in options)-(len(options)-1)*o['pso_sec']*(name=='AS-LSAdam-L2'),
                     norm=np.linalg.norm(p),switch=sw)
            runs.append(row)
            df=pd.DataFrame(log,columns=['step','objective','norm_train_mse','norm_val_mse','grad','alpha','sec','nf','ng'])
            df['train_rmse']=sd*np.sqrt(df.norm_train_mse)
            df['val_rmse']=sd*np.sqrt(df.norm_val_mse)
            df['seed']=seed;df['fold']=f+1;df['method']=name
            curves.append(df)
    p=pd.concat(pred,ignore_index=True);r=pd.DataFrame(runs)
    assert len(p)==1030*3*(len(OLD)+len(METHODS)) and p.groupby(['method','seed','excel_row']).size().eq(1).all()
    write(p,'predictions');write(r,'runs');write(pd.DataFrame(candidates),'validation')
    write(pd.concat(curves),'curves');write(pd.concat(psolog),'pso')
    cols=['rmse','mae','r2','mse','train_rmse','val_rmse','seconds','grid_seconds','ps','nf','ng','bestk','k','rises','first','bt','resets','norm']
    table=r.groupby('method')[cols].agg(['mean','std'])
    table.columns=['_'.join(c) for c in table.columns]
    for name,df in p.groupby('method'):
        for key,val in metrics(df.actual.values,df.predicted.values).items():
            table.loc[name,'oof_'+key]=val
    table=table.sort_values('oof_rmse').reset_index()
    write(table,'summary')
    byfold=r.groupby(['method','fold'])[cols].mean().reset_index()
    write(byfold,'by_fold')
    print(table[['method','oof_rmse','oof_mae','oof_r2','rmse_mean','rmse_std','val_rmse_mean','seconds_mean','grid_seconds_mean','k_mean']].round(4).to_string(index=False))
    print(byfold.pivot(index='method',columns='fold',values='rmse').round(3))
    print(r.groupby(['method','lam']).size().unstack(fill_value=0))
    return p,r
def pairs(p,r):
    # Cluster bootstrap of recipe-level squared-error sums. Predictions and split are fixed.
    p=p.assign(sq=(p.actual-p.predicted)**2)
    loss=p.groupby(['recipe','method']).sq.sum().unstack()
    n=p[p.method=='PSO-Adam'].groupby('recipe').size().to_numpy()
    w=np.random.default_rng(311).multinomial(len(n),np.ones(len(n))/len(n),size=10000).astype(float)
    boot=pd.DataFrame(np.sqrt((w@loss.values)/(w@n)[:,None]),columns=loss.columns)
    scores=np.sqrt(loss.sum()/n.sum())
    byfold=r.groupby(['fold','method']).rmse.mean().unstack()
    rec=[]
    for target in ['Short-LSAdam-L2','AS-PSO-LSAdam','Short-VP-LSAdam','Short-VP-LBFGS','VP-LBFGS','Adam-L2']:
        for base in loss.columns:
            if target==base: continue
            diff=boot[target]-boot[base]
            rec.append(dict(target=target,base=base,delta=scores[target]-scores[base],lo=diff.quantile(.025),hi=diff.quantile(.975),fold_wins=int((byfold[target]<byfold[base]).sum())))
    write(pd.DataFrame(rec),'paired')
if __name__=='__main__':pairs(*evaluate())
