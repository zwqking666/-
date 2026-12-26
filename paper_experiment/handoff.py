"""Matched handoff diagnostics: same raw objective, start and gradient at step zero."""
from solvers import *
from plots import plt,panel,saveplot,jade,blue,red,REPORT
import pandas as pd
def handoff(task):
    root,seed,fold=task;s.OUT=root/str(fold)
    (tr,_),_=s.inputs()
    with np.load(s.OUT/f'swarm_{seed}.npz') as a:q=a['weights'][-1]
    f0,g0=value_grad(q,*tr)
    out=[]
    for name,lr in [('Adam 0.3',.3),('Adam 0.01',.01),('LSAdam',0.)]:
        alpha=.3;f=f0;g=g0.copy();p=q.copy();m=np.zeros_like(p);v=m.copy()
        out.append((root.name,seed,fold,name,0,1.,0.,False))
        for k in range(1,101):
            m=.9*m+.1*g;v=.999*v+.001*g*g
            d=-(m/(1-.9**k))/(np.sqrt(v/(1-.999**k))+1e-8)
            if lr:alpha=lr*(1-(k-1)/8000)**.5+1e-5
            else:
                gg=g@g
                if d@d>1e8*gg:d*=1e4*np.sqrt(gg/(d@d))
                if g@d > -1e-4*gg:d=-g
                alpha=min(.3,alpha*2)
                for _ in range(80):
                    if .5*mse(p+alpha*d,*tr)<=f+1e-4*alpha*(g@d):break
                    alpha*=.5
                else:raise ArithmeticError
            last=f;p=p+alpha*d;f,g=value_grad(p,*tr)
            out.append((root.name,seed,fold,name,k,f/f0,alpha,f>last+1e-12))
    return out
def make_plot():
    z=pd.read_csv(REPORT/'handoff.csv')
    fig,(a,c)=plt.subplots(1,2,figsize=(12,5.6))
    fig.subplots_adjust(left=.075,right=.964,top=.72,bottom=.19,wspace=.24)
    fig.text(.035,.90,'从相同的 PSO 终点出发，第一步会走多远？',fontsize=19,weight='bold')
    fig.text(.035,.813,'30 个配对起点，训练目标不含正则项。以切换时的训练 MSE 为 1，曲线表示各步比值的中位数。',color='#466071')
    panel(a,'前 100 步的相对训练误差（对数轴）','y');panel(c,'前 100 步中训练误差上升的次数','y')
    a.set_yscale('log')
    a.axhline(1,color='#406075',ls='--',lw=1)
    labs=['Adam 0.3','Adam 0.01','LSAdam']
    for j,(name,color) in enumerate(zip(labs,[red,blue,jade])):
        g=z[z.method==name]
        line=g.groupby('step').ratio.median()
        a.plot(line.index,line.values,lw=2,c=color,label=name)
        vals=g.groupby(['folder','fold','seed']).rise.sum().to_numpy()
        c.scatter(j+np.linspace(-.14,.14,len(vals)),vals,c=color,s=24,alpha=.58,edgecolor='none')
        c.hlines(np.median(vals),j-.24,j+.24,color=color,lw=3)
        u=g[g.step==1].ratio
        print(name,'median first',u.median(),'avg first',u.mean(),'up',sum(u>1),'rises mean / median',vals.mean(),np.median(vals))
    c.set_xticks(range(3),labs);c.set_xlim(-.55,2.55)
    a.legend(frameon=False,fontsize=10,loc='upper right')
    a.set_xlabel('局部更新步数')
    fig.text(.035,.031,'右图中每个点对应一条训练轨迹，横线标出中位数。LSAdam 使用下降方向检查与 Armijo 回溯。训练误差的下降不保证测试误差同步下降。',color='#466071',fontsize=9.4)
    saveplot(fig,'03_handoff')
if __name__=='__main__':
    tasks=[(ROOT/d,i,j) for d,ss in [('results',[101,202,303]),('replication',[404,505,606])] for i in ss for j in range(1,6)]
    rows=[]
    for t in tasks:rows.extend(handoff(t))
    z=pd.DataFrame(rows,columns=['folder','seed','fold','method','step','ratio','alpha','rise'])
    assert not z[z.method=='LSAdam'].rise.any()
    z.to_csv(REPORT/'handoff.csv',index=False,encoding='utf-8-sig')
    make_plot()
