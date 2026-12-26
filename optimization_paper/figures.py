"""Rebuild the vector figures from sibling paper_experiment. XeLaTeX uses the supplied PDFs directly."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
data=here.parent/'paper_experiment'
sys.path.insert(0,str(data))
from solvers import *
import pandas as pd
import matplotlib as m
m.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullLocator
m.rcParams.update({'font.family':['Microsoft YaHei','Times New Roman'],'pdf.fonttype':42,'mathtext.fontset':'stix','font.size':8.5,'axes.linewidth':.55,'axes.edgecolor':'#76818c','axes.labelpad':2,'xtick.major.pad':2,'ytick.major.pad':2,'xtick.major.size':2.4,'ytick.major.size':2.4,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'legend.frameon':False,'legend.fontsize':7.7,'lines.linewidth':1.25})
green,red,blue,gray='#006f68','#b84326','#285794','#526477'
def save(fig,name):
    fig.savefig(here/'figures'/(name+'.pdf'),bbox_inches='tight',pad_inches=.028)
    plt.close(fig)
def grid(ax,d='y'):
    ax.grid(axis=d,c='#dce4e9',lw=.45)
    ax.set_axisbelow(True)
s.OUT=data/'results'/'1'
(tr,_),_=s.inputs()
p=np.load(s.OUT/'swarm_101.npz')['weights'][-1];f,g=value_grad(p,*tr)
d=-g/(abs(g)+1e-8)
fn=lambda t:mse(p+t*d,*tr)/(2*f)
xx=np.linspace(0,.0055,230)
fig,a=plt.subplots(figsize=(3.22,1.82))
grid(a)
a.plot(1e3*xx,1e3*(np.array([fn(t) for t in xx])-1),c=blue)
a.plot(1e3*xx,1e3*1e-4*xx*(g@d)/f,ls='--',c=gray)
for j,c,tx,ty,lab in [(6,red,1.4,2.28,'第 6 次回溯，拒绝'),(7,green,3.37,-.78,'第 7 次，接受')]:
    t=.3/2**j; y=1e3*(fn(t)-1)
    a.plot(1000*t,y,'o',ms=4.5,color=c)
    a.annotate(lab,(1000*t,y),xytext=(tx,ty),color=c,arrowprops=dict(arrowstyle='-',lw=.6,color=c),fontsize=7.5)
a.text(.13,.18,'Armijo 上界',fontsize=7.4,color=gray)
a.set(xlim=(0,5.5),ylim=(-1.24,3.9),xlabel=r'试探步长 $\alpha$（$\times 10^{-3}$）',ylabel=r'相对变化（$\times 10^{-3}$）')
save(fig,'ray')
pdir=data/'paper'
z=pd.read_csv(pdir/'handoff.csv')
fig,(a,b)=plt.subplots(1,2,figsize=(7.06,1.99),gridspec_kw={'wspace':.32})
grid(a);grid(b)
a.set_yscale('log')
a.axhline(1,color=gray,lw=.65,ls=':')
for j,(lab,c,ls) in enumerate([('Adam 0.3',red,'-'),('Adam 0.01',blue,'--'),('LSAdam',green,'-.')]):
    q=z[z.method==lab]
    med=q.groupby('step').ratio.median()
    a.plot(med.index,med,c=c,ls=ls,label=lab)
    vals=q.groupby(['folder','fold','seed']).rise.sum().values
    b.scatter(j+np.linspace(-.17,.17,len(vals)),vals,c=c,alpha=.62,s=8,edgecolors='none')
    b.hlines(np.median(vals),j-.28,j+.28,lw=1.5,color=c)
a.legend(loc='upper right');a.set(xlim=(-2,101),ylim=(.64,41),yticks=[1,2,5,10,20,40],ylabel='训练 MSE / 交接时 MSE',xlabel='(a) 局部更新步数')
a.yaxis.set_major_formatter(ScalarFormatter());a.yaxis.set_minor_locator(NullLocator())
b.set(xticks=[0,1,2],xticklabels=['Adam 0.3','Adam 0.01','LSAdam'],ylabel='训练误差上升次数',xlabel='(b) 每个起点的前 100 步',xlim=(-.48,2.48),ylim=(-1,23))
save(fig,'handoff')
main='Short-LSAdam-L2';orig='PSO-Adam'
bdf=pd.read_csv(pdir/'fold_rmse.csv')
fig,a=plt.subplots(figsize=(3.29,1.83));grid(a)
for j in range(2):
    ids=np.arange(j*5,j*5+5)
    for name,c,mc,ls,lab in [(orig,red,'s','--','原 PSO–Adam'),(main,green,'o','-','短程正则化方案')]:
        a.plot(ids,bdf[name].iloc[ids],ls,marker=mc,c=c,ms=3.4,label=lab if not j else None)
a.axvline(4.5,ls=':',lw=.8,color=gray)
a.set(xticks=range(10),xticklabels=[x+str(i) for x in 'AB' for i in range(1,6)],ylim=(5.25,8.95),yticks=[5.5,6.5,7.5,8.5],ylabel='测试 RMSE（MPa）')
a.legend(loc='upper center',ncol=2,handlelength=1.6,columnspacing=.95,borderpad=.1)
save(fig,'fold')
tab=pd.read_csv(pdir/'comparisons.csv',index_col=0)
fig,a=plt.subplots(figsize=(3.2,2.32));grid(a,'x')
a.axvline(0,ls='--',lw=.8,color=gray)
names={orig:'原方法','Short-LSAdam-noL2':'去掉正则项','Short-Adam-L2':'普通 Adam','RS-LSAdam-L2':'随机搜索','LSAdam-L2':'去掉 PSO','Short-LSAdam-long':'取消早停','Adam-L2':'正则化 Adam','LBFGS-L2':'正则化 L-BFGS','VP-LSAdam':'变量投影 LSAdam'}
for j,n in enumerate(names):
    v=tab.loc[n];c=green if v.hi<0 else red if v.lo>0 else blue
    a.errorbar(v.difference,j,xerr=[[v.difference-v.lo],[v.hi-v.difference]],fmt='o',ms=3.3,c=c,capsize=2,lw=.9)
a.set(yticks=range(len(names)),yticklabels=names.values(),ylim=(8.6,-.6),xticks=[-1.2,-.8,-.4,0,.4],xlim=(-1.23,.42),xlabel='主方案与对照的 RMSE 差值（MPa）')
save(fig,'ci')
# Curves for a fixed regularization setting, all runs without early termination.
ys=[]
for folder,seeds in [('results',[101,202,303]),('replication',[404,505,606])]:
    for fold in range(1,6):
        base=data/folder/str(fold)
        sd=np.load(base/'dataset.npz')['sd'][-1]
        for seed in seeds:
            log=np.load(base/f'fit_{seed}.npz')['Short-LSAdam-long_0.001_curve']
            ys.append(np.column_stack([log[:,0],log[:,1],np.sqrt(log[:,2:4])*sd,log[:,4],log[:,5]]))
Y=np.stack(ys);X=Y[0,:,0]
fig,(a,b)=plt.subplots(1,2,figsize=(7.08,1.93),gridspec_kw={'wspace':.29})
for ax in [a,b]:
    grid(ax)
    ax.set_xscale('log');ax.set_xlim(25,4000);ax.set_xticks([25,100,400,1000,4000]);ax.xaxis.set_major_formatter(ScalarFormatter());ax.xaxis.set_minor_locator(NullLocator())
for ax,k,c,n,ls in [(a,4,blue,'梯度范数','-'),(b,2,green,'训练集','-'),(b,3,red,'验证集','--')]:
    l,mid,u=np.percentile(Y[:,:,k],[25,50,75],axis=0)
    ax.fill_between(X[1:],l[1:],u[1:],color=c,alpha=.13,lw=0)
    ax.plot(X[1:],mid[1:],ls=ls,c=c,label=n,lw=1.15)
a.set_yscale('log');a.set_ylabel(r'梯度范数 $\|\nabla F_\lambda\|_2$');a.set_xlabel('(a) 局部更新步数')
b.set_ylabel('RMSE（MPa）');b.set_xlabel('(b) 局部更新步数');b.legend(ncol=2,loc='upper center',borderpad=.1);b.set_ylim(top=8.2)
save(fig,'convergence')
print(np.median(Y[:,[1,20,40,160],:],axis=0))
