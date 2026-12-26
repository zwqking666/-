from pathlib import Path
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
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
D=here/'review_data'
ink='#193954'
z=pd.read_csv(D/'swarm.csv')
fig,a=plt.subplots(figsize=(3.58,2.06))
grid(a)
for key,c,label,ls in [('train',green,'训练集','-'),('val',blue,'验证集','--')]:
    g=z[z.gen>0].groupby('gen')['norm_'+key+'_mse'].quantile([.25,.5,.75]).unstack()
    a.fill_between(g.index,g[.25],g[.75],color=c,lw=0,alpha=.14)
    a.plot(g.index,g[.5],ls,color=c,label=label)
    a.scatter([1500,4000],g.loc[[1500,4000],.5],c=c,s=13,zorder=4)
a.set(xlim=(0,4100),ylim=(.05,.33),xticks=[100,1000,2000,3000,4000],xlabel='原粒子群迭代代数',ylabel='标准化均方误差')
a.axvline(1500,c=gray,lw=.75,ls=':')
a.text(1410,.295,'第 1500 代',ha='right',color=gray,fontsize=7.5)
a.legend(ncol=2,loc='upper right',borderaxespad=.25,columnspacing=.9,handlelength=1.5)
save(fig,'swarm')
z=pd.read_csv(D/'step_checks.csv').sum(numeric_only=True)
fig,axes=plt.subplots(1,2,figsize=(7.15,1.87),gridspec_kw={'wspace':.24})
for a,key,n,col,lab in zip(axes,['j','h'],[5,10],[green,blue],['(a) 每步拒绝的试探次数 $j_k$','(b) 接受步长对应的指数 $h_k$']):
    y=np.array([z[key+str(i)] for i in range(n)])
    y=np.r_[y,z.updates-y.sum()]*100/z.updates
    a.bar(range(n+1),y,color=col,width=.66)
    a.set(xticks=range(n+1),xticklabels=[str(i) for i in range(n)]+['≥'+str(n)],xlabel=lab,ylabel='更新占比（%）',ylim=(0,54 if n==5 else 30))
    for i,v in enumerate(y):
        a.annotate(f'{v:.1f}',(i,v),xytext=(0,2),textcoords='offset points',ha='center',fontsize=7,color=ink)
    grid(a)
save(fig,'depth')
p=pd.read_csv(D/'pred.csv')
fig,aa=plt.subplots(1,3,figsize=(7.25,2.06),gridspec_kw={'wspace':.39,'width_ratios':[1,1,1.15]})
a=aa[2]
for b,name,col,lab,hdr in zip(aa[:2],['PSO-Adam','Short-LSAdam-L2'],[red,green],['原方案','主方案'],['(a) 原 PSO–Adam','(b) 短程正则化方案']):
    h=p[p.method==name];err=np.sort(abs(h.actual-h.predicted))
    b.scatter(h.actual,h.predicted,color=col,lw=0,s=2,alpha=.22)
    b.plot([-4,86],[-4,86],ls='--',lw=.95,color=ink)
    b.set(xlim=(-5,87),ylim=(-15,97),xticks=np.arange(0,81,20),yticks=np.arange(0,81,20),ylabel='预测值（MPa）',xlabel='实测值（MPa）\n'+hdr)
    b.text(.05,.95,'RMSE = %.3f'%np.sqrt(np.mean(err**2)),transform=b.transAxes,va='top',color=ink,fontsize=7.4)
    a.step(err,np.arange(1,len(err)+1)/len(err)*100,where='post',color=col,label=lab,linestyle='--' if col==red else '-')
    a.scatter([5,10],[(err<=v).mean()*100 for v in [5,10]],s=13,c=col,zorder=5)
for v in [5,10]:a.axvline(v,c=gray,lw=.6,ls=':')
a.legend(loc='lower right',borderaxespad=.25)
a.set(xlim=(0,25),ylim=(0,103),yticks=range(0,101,20),ylabel='累计比例（%）',xlabel='绝对误差（MPa）\n(c) 绝对误差经验分布')
for b in aa:grid(b)
save(fig,'pred')
t=pd.read_csv(here/'data'/'summary.csv',index_col=0) if (here/'data').exists() else pd.read_csv(here.parent/'paper_experiment'/'paper'/'summary.csv',index_col=0)
fig,a=plt.subplots(figsize=(3.55,2.25))
a.set_xscale('log')
a.scatter(t.grid_nf,t.rmse,s=16,c='#91a8bd',ec='white',lw=.4)
for name,label,x,y,c in [('PSO-Adam','原 PSO–Adam',2.2e4,7.48,red),('LBFGS-L2','正则化 L-BFGS',400,7.38,ink),('Short-LSAdam-L2','主方案',1.35e4,7.12,green),('VP-LSAdam','变量投影 LSAdam',390,6.35,blue),('Short-LSAdam-long','取消早停',2.9e4,6.35,gray)]:
    r=t.loc[name]
    a.scatter(r.grid_nf,r.rmse,color=c,s=29,ec='white',lw=.55,zorder=3)
    a.annotate(label,(r.grid_nf,r.rmse),xytext=(x,y),ha='left',va='center',arrowprops=dict(arrowstyle='-',color=c,lw=.65),color=c,fontsize=7.5)
a.set(xlim=(300,5e5),ylim=(6.23,7.95),xticks=[1e3,1e4,1e5],yticks=[6.5,7,7.5],xlabel='含选参的平均前向求值次数（对数刻度）',ylabel='折外 RMSE（MPa）')
a.xaxis.set_minor_locator(NullLocator())
grid(a,'both')
save(fig,'cost')
