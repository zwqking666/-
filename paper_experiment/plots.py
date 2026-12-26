"""Generate publication figures from audited CSV files."""
from audit import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':11,
'text.color':'#1a3247','xtick.color':'#40566b','ytick.color':'#284055','svg.fonttype':'path'})
ink='#1a3247';jade='#00786b';red='#b94c32';blue='#335fa6';grey='#70889b'
def panel(ax,title,axis='x'):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set_title(title,loc='left',pad=16,fontsize=13,weight='bold')
    ax.grid(axis=axis,color='#dce6eb',lw=.75)
    ax.set_axisbelow(True)
def saveplot(fig,name):
    for fmt in ['png','svg']:
        fig.savefig(REPORT/(name+'.'+fmt),dpi=165)
    plt.close(fig)
def plot():
    s=pd.read_csv(REPORT/'summary.csv',index_col=0)
    z=pd.read_csv(REPORT/'comparisons.csv',index_col=0)
    b=pd.read_csv(REPORT/'fold_rmse.csv')
    labels={OLD:'原 PSO–Adam','AS-PSO-LSAdam':'自适应 PSO–LSAdam','Short-Adam-noL2':'短程 PSO–Adam','Short-LSAdam-noL2':'短程 PSO–LSAdam','Short-Adam-L2':'短程 PSO–Adam + L2',
    MAIN:'短程 PSO–LSAdam + L2','LSAdam-L2':'LSAdam + L2','Adam-L2':'Adam + L2','LBFGS-L2':'L-BFGS + L2'}
    fig,(a,c)=plt.subplots(1,2,figsize=(12.8,6.45),gridspec_kw={'width_ratios':[1,1]})
    fig.subplots_adjust(top=.76,left=.204,right=.96,bottom=.168,wspace=.29)
    fig.text(.035,.91,'混凝土抗压强度预测   /   折外误差与计算成本',weight='bold',fontsize=19)
    fig.text(.035,.844,'两次按配方分组的五折交叉验证，每折三个初值。点对应全部折外预测，横线连接两次划分各自的结果。',color='#466071')
    panel(a,'折外 RMSE（MPa）');panel(c,'每折每个初值的平均耗时（秒，对数轴）')
    for ax in (a,c):ax.set_ylim(len(labels)-.35,-.65);ax.set_yticks(range(len(labels)))
    a.set_yticklabels(labels.values());c.set_yticklabels([]);c.set_xscale('log')
    low=s.loc[list(labels),['rmse_1','rmse_2']].min().min()-.13
    high=s.loc[list(labels),['rmse_1','rmse_2']].max().max()+.48
    a.set_xlim(low,high); a.xaxis.set_major_locator(MaxNLocator(6))
    c.set_xlim(.045,120);c.set_xticks([.1,1,10,100],['0.1','1','10','100'])
    for j,name in enumerate(labels):
        row=s.loc[name];color={OLD:red,MAIN:jade,'LBFGS-L2':blue}.get(name,grey)
        if name in (OLD,MAIN,'LBFGS-L2'):
            a.get_yticklabels()[j].set_color(color);a.get_yticklabels()[j].set_weight('bold')
        a.plot([row.rmse_1,row.rmse_2],[j,j],lw=2.2,marker='|',ms=8,color=color)
        a.scatter(row.rmse,j,s=50,c=color,zorder=4)
        a.text(max(row.rmse_1,row.rmse_2)+.055,j,f'{row.rmse:.2f}',va='center',color=color)
        c.hlines(j,.045,row.grid_seconds,lw=3,color=color)
        c.scatter(row.grid_seconds,j,c=color,s=56)
        c.text(row.grid_seconds*1.19,j,f'{row.grid_seconds:.2f}',va='center',color=color)
    fig.text(.035,.044,'耗时计入各方法的全部候选系数和相应搜索阶段。共用搜索轨迹按所需时长计入，计时受并行负载影响。横线表示两次划分的差异，并非置信区间。',fontsize=9.5,color='#466071')
    saveplot(fig,'01_performance')
    fig,(a,c)=plt.subplots(1,2,figsize=(13,6.1))
    fig.subplots_adjust(left=.072,right=.96,top=.758,bottom=.2,wspace=.65)
    fig.text(.035,.91,'短程 PSO–LSAdam + L2   /   分折复核与消融实验',fontsize=19,weight='bold')
    fig.text(.035,.84,'左图比较各折的平均误差。右图使用同一批配方的配对误差，负值表示短程 PSO–LSAdam + L2 的误差更低。',color='#466071')
    panel(a,'每折测试 RMSE（MPa）','y');panel(c,'折外 RMSE 差值（MPa）')
    for start in [0,5]:
        ids=np.arange(start,start+5)
        for name,color in [(OLD,red),(MAIN,jade)]:
            a.plot(ids,b[name].iloc[ids],'-o',lw=2,ms=6,color=color,label=labels[name] if not start else None)
    a.set_xticks(range(10),['A1','A2','A3','A4','A5','B1','B2','B3','B4','B5'])
    a.axvline(4.5,color='#a8b8c3',lw=1,ls='--')
    a.legend(frameon=False,fontsize=9,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.105))
    targets={OLD:'原 PSO–Adam','Short-LSAdam-noL2':'去掉 L2','Short-Adam-L2':'改用普通 Adam','RS-LSAdam-L2':'改用随机搜索','LSAdam-L2':'去掉 PSO','Short-LSAdam-long':'取消早停','Adam-L2':'Adam + L2','LBFGS-L2':'L-BFGS + L2'}
    c.set_yticks(range(len(targets)),targets.values());c.set_ylim(len(targets)-.45,-.55);c.axvline(0,color=ink,ls='--',lw=1)
    for j,name in enumerate(targets):
        u=z.loc[name]
        color=jade if u.hi<0 else red if u.lo>0 else grey
        c.errorbar(u.difference,j,xerr=[[u.difference-u.lo],[u.hi-u.difference]],fmt='o',color=color,lw=1.7,capsize=4)
    fig.text(.035,.035,'A、B 为同一数据的两次划分。区间由 428 个配方整组重抽样 10000 次得到，固定已训练模型，仅描述当前折外预测的不确定性。',color='#466071',fontsize=9.6)
    saveplot(fig,'02_ablation')
if __name__=='__main__':plot()
