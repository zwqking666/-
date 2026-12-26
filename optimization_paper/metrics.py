from pathlib import Path
import pandas as pd
df=pd.read_csv('../paper_experiment/paper/summary.csv',index_col=0)
order=[
('GD','普通梯度下降'),('Adam-0.01','Adam，初始系数 0.01'),('PSO-Adam','原 PSO--Adam'),('PSO1500-LSAdam','固定 1500 代 PSO--LSAdam'),('AS-PSO-LSAdam','自适应 PSO--LSAdam'),
('Adam-stop','Adam，早停'),('Adam-L2','Adam，正则化'),('LSAdam-L2','LSAdam，正则化'),('LBFGS-L2','L-BFGS，正则化'),('AS-LSAdam-L2','自适应 PSO--LSAdam，局部正则化'),
('Short-Adam-noL2','短程 PSO--Adam'),('Short-LSAdam-noL2','短程 PSO--LSAdam'),('Short-Adam-L2','短程 PSO--Adam，正则化'),('Short-LSAdam-L2','短程 PSO--LSAdam，正则化（主方案）'),('Short-LSAdam-long','主方案取消早停'),('RS-LSAdam-L2','随机搜索--LSAdam，正则化'),
('VP-LSAdam','变量投影 LSAdam'),('VP-LBFGS','变量投影 L-BFGS'),('Short-VP-Adam','短程 PSO--变量投影 Adam'),('Short-VP-LSAdam','短程 PSO--变量投影 LSAdam'),('Short-VP-LBFGS','短程 PSO--变量投影 L-BFGS'),('RS-VP-LSAdam','随机搜索--变量投影 LSAdam')]
assert {x for x,y in order}==set(df.index)
with open('metrics.tex','w',encoding='utf8') as out:
 for j,(key,name) in enumerate(order):
    if j in (5,10,16): print(r'\midrule',file=out)
    row=df.loc[key]
    cells=[name]+[f'{row[k]:.3f}' for k in ['rmse_1','rmse_2','rmse','mae']]+[f'{row.r2:.4f}',f'{row.grid_nf:.0f}',f'{row.grid_seconds:.3f}']
    if key=='Short-LSAdam-L2':cells=[r'\textcolor{jade}{\textbf{'+v+'}}' for v in cells]
    print(' & '.join(cells)+r' \\',file=out)
