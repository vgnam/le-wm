"""Render a paired comparison of final L3 checkpoints, including individual seeds."""

import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

DIR = Path(__file__).resolve().parent
model = json.loads((DIR/'summary.json').read_text())['models']
palette = {'mixed':('#80629E','Mixed E · D32','s'),
           'product':('#0F5797','Predictor mới · D32','o'),
           'nano':('#237E70','NanoJEPA · D64','^')}
ink, muted = '#162E47','#526477'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
                     'font.size':13,'text.color':ink,'axes.labelcolor':muted,'axes.titlecolor':ink,
                     'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'svg.fonttype':'none',
                     'axes.edgecolor':'#AEBBC9','pdf.fonttype':42})


def pct(x):
    return f'{x*100:.1f}%'.replace('.',',')


fig, axes = plt.subplots(2,2,figsize=(14,9.6))
fig.subplots_adjust(left=.082,right=.97,top=.80,bottom=.133,wspace=.21,hspace=.51)
fig.text(.036,.949,'GRID9   /   L3 PUSH      •      EPOCH 30      •      3 SEED',color='#0F5797',weight='bold')
fig.text(.035,.893,'Dự đoán nhiều bước và khả năng đẩy khối đến đích',weight='bold',size=23)
handles=[Line2D([],[],color=c,label=label,marker=mark,lw=2.5,markersize=8)
         for c,label,mark in palette.values()]
fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.025,.854),frameon=False,ncol=3)
for ax in axes.flat:
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=7)
    ax.grid(axis='y',color='#DDE5EF',linewidth=1)
for ax,subset,title in [(axes[0,0],'all','A    Sai số rollout trên toàn bộ 5.200 đoạn'),
                        (axes[0,1],'push','B    Sai số khi khối đã di chuyển')]:
    ax.set_title(title,loc='left',size=15,weight='bold',pad=10)
    ax.set_xticks(range(4),['1 bước','2 bước','4 bước','8 bước'])
    ax.set_xlim(-.16,3.7)
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    endpoints=[]
    for key,(color,_,marker) in palette.items():
        y=np.array(model[key]['rollout'][subset]['err'])
        ax.fill_between(range(4),y.min(0),y.max(0),color=color,alpha=.11)
        ax.plot(y.mean(0),color=color,marker=marker,lw=2.6,markersize=7)
        endpoints.append((y[:,-1].mean(),color))
    ymax=max(.60,max(t[0] for t in endpoints)*1.22)
    ax.set_ylim(0,ymax)
    prev=0
    for v,col in sorted(endpoints):
        prev=max(prev+.09*ymax,v)
        ax.text(3.12,prev,pct(v),va='center',color=col,weight='bold',size=12)

for ax,policy in [(axes[1,0],False),(axes[1,1],True)]:
    title='D    Thành công với CEM gốc ↑' if policy else 'C    Xếp hạng 400 chuỗi hành động · Spearman ↑'
    ax.set_title(title,loc='left',size=15,weight='bold',pad=11)
    if policy:
        ax.set_xticks(range(3),['Mixed E','Predictor mới','NanoJEPA'])
        ax.set_ylim(0,1.15)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    else:
        ax.set_xticks(range(3),['CEM liên tục','Bước rời rạc','Ảnh cuối thật'])
        ax.axhline(0,color='#ACBAC7',lw=1)
        ax.set_ylim(-.11,.82)
    for j,(k,(c,_,mark)) in enumerate(palette.items()):
        if policy:
            scores=np.array([[r['success_rate'] for r in model[k]['checkpoints']]])
            x=np.array([j])
        else:
            scores=np.array([model[k]['ranking'][mode]['spearman'] for mode in ('planner','discrete','real')])
            x=np.arange(3)+(j-1)*.275
        avg=scores.mean(1)
        ax.bar(x,avg,width=.58 if policy else .245,color=c,alpha=.83)
        for i,(pos,row) in enumerate(zip(x,scores)):
            ax.scatter(pos+np.array([-1,0,1])*(.085 if policy else .044),row,
                       marker=mark,s=36,color=c,edgecolor='white',linewidth=.8,zorder=3)
            txt=pct(avg[i]) if policy else f'{avg[i]:.2f}'.replace('.',',')
            ax.text(pos,max(max(row),0)+.038,txt,ha='center',color=c,weight='bold',size=12 if policy else 10.5)
fig.text(.036,.053,'A–B    RMSE tương đối so với giữ nguyên latent đầu, thấp hơn tốt hơn. Dải màu thể hiện khoảng từ seed thấp nhất đến cao nhất.',
         size=11.5,color=muted)
fig.text(.036,.024,'C–D    Cột là trung bình, mỗi điểm là một seed. Cùng 50 bài, CEM 200 mẫu × 5 vòng, horizon 8 và ngân sách 25 bước.',
         size=11.5,color=muted)
for ext in ['png','pdf','svg']:
    fig.savefig(DIR/f'comparison.{ext}',dpi=300)
