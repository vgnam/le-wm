"""Make the L3 paired comparison from summary.json. Matplotlib only."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
BLUE, GOLD, GRAY, INK = '#0F4D92', '#B44A27', '#707982', '#1E2F40'


def render(summary):
    models = summary['models']
    keys = [k for k in ('k1','k2','k4','k8','k16','mixed','nano32','nano') if k in models]
    rows = [models[key] for key in keys]
    y = np.arange(len(rows), dtype=float)
    boundary = keys.index('mixed')
    y[boundary:] += .35
    baselines = {'mixed':'Mixed E', 'nano32':'Nano D32', 'nano':'Nano D64'}
    labels = [baselines.get(k, f'K = {k[1:]}') for k in keys]
    plt.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
                         'svg.fonttype':'none','pdf.fonttype':42,'font.size':15,'axes.linewidth':1.4,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                         'axes.edgecolor':'#909AA3','text.color':INK,'axes.labelcolor':INK,
                         'ytick.color':INK,'xtick.color':'#45596C'})
    fig, axs = plt.subplots(1, 3, figsize=(16, 7.4), gridspec_kw={'width_ratios':[1,1,1]})
    fig.subplots_adjust(left=.105, right=.97, bottom=.19, top=.755, wspace=.21)
    fig.text(.025, .93, 'Grid9 L3 Push', fontsize=25, fontweight='bold')
    fig.text(.025,.875,'50 bài  /  25 bước mỗi bài  /  5.200 đoạn validation  /  1 seed huấn luyện', fontsize=15)
    for i,(ax,title) in enumerate(zip(axs,('A   CEM liên tục','B   CEM rời rạc','C   Sai số sau 8 bước'))):
        ax.set_title(title,loc='left',pad=17,fontsize=17,fontweight='bold')
        ax.set_ylim(y[-1]+.6,-.65)
        ax.set_yticks(y,labels if not i else ['']*len(rows))
        ax.tick_params(axis='y',length=0,pad=10)
        ax.axhline(y[boundary]-.68,color='#B4BFC8',lw=1)
        ax.set_axisbelow(True)
        ax.grid(axis='x',lw=.8,color='#DFE5E9')
        if i < 2:
            ax.set_xlim(0,55)
            ax.set_xticks(range(0,51,10))
            ax.set_xlabel('Số bài giải được trên 50',labelpad=8)
            for j,(pos,row) in enumerate(zip(y,rows)):
                new = j < boundary
                if i == 0:
                    val, other = row['solved'],row.get('equal_solved')
                else:
                    cat = row['categorical']
                    val,other = cat['main']['solved'],cat.get('equal',{}).get('solved')
                if new and other is not None and j:
                    ax.plot([other,val],[pos,pos],lw=2.5,color='#A7BAC9',zorder=1)
                    ax.plot(other,pos,'o',ms=12,mfc='white',mec=GRAY,mew=1.8,zorder=2)
                color = BLUE if new else INK
                ax.plot(val,pos,'o' if new else 'D',ms=8,color=color,zorder=3)
                left = other is not None and other > val
                ax.text(val+(-1.8 if left else 1.8), pos, str(val), va='center',
                        ha='right' if left else 'left', fontsize=14, color=color, fontweight='bold')
                if new and other is not None and other != val:
                    ax.text(other+(1.8 if left else -1.8), pos, str(other), va='center',
                            ha='left' if left else 'right', color=GRAY, fontsize=13)
        else:
            x = np.array([r['all']['relative_rmse'][-1] for r in rows])
            ax.set_xlim(0,max(.65,x.max()+.13))
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_xlabel('RMSE so với giữ nguyên latent đầu',labelpad=8)
            for j,(pos,value) in enumerate(zip(y,x)):
                color = GOLD if j<boundary else INK
                ax.barh(pos,value,height=.42,color=color)
                ax.text(value+.013,pos,f'{value*100:.1f}%'.replace('.',','),va='center',fontsize=14)
    items = [Line2D([],[],marker=m, color=c, linestyle='none', markersize=10, markeredgewidth=1.7,
                    markerfacecolor=fill,label=label)
             for m,c,fill,label in [('o',BLUE,BLUE,'Theo mục tiêu'),('o',GRAY,'white','Trọng số bằng nhau trên cùng checkpoint'),
                                    ('D',INK,INK,'Baseline gốc')]]
    fig.legend(handles=items, loc='lower left', bbox_to_anchor=(.09,.009),frameon=False,ncol=3,fontsize=14)
    for suffix in ['pdf','svg','png']:
        fig.savefig(ROOT/f'comparison.{suffix}',dpi=300,facecolor='white')
    fig.savefig(ROOT/'preview.png',dpi=102,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    render(json.loads((ROOT/'summary.json').read_text()))
