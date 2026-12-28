"""Show both the level means and the three individual training seeds."""
import json

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from compare import ROOT, MODELS, NAMES


def pct(v):
    return f'{v:.1f}%'.replace('.',',')


def render(data):
    mpl.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
                         'svg.fonttype':'none', 'pdf.fonttype':42, 'font.size':14, 'axes.linewidth':1.4,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                         'axes.edgecolor':'#A7B1BB','text.color':'#1E2F40','axes.labelcolor':'#1E2F40',
                         'ytick.color':'#1E2F40','xtick.color':'#546979'})
    colors = ['#0F4D92','#00786D','#AA482A','#67488C']
    titles = ['K = 1  ·  1,3M', 'K = 2  ·  1,3M','NanoJEPA  ·  1,3M','NanoJEPA  ·  4M']
    fig, axs = plt.subplots(1,4,figsize=(16.2,7.8))
    fig.subplots_adjust(left=.135,right=.928,top=.746,bottom=.184,wspace=.45)
    fig.text(.024,.929,'Grid9  /  Tỷ lệ giải được bài theo level',fontsize=24,fontweight='bold')
    fig.text(.024,.873,'CEM rời rạc, trọng số bằng nhau     •     50 bài mỗi level     •     3 seed huấn luyện     •     Tối đa 25 bước',fontsize=15)
    y = np.array([0.,1.4,2.4,3.4,4.4,5.4,6.4])
    for i,(model,ax,color,title) in enumerate(zip(MODELS,axs,colors,titles)):
        row = data['models'][model]
        scores = np.asarray(row['solved_by_level_seed'],float)*2
        scores = np.vstack([scores.mean(0),scores])
        ax.set_title(title,loc='center',pad=12,fontsize=16,color=color,fontweight='bold')
        ax.set_ylim(6.93,-.57)
        ax.set_xlim(0,100)
        ax.set_xticks([0,25,50,75,100], labels=['0','25','50','75','100'])
        ax.set_yticks(y, labels=['Trung bình', *NAMES] if i==0 else ['']*len(y))
        if i == 0:
            ax.get_yticklabels()[0].set_weight('bold')
        ax.tick_params(axis='y',length=0,pad=13)
        ax.tick_params(axis='x',length=3,pad=6,labelsize=12)
        ax.set_axisbelow(True)
        ax.grid(axis='x',lw=.75,color='#DDE5ED')
        ax.axhline(.68,lw=1.1,color='#B9C3CD',xmax=1.31,clip_on=False)
        for j,(pos,values) in enumerate(zip(y,scores)):
            ax.plot([min(values),max(values)],[pos,pos],lw=2,color=color,zorder=1,alpha=.58)
            ax.scatter(values, [pos]*3, s=38, color='white',edgecolor=color,lw=1.5,zorder=2,clip_on=False)
            ax.scatter([values.mean()],[pos],s=110 if not j else 77,color=color,marker='D',zorder=3,clip_on=False)
            ax.text(1.065,pos,pct(values.mean()),transform=ax.get_yaxis_transform(),
                    fontsize=15 if not j else 13,va='center',fontweight='bold' if not j else 'normal',
                    color=color if not j else '#1E2F40')
    items = [Line2D([],[],marker='D',color='#244969',ls='none',markersize=8,label='Trung bình 3 seed'),
             Line2D([],[],marker='o',mfc='white',mec='#244969',color='#8B9CAC',lw=2,
                    markersize=8,label='Từng seed và khoảng thấp nhất – cao nhất')]
    fig.legend(handles=items,loc='lower left',bbox_to_anchor=(.12,.024),frameon=False,ncol=2,fontsize=14)
    for suffix in ['pdf','svg','png']:
        fig.savefig(ROOT/f'grid9.{suffix}',dpi=300,facecolor='white')
    fig.savefig(ROOT/'preview.png',dpi=100,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    render(json.loads((ROOT/'summary.json').read_text()))
