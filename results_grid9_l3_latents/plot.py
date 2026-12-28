"""Render the saved GX10 coordinates as a vector atlas and PNG figures."""
from pathlib import Path
import json
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
INK, MUTED, BLUE, RED = '#172E46', '#4D6279', '#135DA4', '#C64B21'
PAPER = '#F5F8FB'
models = [('nano','NanoJEPA  ·  D64'),('mixed','Mixed E  ·  D32')]
methods = [('pca','PCA'),('tsne','t-SNE'),('umap','UMAP')]
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'text.color':INK, 'axes.labelcolor':INK, 'axes.titleweight':'bold','font.size':13,
    'axes.titlelocation':'left', 'svg.fonttype':'none','pdf.fonttype':42,'axes.linewidth':1.3})
samples = np.load(DATA/'samples.npz')
labels = samples['labels'][samples['sample']]
metrics = json.loads((ROOT/'metrics.json').read_text())


def palette():
    # A continuous 2D color key. Same ordering as the simulator (row 0 is top).
    anchor = np.array([[to_rgb(c) for c in row] for row in [
        ['#13248C','#087DD0','#00B77F'],['#842CBE','#636380','#AAC40C'],
        ['#D71479','#E34427','#F7A400']]])
    p = np.linspace(0,2,9)
    w = np.maximum(0,1-np.abs(p[:,None]-np.arange(3)))
    return np.einsum('ia,jb,abc->ijc',w,w,anchor)


KEY = palette()


def canvas(num,title,subtitle):
    fig = plt.figure(figsize=(16,9), facecolor='white')
    fig.text(.036,.953,f'GRID9   /   L3 PUSH      •      {num}',color=BLUE,weight='bold',size=12)
    fig.text(.964,.953,f'EPOCH 30     /     SEED {seed}',ha='right',size=12,color=MUTED,weight='bold')
    fig.text(.035,.884,title,weight='bold',size=27)
    fig.text(.036,.842,subtitle,color=MUTED,size=14)
    return fig


def footer(fig,txt):
    fig.text(.036,.031,txt,size=12,color=MUTED)


def gridkey(fig,x,y,w,title):
    ax = fig.add_axes([x,y,w,w*16/9])
    ax.imshow(KEY,interpolation='nearest',origin='upper')
    ax.set_xticks([0,4,8])
    ax.set_yticks([0,4,8])
    ax.tick_params(length=0,labelsize=10,colors=MUTED,pad=3)
    ax.set_title(title,pad=9,size=12)
    ax.set_xticks(np.arange(.5,8),minor=True)
    ax.set_yticks(np.arange(.5,8),minor=True)
    ax.tick_params(which='minor',length=0)
    ax.grid(which='minor',color='white',linewidth=.6)
    for s in ax.spines.values():
        s.set_visible(False)


def panel(fig,x,y,w,h,points):
    ax=fig.add_axes([x,y,w,h],facecolor=PAPER)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    a=points.reshape(-1,2)
    center=(a.max(0)+a.min(0))/2
    extent=np.array([16*w,9*h])
    half=extent * (np.ptp(a,axis=0)/extent).max() * .54
    ax.set_xlim(center[0]-half[0],center[0]+half[0])
    ax.set_ylim(center[1]-half[1],center[1]+half[1])
    return ax


def points(ax,z,labels,size=12):
    ax.scatter(*z.T,c=KEY[labels[:,0],labels[:,1]],s=size,alpha=.86,edgecolors='none')


def number(v,n=2):
    return f'{v:.{n}f}'.replace('.',',')


def save(fig,name):
    pdf.savefig(fig)
    fig.savefig(OUT/f's{seed}_{name}.png',dpi=300)
    plt.close(fig)


def overview(block=False, control=False):
    cell='khối' if block else 'agent'
    if control:
        fig=canvas('05  /  ĐỐI CHỨNG','Mixed E khi đổi cách đo khoảng cách',
            'Cùng 1.000 trạng thái và cùng khởi tạo cho t-SNE. PCA giữ nguyên ở cả hai hàng để làm mốc.')
        rows=[('mixed_euclid','Euclidean'),('mixed','Geodesic')]
    else:
        fig=canvas('02  /  VỊ TRÍ KHỐI' if block else '01  /  SO SÁNH HAI MODEL',
            'Latent phân nhóm theo vị trí khối như thế nào?' if block else 'Cấu trúc latent theo vị trí agent',
            f'Cùng 1.000 trạng thái validation. Mỗi chấm là một trạng thái, màu biểu thị ô của {cell} trên lưới 9 × 9.')
        rows=models
    for j,(method,title) in enumerate(methods):
        x=.036+j*.243
        fig.text(x,.775,title,weight='bold',size=17)
        for i,(key,label) in enumerate(rows):
            y=.449-i*.355
            z=coords[key+'_'+method]
            ax=panel(fig,x,y,.232,.31,z)
            points(ax,z,labels[:,2:] if block else labels[:,:2],17)
    for i,(key,label) in enumerate(rows):
        fig.text(.774,.728-.355*i,label,weight='bold',size=15)
        if control:
            value=metrics['mixed']['seeds'][seed-1]['overlap']
            txt=('Khoảng cách trong tọa độ gốc' if not i else 'Độ dài trên tích của 8 manifold')
        else:
            st=metrics[key]['seeds'][seed-1]['nn']['block' if block else 'agent']
            txt=(number(st['exact']*100,1)+'% cùng ô khối' if block else number(st['man_hops'])+' ô đến agent lân cận')
        fig.text(.774,.688-.355*i,txt,va='top',color=MUTED,size=12)
    if control:
        fig.text(.774,.18,number(100*value,2)+'% trùng nhau',size=15,weight='bold',color=BLUE)
        fig.text(.774,.14,'trong 10 láng giềng gần nhất',size=11,color=MUTED)
    else:
        fig.text(.774,.201,'10 láng giềng gần nhất',weight='bold',size=12)
        fig.text(.774,.17,'Đo trước phép chiếu trên 1.703\ntrạng thái khác nhau. Khoảng\ncách theo số ô là Manhattan.',size=11,va='top',color=MUTED,linespacing=1.4)
    gridkey(fig,.809,.449,.098,'Ô của '+cell)
    footer(fig,'Hàng tăng từ trên xuống, cột tăng từ trái sang phải. Mỗi bản đồ có hệ trục riêng. Chỉ so sánh cách các màu tụ lại trong từng ô hình.')
    save(fig,'metric' if control else ('block' if block else 'agent'))


def components(method,label):
    fig=canvas('03  /  TÁM THÀNH PHẦN',f'Mixed E theo từng block   ·   {label}',
        'Mỗi block gồm 4 chiều. Màu biểu thị vị trí khối. Số ô bên phải là khoảng cách Manhattan trung bình tới 10 láng giềng trong latent 4D.')
    for i,b in enumerate(metrics['mixed']['seeds'][seed-1]['blocks']):
        x=.036+(i%4)*.205
        y=.459-(i//4)*.365
        z=coords[f'b{i}_{method}']
        ax=panel(fig,x,y,.193,.302,z)
        points(ax,z,labels[:,2:],9)
        fig.text(x,y+.316,f'B{i+1}    κ {b["k"]:+.4f}'.replace('.',','),size=13,weight='bold',
                 color=BLUE if b['k']<0 else RED)
        fig.text(x+.193,y+.316,number(b['block']['man_hops'])+' ô',ha='right',size=12,color=MUTED)
    gridkey(fig,.866,.511,.095,'Ô của khối')
    for y,col,t in [(.407,BLUE,'κ âm'),(.351,RED,'κ dương')]:
        fig.text(.866,y,t,weight='bold',size=14,color=col)
    fig.text(.866,.26,'Gộp 8 block',size=12,weight='bold')
    v=metrics['mixed']['seeds'][seed-1]['nn']['block']['man_hops']
    fig.text(.866,.204,number(v)+' ô',size=18,weight='bold',color=BLUE)
    footer(fig,'Số ô càng thấp, vị trí khối của các láng giềng càng gần nhau. Từng block được chiếu riêng. Dấu của κ chưa xác định vai trò của block.')
    save(fig,'blocks_'+method)


def rollout(method,label):
    fig=canvas('04  /  ROLLOUT',f'Latent dự đoán và latent từ ảnh thật   ·   {label}',
        '160 đoạn hành động. Mỗi đoạn bắt đầu từ một ảnh thật, sau đó predictor tự dự đoán liên tục. Mỗi hàng dùng chung một phép chiếu.')
    fig.text(.036,.781,'●  Ảnh thật',size=13,color=BLUE,weight='bold')
    fig.text(.145,.781,'×  Dự đoán',size=13,color=RED,weight='bold')
    fig.text(.25,.781,'Đoạn xám nối từng cặp cùng thời điểm.',size=12,color=MUTED)
    fig.text(.964,.781,'Tỷ lệ lỗi so với giữ nguyên latent đầu   ↓',size=13,ha='right',weight='bold')
    for i,(key,name) in enumerate(models):
        y=.421-i*.337
        fig.text(.036,y+.15,name.split('  ·')[0],weight='bold',size=14)
        fig.text(.036,y+.112,name.split('·  ')[1],size=12,color=MUTED)
        arr=coords[key+'_roll_'+method]
        for j,h in enumerate((1,2,4,8)):
            x=.148+j*.207
            ax=panel(fig,x,y,.196,.28,arr)
            real,pred=arr[:,:,j]
            ax.add_collection(LineCollection(np.stack([real,pred],1),colors='#738CA6',alpha=.42,linewidths=.65))
            ax.scatter(*real.T,s=22,c=BLUE,edgecolors='none',alpha=.80)
            ax.scatter(*pred.T,s=19,c=RED,marker='x',linewidths=1.05,alpha=.88)
            fig.text(x,y+.292,f'{h} bước',weight='bold',size=13)
            ratio=metrics[key]['seeds'][seed-1]['ratios']['all'][j]
            fig.text(x+.196,y+.292,number(ratio*100,1)+'%',ha='right',color=MUTED,size=13)
    footer(fig,'Tỷ lệ lỗi đo bằng RMSE trong latent gốc trên 5.200 đoạn. Độ dài đường nối trên hình 2D có thể bị biến dạng bởi phép chiếu.')
    save(fig,'roll_'+method)


if __name__=='__main__':
    for seed in map(int,sys.argv[1:] or [1,2,3]):
        coords=dict(np.load(DATA/f'coords{seed}.npz'))
        with PdfPages(ROOT/f'L3_seed{seed}.pdf',metadata={'Title':f'Grid9 L3 Push • Mixed E và NanoJEPA • Seed {seed}'}) as pdf:
            overview()
            overview(True)
            for method,label in methods:
                components(method,label)
            for method,label in methods:
                rollout(method,label)
            overview(True,True)
        print('Rendered', seed,flush=True)
