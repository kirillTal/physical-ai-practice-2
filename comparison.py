"""Карта конечных расстояний по данным 50 эпизодов PandaPickCube."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

here = Path(__file__).resolve().parent
names = ["baseline","max_iters_500","box_target_strong","qpos_strong","gripper_off"]
def draw(folder):
    rows = []
    for name in names:
        with (folder / name / 'episodes.csv').open() as fh:
            data=list(csv.DictReader(fh))
        assert [int(e["seed"]) for e in data]==list(range(42,52))
        rows.append([float(e['distance_m'])*100 for e in data])
    ink,sub='#112d3a','#4c6371'
    fig = plt.figure(figsize=(12,4.8), facecolor='white')
    ax=fig.add_axes([.02,.03,.96,.94])
    ax.set(xlim=(-3.58,11.35),ylim=(-1.62,len(rows)+1.64))
    ax.axis('off')
    def label(x,y,t,size=11,c=ink,b=False,align='left'):
        ax.text(x,y,t,ha=align,va='center',fontsize=size,color=c,
                weight='bold' if b else 'normal',fontfamily='DejaVu Sans')
    top=len(rows)+1.12
    label(-3.43,top,'Расстояние от куба до цели в конце эпизода, см',17,ink,True)
    label(-3.43,top-.85,'Модель',11,sub,True)
    label(10.63,top-.85,'SR',11,sub,True,'center')
    for k in range(10):
        label(k+.5,top-.85,str(k+42),11,sub,True,'center')
    for j,row in enumerate(rows):
        y=len(rows)-1-j+.42
        label(-3.43,y,names[j],11,ink,True)
        for k,v in enumerate(row):
            bg,fg=('#ccede4','#105e52') if v<5 else ('#fce3d2','#8b3917')
            box=FancyBboxPatch((k+.036,y-.41),.928,.82,boxstyle='round,pad=0.0,rounding_size=0.085',
                               linewidth=0,facecolor=bg)
            ax.add_patch(box)
            label(k+.5,y,f'{v:.2f}'.replace('.',','),10,fg,False,'center')
        label(10.63,y,f'{sum(x<5 for x in row)}/10',12,ink,True,'center')
    label(-3.43,-.84,'Столбцы 42–51 соответствуют одинаковым начальным условиям для всех моделей.',11,sub)
    label(-3.43,-1.31,'Успех при расстоянии < 5 см',11,'#105e52',True)
    label(1.1,-1.31,'Промах при расстоянии ≥ 5 см',11,'#8b3917',True)
    fig.savefig(folder/'comparison.png',dpi=160)
    plt.close(fig)

if __name__ == '__main__':
    draw(here/'results')
