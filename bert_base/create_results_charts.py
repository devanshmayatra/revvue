"""Render presentation charts from saved validation results (PNG and SVG)."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import to_rgb

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'results/bert_base'
OUT = ROOT / 'charts'
OUT.mkdir(parents=True, exist_ok=True)
NAMES = ['E1_base_last2_weighted', 'E2_base_last4_weighted',
         'E3_base_full_weighted', 'E4_base_full_unweighted']
R = [json.loads((DATA / name / 'evaluation.json').read_text()) for name in NAMES]
WHITE, MUTED, GREEN, TEAL = '#edf0eb', '#94a69b', '#7bd750', '#38c6a5'
ORANGE, PURPLE, BLUE = '#ffa653', '#aa8bef', '#45b5ff'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': WHITE,
                     'font.size': 14, 'svg.fonttype': 'none'})


def canvas(title, subtitle):
    fig = plt.figure(figsize=(16, 9), dpi=160, facecolor='#0a100d')
    bg = fig.add_axes([0, 0, 1, 1], zorder=0)
    x, y = np.meshgrid(np.linspace(0, 1, 1000), np.linspace(0, 1, 563))
    glow = np.exp(-((x-1.08)**2/.22 + (y+.1)**2/.35))
    a, b = np.array(to_rgb('#0a100d')), np.array(to_rgb('#1b5533'))
    bg.imshow(a + glow[..., None]*(b-a), origin='lower', extent=[0, 1, 0, 1], aspect='auto')
    bg.axis('off')
    fig.text(.048, .902, title, fontsize=29, va='center')
    fig.text(.05, .846, subtitle, color=MUTED, fontsize=13)
    fig.text(.05, .038, 'BERT-Base  /  Validation results  /  216,930 reviews', color=MUTED, fontsize=10)
    return fig


def panel(fig, x, y, w, h, heading, body, color=GREEN, big=False):
    fig.add_artist(FancyBboxPatch((x,y), w,h, boxstyle='round,pad=0.009,rounding_size=0.012',
        transform=fig.transFigure, facecolor='#121b16', edgecolor='#2b3a31', linewidth=1.2))
    fig.text(x+.018, y+h-.022, heading, fontsize=30 if big else 18,
             weight='bold', color=color, va='top')
    fig.text(x+.018, y+.018, body, fontsize=14, va='bottom', linespacing=1.6)


def save(fig, name):
    for ext in ['png', 'svg']:
        fig.savefig(OUT / f'{name}.{ext}', dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def comparison():
    scores = np.array([r['validation_metrics']['macro_f1']*100 for r in R])
    fig = canvas('BERT-Base / full fine-tuning without weights leads',
                 'Four experiments · same data splits · best checkpoint per configuration')
    fig.text(.05, .748, 'Validation macro-F1 (%)', weight='bold', fontsize=16)
    ax = fig.add_axes([.225,.17,.36,.50], facecolor='none')
    ax.barh(range(4), scores, height=.65, color=['#697b70']*3+[GREEN])
    ax.set_yticks(range(4), ['E1: last 2 blocks', 'E2: last 4 blocks',
                            'E3: all 12 blocks', 'E4: no class weights'])
    ax.tick_params(axis='y', colors=WHITE, length=0, pad=12, labelsize=14)
    ax.set_xlim(0,82); ax.invert_yaxis(); ax.set_xticks([])
    for spine in ax.spines.values(): spine.set_visible(False)
    for i,s in enumerate(scores): ax.text(s+.65,i,f'{s:.2f}',va='center',fontsize=15)
    panel(fig,.65,.58,.29,.16,'Unfreeze more',
          f'{scores[0]:.2f} → {scores[2]:.2f} macro-F1\nLast 2 blocks → all 12 blocks')
    panel(fig,.65,.365,.29,.16,'Drop class weights',
          f'+{scores[3]-scores[2]:.2f} macro-F1 points\nE4 is the strongest overall')
    panel(fig,.65,.15,.29,.16,'A class-level tradeoff',
          'Positive and negative F1 rise;\nneutral F1 falls by 1.71 points',color=ORANGE)
    save(fig,'01_experiment_comparison')


def confusion():
    r=R[3]; m=r['validation_metrics']; cm=np.array(r['confusion_matrix'])
    values=cm/cm.sum(axis=1,keepdims=True)*100
    assert cm.sum()==216930
    assert np.isclose(np.trace(cm)/cm.sum(),m['accuracy'])
    fig=canvas(f"BERT-Base / {m['accuracy']*100:.2f}% validation accuracy",
               'Best configuration E4 · full fine-tuning without class weights · not a held-out test evaluation')
    ax=fig.add_axes([.185,.16,.32,.57],facecolor='none')
    ax.set_xlim(0,3);ax.set_ylim(3,0);ax.set_aspect('equal');ax.axis('off')
    labels=['Negative','Neutral','Positive']; colors=[ORANGE,PURPLE,BLUE]
    for i in range(3):
        ax.text(-.1,i+.5,labels[i],ha='right',va='center',color=colors[i],fontsize=14,weight='bold')
        ax.text(i+.5,-.12,labels[i],ha='center',color=colors[i],fontsize=14,weight='bold')
        for j in range(3):
            t=values[i,j]/100
            col=np.array(to_rgb('#142018'))*(1-t)+np.array(to_rgb(GREEN))*t
            ax.add_patch(FancyBboxPatch((j+.035,i+.035),.93,.93,
                boxstyle='round,pad=0,rounding_size=0.06',facecolor=col,
                edgecolor=ORANGE if (i,j)==(1,2) else '#2b3a31',
                linewidth=2.5 if (i,j)==(1,2) else 1))
            ax.text(j+.5,i+.5,f'{values[i,j]:.1f}%',ha='center',va='center',
                    fontsize=23,weight='bold',color='#08120c' if t>.7 else WHITE)
    fig.text(.302,.79,'predicted →',color=MUTED,fontsize=12)
    fig.text(.05,.705,'true ↓',color=MUTED,fontsize=12)
    panel(fig,.58,.615,.17,.13,f"{m['accuracy']*100:.2f}%",'validation accuracy',big=True)
    panel(fig,.785,.615,.17,.13,f"{m['macro_f1']*100:.2f}%",'validation macro-F1',big=True)
    panel(fig,.58,.375,.375,.18,f'{values[0,0]:.1f}% of negatives caught',
          f'Only {values[2,0]:.1f}% of positive reviews\nare predicted negative')
    panel(fig,.58,.135,.375,.18,'Neutral remains the hard class',
          f'{values[1,2]:.1f}% of neutral reviews are predicted\npositive; neutral recall is {values[1,1]:.1f}%',color=ORANGE)
    save(fig,'02_validation_confusion_matrix')


def classes():
    labels=['Negative','Neutral','Positive','Macro-F1']
    vals=[]
    for r in R[2:]:
        vals.append([r['classification_report'][c]['f1-score']*100 for c in labels[:3]]+
                    [r['validation_metrics']['macro_f1']*100])
    delta=np.array(vals[1])-vals[0]
    fig=canvas('BERT-Base / removing weights trades neutral F1 for gains',
               'Controlled comparison · all 12 blocks fine-tuned · same validation set')
    fig.text(.05,.755,'Validation F1 by class (%)',weight='bold',fontsize=16)
    ax=fig.add_axes([.055,.17,.56,.49],facecolor='none')
    x=np.arange(4)
    for k,(v,col,label) in enumerate(zip(vals,[TEAL,GREEN],['E3: weighted','E4: unweighted'])):
        pos=x+(k-.5)*.36
        ax.bar(pos,v,width=.35,color=col,label=label)
        for xx,yy in zip(pos,v):ax.text(xx,yy+1.8,f'{yy:.1f}',ha='center',fontsize=14)
    ax.set_ylim(0,105);ax.set_yticks([]);ax.set_xticks(x,labels)
    ax.tick_params(axis='x',colors=WHITE,length=0,pad=12,labelsize=14)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.12),ncol=2,frameon=False,
              labelcolor=WHITE,fontsize=13)
    panel(fig,.67,.58,.275,.16,f'+{delta[3]:.2f}', 'macro-F1 points',big=True)
    panel(fig,.67,.365,.275,.16,f'+{delta[2]:.2f}', 'positive F1 points',big=True)
    panel(fig,.67,.15,.275,.16,f'{delta[1]:.2f}', 'neutral F1 points',color=PURPLE,big=True)
    save(fig,'03_class_weighting_comparison')


if __name__=='__main__':
    comparison(); confusion(); classes()
    print(f'Created 3 PNG and 3 SVG charts in {OUT}')
