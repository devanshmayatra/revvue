"""Three-model chart; preserve evaluation split provenance in every export."""
from create_results_charts import *
import csv

DEST = OUT / 'model_comparison'
DEST.mkdir(exist_ok=True)
labels = ['Negative', 'Neutral', 'Positive', 'Macro-F1']
base = [R[3]['classification_report'][c]['f1-score']*100 for c in labels[:3]]
base.append(R[3]['validation_metrics']['macro_f1']*100)
# Tiny and large values are transcribed from the user-supplied comparison slide.
series = [('BERT-tiny (test)', [68.5,47.8,86.9,67.7], TEAL),
          ('BERT-base (validation)', base, BLUE),
          ('BERT-large (test)', [79.4,51.9,92.5,74.6], GREEN)]


def bars(ax, fontsize=12):
    ax.set_facecolor('none')
    x = np.arange(4)
    for i,(name,values,color) in enumerate(series):
        pos = x+(i-1)*.255
        ax.bar(pos, values, width=.24, color=color, label=name)
        for xx,yy in zip(pos,values):
            ax.text(xx,yy+1.9,f'{yy:.1f}',ha='center',fontsize=fontsize)
    ax.set_ylim(0,105); ax.set_yticks([])
    ax.set_xticks(x,labels)
    ax.tick_params(axis='x',colors=WHITE,length=0,pad=14,labelsize=14)
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.13),ncol=1,
              frameon=False,labelcolor=WHITE,fontsize=12,handlelength=1,
              borderaxespad=0)


def export(fig,name,transparent=False):
    for ext in ['png','svg']:
        fig.savefig(DEST/f'{name}.{ext}',dpi=180,transparent=transparent)
    plt.close(fig)


fig = canvas('Scale / BERT-base joins the model comparison',
             'Reported F1 scores · tiny and large: test · base E4: validation')
fig.texts[-1].set_text('Tiny / large: supplied slide · Base: saved E4 validation metrics · Different splits; not a controlled ranking')
fig.text(.05,.735,'F1 by class (%)',fontsize=17,weight='bold')
bars(fig.add_axes([.05,.15,.56,.48]))
panel(fig,.675,.57,.27,.17,f'{base[3]:.1f}%',
      'BERT-base validation macro-F1\nFull fine-tuning, no class weights',color=BLUE,big=True)
panel(fig,.675,.345,.27,.17,'47.8–51.9%',
      'Neutral F1 across reported scores\nThe weakest class for all three',color=PURPLE,big=True)
panel(fig,.675,.12,.27,.17,'Different evaluation splits',
      'Base test evaluation is needed\nfor a like-for-like comparison',color=ORANGE)
export(fig,'three_model_comparison')

fig=plt.figure(figsize=(10,6.6),facecolor='none')
bars(fig.add_axes([.04,.18,.93,.57]),fontsize=13)
fig.text(.05,.94,'Reported F1 (%)',fontsize=17,weight='bold')
fig.text(.05,.035,'Tiny / large: test · Base: validation · Not a controlled ranking',fontsize=11,color=MUTED)
export(fig,'three_model_bars_transparent',transparent=True)

with (DEST/'comparison_values.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['model_and_split',*labels])
    for name,values,color in series: writer.writerow([name,*values])
print(DEST)
