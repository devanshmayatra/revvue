"""Three-model chart; preserve evaluation split provenance in every export."""
from create_results_charts import *
import csv

DEST = OUT / 'test_results'
DEST.mkdir(exist_ok=True)
labels = ['Negative', 'Neutral', 'Positive', 'Macro-F1']
test = json.loads((DATA / 'E4_base_full_unweighted/test/evaluation.json').read_text())
assert test['split'] == 'test'
base = [test['classification_report'][c]['f1-score']*100 for c in labels[:3]]
base.append(test['test_metrics']['macro_f1']*100)
# Tiny and large values are transcribed from the user-supplied comparison slide.
series = [('BERT-tiny (test)', [68.5,47.8,86.9,67.7], TEAL),
          ('BERT-base (test)', base, BLUE),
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


fig = canvas('Scale / test performance across three BERT models',
             'Held-out test F1 · BERT-tiny, BERT-base and BERT-large')
fig.texts[-1].set_text('Tiny / large: values from supplied slide · Base: E4 test evaluation, 216,931 reviews · Labels rounded to 1 decimal')
fig.text(.05,.735,'Test F1 by class (%)',fontsize=17,weight='bold')
bars(fig.add_axes([.05,.15,.56,.48]))
panel(fig,.675,.57,.27,.17,f'{base[3]:.1f}%',
      'BERT-base test macro-F1\nFull fine-tuning, no class weights',color=BLUE,big=True)
panel(fig,.675,.345,.27,.17,'47.8–51.9%',
      'Neutral F1 across reported scores\nThe weakest class for all three',color=PURPLE,big=True)
panel(fig,.675,.12,.27,.17,f"{test['test_metrics']['accuracy']*100:.2f}%",
      'BERT-base test accuracy\n216,931 held-out reviews',color=BLUE,big=True)
export(fig,'three_model_comparison')

fig=plt.figure(figsize=(10,6.6),facecolor='none')
bars(fig.add_axes([.04,.18,.93,.57]),fontsize=13)
fig.text(.05,.94,'Test F1 (%)',fontsize=17,weight='bold')
fig.text(.05,.035,'All three series report test scores · Base: E4 best checkpoint',fontsize=11,color=MUTED)
export(fig,'three_model_bars_transparent',transparent=True)

with (DEST/'comparison_values.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['model_and_split',*labels])
    for name,values,color in series: writer.writerow([name,*values])
print(DEST)

fig=canvas('BERT-base / held-out test results', 'Arpit · E4: full fine-tuning without class weights')
fig.texts[-1].set_text('Source: E4 test/evaluation.json · 216,931 held-out reviews · Best checkpoint selected on validation data')
fig.text(.05,.735,'Test F1 by class (%)',fontsize=17,weight='bold')
ax=fig.add_axes([.055,.16,.56,.49],facecolor='none')
ax.bar(range(4),base,width=.64,color=[ORANGE,PURPLE,BLUE,GREEN])
for i,v in enumerate(base): ax.text(i,v+2,f'{v:.1f}',ha='center',fontsize=17)
ax.set_ylim(0,105); ax.set_yticks([]); ax.set_xticks(range(4),labels)
ax.tick_params(axis='x',colors=WHITE,length=0,pad=14,labelsize=14)
for spine in ax.spines.values(): spine.set_visible(False)
panel(fig,.675,.57,.27,.17,f"{test['test_metrics']['accuracy']*100:.2f}%",'test accuracy',color=BLUE,big=True)
panel(fig,.675,.345,.27,.17,f'{base[3]:.2f}%','test macro-F1',color=GREEN,big=True)
panel(fig,.675,.12,.27,.17,f'{base[1]:.2f}%','neutral F1\nThe weakest class',color=PURPLE,big=True)
export(fig,'bert_base_test_f1')
