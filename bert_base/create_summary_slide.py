"""Create the BERT-Base summary slide and transparent chart inserts."""
from create_results_charts import *

DEST = OUT / 'slide_summary'
DEST.mkdir(exist_ok=True)


def style(ax):
    ax.set_facecolor('none')
    ax.set_ylim(0, 105)
    ax.set_yticks([])
    ax.tick_params(axis='x', colors=WHITE, length=0, pad=12, labelsize=13)
    for spine in ax.spines.values():
        spine.set_visible(False)


def class_chart(ax):
    labels = ['Negative', 'Neutral', 'Positive']
    scores = [R[3]['classification_report'][label]['f1-score']*100 for label in labels]
    style(ax)
    ax.bar(range(3), scores, width=.65, color=['#e9a052', '#a58ae1', '#59a6e0'])
    ax.set_xticks(range(3), labels)
    for i, value in enumerate(scores):
        ax.text(i, value+2.4, f'{value:.1f}', ha='center', fontsize=15)


def experiment_chart(ax):
    scores = [r['validation_metrics']['macro_f1']*100 for r in R]
    style(ax)
    ax.bar(range(4), scores, width=.68, color=['#687b70']*3+[TEAL])
    ax.set_xticks(range(4), ['E1\nLast 2', 'E2\nLast 4', 'E3\nFull', 'E4\nUnweighted'])
    for i, value in enumerate(scores):
        ax.text(i, value+2.4, f'{value:.1f}', ha='center', fontsize=15)


def export(fig, name, transparent=False):
    for ext in ['png', 'svg']:
        fig.savefig(DEST / f'{name}.{ext}', dpi=180, transparent=transparent)
    plt.close(fig)


fig = canvas('', '')
# Replace the generic footer with the provenance for this slide.
for item in list(fig.texts):
    item.remove()
fig.text(.045, .91, 'BERT-base', fontsize=30, weight='bold')
fig.text(.208, .91, '/', fontsize=30, color=GREEN)
fig.text(.224, .91, 'full fine-tuning delivers the best result', fontsize=28)
fig.text(.045, .852, 'Arpit', color=MUTED, fontsize=13)
metrics = R[3]['validation_metrics']
for x, value, label in [(.05, f"{metrics['accuracy']*100:.1f}%", 'validation accuracy'),
                        (.36, f"{metrics['macro_f1']*100:.1f}%", 'validation macro-F1'),
                        (.67, '≈110M', 'parameters')]:
    panel(fig, x, .64, .28, .125, value, label, color=TEAL, big=True)
fig.text(.045, .555, 'Validation F1 by class: neutral is the weak spot', fontsize=16, weight='bold')
fig.text(.565, .555, 'Full fine-tuning + no weights wins', fontsize=16, weight='bold')
fig.text(.565, .515, 'Validation macro-F1 (%) · E1–E4', fontsize=12, color=MUTED)
class_chart(fig.add_axes([.055, .13, .455, .36]))
experiment_chart(fig.add_axes([.575, .13, .375, .36]))
fig.text(.05, .035, 'E4 best checkpoint · 216,930 validation reviews · held-out test evaluation not yet available',
         fontsize=10, color=MUTED)
export(fig, 'bert_base_summary')

for name, draw, size in [('class_f1_insert', class_chart, (8,4.3)),
                          ('experiment_f1_insert', experiment_chart, (6.5,4.3))]:
    fig = plt.figure(figsize=size, facecolor='none')
    draw(fig.add_axes([.055,.19,.91,.74]))
    export(fig, name, transparent=True)

print(f'Saved summary slide and transparent inserts to {DEST}')
