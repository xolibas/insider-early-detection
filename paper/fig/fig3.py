import json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import sys
D = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'results/confirm_30_59/per_seed.json'))
def v(name, m='edr_fpr5'): return np.array([s['variants'][name][m] for s in D])
def ci(a): return stats.t.ppf(0.975, len(a)-1) * a.std(ddof=1) / np.sqrt(len(a))
groups = [("GRU,\nbehavior only", None, "GRU, behavior only"),
          ("Proposed\nsystem", "Proposed user_counts: P only", "Proposed user_counts: P + gate"),
          ("LSTM", "LSTM: P only", "LSTM: P + gate"),
          ("Logistic\nregression", "LR: P only", "LR: P + gate")]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
                     'font.size': 8, 'axes.linewidth': 0.6, 'hatch.linewidth': 0.6})
fig, ax = plt.subplots(figsize=(3.4, 1.95), dpi=600)
w = 0.36; ek = dict(lw=0.6, capsize=1.8, capthick=0.6)
for i, (lab, a, b) in enumerate(groups):
    if a is None:
        y = v(b); ax.bar(i, y.mean(), w, yerr=ci(y), color='#D9D9D9', edgecolor='black', lw=0.6, error_kw=ek)
        ax.text(i, y.mean() + ci(y) + 1.5, f"{y.mean():.1f}", ha='center', fontsize=5.5); continue
    ya, yb = v(a), v(b)
    ax.bar(i - w/2 - 0.01, ya.mean(), w, yerr=ci(ya), color='#D9D9D9', edgecolor='black', lw=0.6, error_kw=ek,
           label='Without predicate (14)' if i == 1 else None)
    ax.bar(i + w/2 + 0.01, yb.mean(), w, yerr=ci(yb), color='#555555', edgecolor='black', lw=0.6, hatch='////', error_kw=ek,
           label='With predicate (14)' if i == 1 else None)
    for x, y in ((i - w/2 - 0.01, ya), (i + w/2 + 0.01, yb)):
        ax.text(x, y.mean() + ci(y) + 1.5, f"{y.mean():.1f}", ha='center', fontsize=5.5)
ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=6.5)
ax.set_ylabel('Detected before exfiltration, %', fontsize=7); ax.set_ylim(0, 65); ax.set_yticks([0, 15, 30, 45, 60])
ax.yaxis.grid(True, lw=0.4, color='#BBBBBB'); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=6.5, frameon=False, ncol=2, handlelength=1.6, columnspacing=1.2)
fig.tight_layout(pad=0.2); fig.savefig(sys.argv[2] if len(sys.argv) > 2 else 'fig3.png', dpi=600)
for lab, a, b in groups:
    print(lab.replace('\n',' '), *(f"{v(x).mean():.1f}" for x in (a, b) if x))
