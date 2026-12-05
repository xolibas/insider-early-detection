import json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
R = json.load(open('../exp/results.json'))
names = ["DLP rule", "Daily anomaly score", "Rule-based automaton", "GRU, behavior only", "Proposed system"]
labels = ["DLP\nrule", "Daily\nanomaly", "Rule-based\nautomaton", "GRU,\nbehavior", "Proposed\nsystem"]
det = np.array([R[k]['det'] for k in names]); ear = np.array([R[k]['early'] for k in names])
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
                     'font.size': 8, 'axes.linewidth': 0.6, 'hatch.linewidth': 0.6})
fig, ax = plt.subplots(figsize=(3.3, 2.0), dpi=600)
x = np.arange(len(names)); w = 0.36
ax.bar(x - w/2 - 0.01, det[:, 0], w, yerr=[np.minimum(det[:,1],det[:,0]), np.minimum(det[:,1],100-det[:,0])], color='#D9D9D9', edgecolor='black', linewidth=0.6,
       error_kw=dict(lw=0.6, capsize=1.8, capthick=0.6), label='Detected up to exfiltration')
ax.bar(x + w/2 + 0.01, ear[:, 0], w, yerr=[np.minimum(ear[:,1],ear[:,0]), np.minimum(ear[:,1],100-ear[:,0])], color='#555555', edgecolor='black', linewidth=0.6,
       hatch='////', error_kw=dict(lw=0.6, capsize=1.8, capthick=0.6), label='Detected before exfiltration')
for i in range(len(names)):
    ax.text(x[i] + w/2 + 0.01, min(ear[i, 0] + ear[i, 1], 100) + 2, f"{ear[i,0]:.1f}", ha='center', va='bottom', fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
ax.set_ylabel('Insider scenarios, %'); ax.set_ylim(0, 108); ax.set_yticks([0, 25, 50, 75, 100])
ax.yaxis.grid(True, lw=0.4, color='#BBBBBB'); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=6.5, frameon=False, ncol=2, handlelength=1.6, columnspacing=1.2)
fig.tight_layout(pad=0.2)
fig.savefig('fig3.png', dpi=600)
