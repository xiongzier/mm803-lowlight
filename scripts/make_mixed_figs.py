"""Comparison figure and bar chart for the mixed-exposure experiment (run after eval_mixed.py and blend_sweep.py)."""
import json, os, sys
import cv2, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lol import ROOT
F = f'{ROOT}/figs'; os.makedirs(F, exist_ok=True)
M = [('Input', 'Input'), ('Zero-DCE (ours)', 'Zero-DCE'), ('Retinexformer (ours)', 'Retinexformer'),
     ('Retinexformer (ours) + blend', 'Retinexformer + blend'), ('FT control', 'Fine-tuned, no mixing'), ('FT mixed', 'Ours v1'), ('FT mixed v2', 'Ours v2'), ('FT v4 p25', 'Ours v3 (final)')]
R = ['lolmix_out', 'DICM_04', 'VV_P1000205', 'DICM_33']
fig, ax = plt.subplots(len(R), len(M), figsize=(24, 9.2))
for i, r in enumerate(R):
    for j, (d, t) in enumerate(M):
        im = cv2.resize(cv2.imread(f'{ROOT}/results/mixed/{d}/{r}.png')[..., ::-1], (640, 480), interpolation=cv2.INTER_AREA)
        ax[i, j].imshow(im); ax[i, j].axis('off')
        if i == 0: ax[i, j].set_title(t, fontsize=13)
plt.subplots_adjust(0.003, 0.003, 0.997, 0.96, 0.015, 0.02); fig.savefig(f'{F}/mixed_comparison.jpg', dpi=150); plt.close()
d = json.load(open(f'{ROOT}/results/mixed_metrics.json')); b = json.load(open(f'{ROOT}/results/blend_sweep.json'))['best_blend']
rows = [('Zero-DCE', d['Zero-DCE (ours)']), ('Retinexformer', d['Retinexformer (ours)']), ('Fine-tuned,\nno mixing', d['FT control']),
        ('Retinexformer +\ntuned blend', b), ('Ours v1', d['FT mixed']), ('Ours v2', d['FT mixed v2']), ('Ours v3\n(final)', d['FT v4 p25'])]
fig, ax = plt.subplots(figsize=(11.5, 4))
for k, (key, lab, c) in enumerate((('lol', 'LOL-v1', '#A9B0BA'), ('mix', 'LOL-Mix (mixed exposure)', '#2F6DB5'))):
    bars = ax.bar([i + (k - .5) * .38 for i in range(len(rows))], [r[1][key] for r in rows], .36, color=c, label=lab)
    ax.bar_label(bars, fmt='%.1f', padding=2)
ax.set_xticks(range(len(rows)), [r[0] for r in rows]); ax.set_ylabel('PSNR (dB)'); ax.set_ylim(0, 29)
ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False, ncol=2, loc='upper left')
plt.tight_layout(); fig.savefig(f'{F}/mixed_psnr.png', dpi=160)
