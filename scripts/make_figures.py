# Code written with help from Claude (Anthropic). See report Section 1.3.
"""Draws the report chart that compares the ten algorithms from the saved cross-validation table (no model is trained here).

Usage: python scripts/make_figures.py results/table_D_2_algorithms.csv figures/algorithms_report.png
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GREEN, PINK, DARK_GREEN = '#3E9B6E', '#E8779B', '#1F5E40'   # same colours as the notebook

table = pd.read_csv(sys.argv[1]).sort_values('CV PR-AUC')
rows = np.arange(len(table))

fig, ax = plt.subplots(figsize=(7.2, 4.0))
# bars: mean of the five validation folds, with one standard deviation
ax.barh(rows, table['CV PR-AUC'], xerr=table['PR-AUC std'], color=GREEN, ecolor=DARK_GREEN,
        capsize=3, height=0.62, label='Validation folds (mean ± std)')
# diamonds: score on the training folds, so the gap shows overfitting
ax.scatter(table['Train PR-AUC'], rows, color=PINK, marker='D', s=34, zorder=3, label='Training folds')
ax.axvline(0.035, color='grey', ls='--', lw=1, label='Random guess (0.035)')
for y, value in zip(rows, table['CV PR-AUC']):
    ax.text(0.012 if value > 0.1 else value + 0.02, y, f'{value:.3f}', va='center', fontsize=8.5,
            color='white' if value > 0.1 else DARK_GREEN)
names = table['Config'].str.replace(' (default-like)', '', regex=False)
ax.set_yticks(rows, names)
ax.set_xlim(0, 1.03)
ax.set_xlabel('PR-AUC')
ax.spines[['top', 'right']].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.4, 1.13), ncol=3)
plt.tight_layout()
plt.savefig(sys.argv[2], dpi=200)
