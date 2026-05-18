"""
Paste each cell block into a separate Jupyter notebook cell.
=============================================================
"""

# ── Cell 1: Imports & Config ──────────────────────────────────────────────────
import pickle, os, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from collections import defaultdict

PICKLE_DIR = '/NAS/seungwon/MyRGCN_CL/pickle_files/negative_sampling'
TRIAL      = 844          # change to 845 / 846 to compare trials
NUM_SS     = 5            # total number of snapshots (0..4)

# ── Cell 2: Load all data ─────────────────────────────────────────────────────
def load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

# neg_count[train_ss]  -> {entity_id: total_neg_count}
neg_count = {}
for ss in range(1, NUM_SS):
    p = os.path.join(PICKLE_DIR, f'neg_count_ss{ss}_{TRIAL}.pkl')
    if os.path.exists(p):
        neg_count[ss] = load_pkl(p)

# test_ranks[train_ss][test_ss] -> {entity_id: [rank, ...]}
test_ranks = defaultdict(dict)
for fname in sorted(os.listdir(PICKLE_DIR)):
    m = re.match(rf'raw_entity_test_ranks_train(\d+)_test(\d+)_{TRIAL}\.pkl', fname)
    if m:
        tr, ts = int(m.group(1)), int(m.group(2))
        test_ranks[tr][ts] = load_pkl(os.path.join(PICKLE_DIR, fname))

print("neg_count snapshots :", sorted(neg_count.keys()))
print("test_ranks (train→test pairs):",
      {tr: sorted(test_ranks[tr].keys()) for tr in sorted(test_ranks.keys())})

# ── Cell 3: Build a flat DataFrame ───────────────────────────────────────────
"""
For every (train_ss, test_ss) pair, for every raw_entity that appears in
*both* neg_count[train_ss] and test_ranks[train_ss][test_ss]:
  • neg_count_total : how many times it was sampled as a corrupted entity
                      during training at train_ss
  • mean_rank       : mean rank across all test triples at test_ss that
                      contain this entity (as head or tail)
  • mrr             : mean reciprocal rank
"""
rows = []
for train_ss, ts_dict in test_ranks.items():
    nc = neg_count.get(train_ss, {})
    for test_ss, rank_dict in ts_dict.items():
        for ent_id, ranks in rank_dict.items():
            if not ranks:
                continue
            rows.append({
                'train_ss'   : train_ss,
                'test_ss'    : test_ss,
                'entity_id'  : ent_id,
                'neg_count'  : nc.get(ent_id, 0),
                'mean_rank'  : float(np.mean(ranks)),
                'mrr'        : float(np.mean([1.0 / r for r in ranks])),
                'n_triples'  : len(ranks),
            })

df = pd.DataFrame(rows)
print(df.shape)
df.head()

# ── Cell 4: Bin entities by neg_count, compute stats per bin ─────────────────
"""
We want to answer:
  "Do entities that were sampled more as negatives end up with better
   (lower) rank in later snapshots?"

Strategy: for each (train_ss, test_ss) pair, bin entities by neg_count
quartile and report mean_rank / MRR per bin.
"""
def bin_label(q):
    return {0: 'Q1 (least)', 1: 'Q2', 2: 'Q3', 3: 'Q4 (most)'}[q]

records = []
for (train_ss, test_ss), grp in df.groupby(['train_ss', 'test_ss']):
    if grp['neg_count'].nunique() < 2:
        continue
    grp = grp.copy()
    grp['bin'] = pd.qcut(grp['neg_count'], q=4, labels=False, duplicates='drop')
    for bin_id, bgrp in grp.groupby('bin'):
        records.append({
            'train_ss'   : train_ss,
            'test_ss'    : test_ss,
            'neg_bin'    : bin_label(int(bin_id)),
            'mean_rank'  : bgrp['mean_rank'].mean(),
            'mrr'        : bgrp['mrr'].mean(),
            'n_entities' : len(bgrp),
            'neg_count_mean': bgrp['neg_count'].mean(),
        })

df_bin = pd.DataFrame(records)
print(df_bin)

# ── Cell 5: Plot – MRR vs neg_count bin across snapshots ─────────────────────
"""
One subplot per train_ss. X-axis = test_ss, lines = neg_count quartile.
Higher MRR = better rank.
"""
train_snapshots = sorted(df_bin['train_ss'].unique())
fig, axes = plt.subplots(1, len(train_snapshots),
                         figsize=(5 * len(train_snapshots), 4),
                         sharey=False)
if len(train_snapshots) == 1:
    axes = [axes]

palette = sns.color_palette('coolwarm', 4)
bin_order = ['Q1 (least)', 'Q2', 'Q3', 'Q4 (most)']

for ax, train_ss in zip(axes, train_snapshots):
    sub = df_bin[df_bin['train_ss'] == train_ss]
    for i, nb in enumerate(bin_order):
        s = sub[sub['neg_bin'] == nb].sort_values('test_ss')
        if s.empty:
            continue
        ax.plot(s['test_ss'], s['mrr'], marker='o',
                label=nb, color=palette[i])
    ax.set_title(f'Trained @ SS{train_ss}')
    ax.set_xlabel('Test snapshot')
    ax.set_ylabel('Mean Reciprocal Rank')
    ax.set_xticks(sorted(sub['test_ss'].unique()))
    ax.legend(title='Neg-sample\nquartile', fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle('MRR of raw entities grouped by negative-sampling frequency',
             fontsize=13, y=1.02)
plt.tight_layout()
plt.show()

# ── Cell 6: Plot – Mean Rank vs neg_count bin ─────────────────────────────────
fig, axes = plt.subplots(1, len(train_snapshots),
                         figsize=(5 * len(train_snapshots), 4),
                         sharey=False)
if len(train_snapshots) == 1:
    axes = [axes]

for ax, train_ss in zip(axes, train_snapshots):
    sub = df_bin[df_bin['train_ss'] == train_ss]
    for i, nb in enumerate(bin_order):
        s = sub[sub['neg_bin'] == nb].sort_values('test_ss')
        if s.empty:
            continue
        ax.plot(s['test_ss'], s['mean_rank'], marker='o',
                label=nb, color=palette[i])
    ax.set_title(f'Trained @ SS{train_ss}')
    ax.set_xlabel('Test snapshot')
    ax.set_ylabel('Mean Rank (lower = better)')
    ax.set_xticks(sorted(sub['test_ss'].unique()))
    ax.invert_yaxis()          # lower rank at top
    ax.legend(title='Neg-sample\nquartile', fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle('Mean Rank of raw entities grouped by negative-sampling frequency',
             fontsize=13, y=1.02)
plt.tight_layout()
plt.show()

# ── Cell 7: Scatter – neg_count vs mean_rank per (train_ss, test_ss) ─────────
"""
Direct scatter to see if there's a monotone correlation.
"""
pairs = sorted(df.groupby(['train_ss', 'test_ss']).groups.keys())
ncols = 4
nrows = (len(pairs) + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols,
                         figsize=(4.5 * ncols, 3.5 * nrows),
                         squeeze=False)

for idx, (train_ss, test_ss) in enumerate(pairs):
    ax = axes[idx // ncols][idx % ncols]
    sub = df[(df['train_ss'] == train_ss) & (df['test_ss'] == test_ss)]
    ax.scatter(sub['neg_count'], sub['mean_rank'],
               alpha=0.4, s=12, color='steelblue')
    # Pearson correlation
    if len(sub) > 2:
        r = sub[['neg_count', 'mean_rank']].corr().iloc[0, 1]
        ax.set_title(f'SS{train_ss}→{test_ss}  r={r:.2f}', fontsize=9)
    else:
        ax.set_title(f'SS{train_ss}→{test_ss}', fontsize=9)
    ax.set_xlabel('Neg-sample count', fontsize=8)
    ax.set_ylabel('Mean Rank', fontsize=8)
    ax.grid(True, alpha=0.25)

# Hide unused subplots
for idx in range(len(pairs), nrows * ncols):
    axes[idx // ncols][idx % ncols].set_visible(False)

plt.suptitle('Neg-sampling count vs Mean Rank per (train_ss → test_ss)',
             fontsize=12, y=1.01)
plt.tight_layout()
plt.show()

# ── Cell 8: Diagonal only – rank change at the *same* snapshot ───────────────
"""
Focus on test_ss == train_ss: how well does the model rank raw_entities
in the snapshot it was just trained on, depending on how often they appeared
as negatives?
"""
df_same = df[df['train_ss'] == df['test_ss']].copy()
df_same['neg_bin'] = pd.qcut(df_same['neg_count'], q=4,
                              labels=bin_order[::-1][:df_same['neg_count'].nunique()],
                              duplicates='drop')

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# MRR boxplot
sns.boxplot(data=df_same, x='train_ss', y='mrr',
            hue='neg_bin', hue_order=bin_order, palette='coolwarm',
            ax=axes[0])
axes[0].set_title('MRR @ same snapshot (train_ss == test_ss)')
axes[0].set_xlabel('Snapshot')
axes[0].set_ylabel('MRR')
axes[0].legend(title='Neg-sample\nquartile', fontsize=8)
axes[0].grid(True, alpha=0.3)

# Mean-rank boxplot
sns.boxplot(data=df_same, x='train_ss', y='mean_rank',
            hue='neg_bin', hue_order=bin_order, palette='coolwarm',
            ax=axes[1])
axes[1].set_title('Mean Rank @ same snapshot (train_ss == test_ss)')
axes[1].set_xlabel('Snapshot')
axes[1].set_ylabel('Mean Rank (lower = better)')
axes[1].invert_yaxis()
axes[1].legend(title='Neg-sample\nquartile', fontsize=8)
axes[1].grid(True, alpha=0.3)

plt.suptitle('Performance of raw entities at the snapshot they were trained on',
             fontsize=12)
plt.tight_layout()
plt.show()

# ── Cell 9: Summary table (pivot) ─────────────────────────────────────────────
pivot_mrr = df_bin.pivot_table(
    index=['train_ss', 'neg_bin'],
    columns='test_ss',
    values='mrr',
    aggfunc='mean'
).round(4)
print("=== Mean MRR by (train_ss, neg_bin) × test_ss ===")
print(pivot_mrr.to_string())

pivot_rank = df_bin.pivot_table(
    index=['train_ss', 'neg_bin'],
    columns='test_ss',
    values='mean_rank',
    aggfunc='mean'
).round(1)
print("\n=== Mean Rank by (train_ss, neg_bin) × test_ss ===")
print(pivot_rank.to_string())
