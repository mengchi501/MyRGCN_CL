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

# ── Cell 4: Group exact neg_count values for plotting ────────────────────────
"""
Instead of binning, we group by exact neg_count to visualize
the continuous relationship between negative sampling frequency and performance.
"""
# Compute mean_rank and mrr over entities with the exact same neg_count
df_exact = df.groupby(['train_ss', 'test_ss', 'neg_count']).agg(
    mean_rank=('mean_rank', 'mean'),
    mrr=('mrr', 'mean'),
    n_entities=('entity_id', 'count')
).reset_index()

print(df_exact.shape)
print(df_exact.head())

# ── Cell 5: Plot – MRR vs exact neg_count across snapshots ───────────────────
"""
One subplot per train_ss. X-axis = exact neg_count, lines = test_ss.
Higher MRR = better rank.
"""
train_snapshots = sorted(df['train_ss'].unique())
fig, axes = plt.subplots(1, len(train_snapshots),
                         figsize=(5 * len(train_snapshots), 4),
                         sharey=False)
if len(train_snapshots) == 1:
    axes = [axes]

for ax, train_ss in zip(axes, train_snapshots):
    sub = df_exact[df_exact['train_ss'] == train_ss]
    if sub.empty:
        continue
    
    # Bar plot for different neg_counts
    sns.barplot(data=sub, x='neg_count', y='mrr', hue='test_ss', 
                palette='tab10', ax=ax, alpha=0.8)
                 
    ax.set_title(f'Trained @ SS{train_ss}')
    ax.set_xlabel('Negative Sampling Count')
    ax.set_ylabel('Mean Reciprocal Rank')
    ax.legend(title='Test SS', fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle('MRR vs. Negative Sampling Count (Unbinned)',
             fontsize=13, y=1.02)
plt.tight_layout()
plt.show()

# ── Cell 6: Plot – Mean Rank vs exact neg_count across snapshots ──────────────
fig, axes = plt.subplots(1, len(train_snapshots),
                         figsize=(5 * len(train_snapshots), 4),
                         sharey=False)
if len(train_snapshots) == 1:
    axes = [axes]

for ax, train_ss in zip(axes, train_snapshots):
    sub = df_exact[df_exact['train_ss'] == train_ss]
    if sub.empty:
        continue
        
    # Bar plot for different neg_counts
    sns.barplot(data=sub, x='neg_count', y='mean_rank', hue='test_ss', 
                palette='tab10', ax=ax, alpha=0.8)
                 
    ax.set_title(f'Trained @ SS{train_ss}')
    ax.set_xlabel('Negative Sampling Count')
    ax.set_ylabel('Mean Rank (lower = better)')
    ax.invert_yaxis()          # lower rank at top
    ax.legend(title='Test SS', fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle('Mean Rank vs. Negative Sampling Count (Unbinned)',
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

# ── Cell 8: Diagonal only – rank at the *same* snapshot ───────────────────────
"""
Focus on test_ss == train_ss: how well does the model rank raw_entities
in the snapshot it was just trained on, depending on how often they appeared
as negatives?
"""
df_same = df[df['train_ss'] == df['test_ss']].copy()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# MRR scatter + regression line
sns.regplot(data=df_same, x='neg_count', y='mrr',
            scatter_kws={'alpha': 0.3, 's': 15}, line_kws={'color': 'red'}, ax=axes[0])
axes[0].set_title('MRR @ same snapshot (train_ss == test_ss)')
axes[0].set_xlabel('Negative Sampling Count')
axes[0].set_ylabel('MRR')
axes[0].grid(True, alpha=0.3)

# Mean-rank scatter + regression line
sns.regplot(data=df_same, x='neg_count', y='mean_rank',
            scatter_kws={'alpha': 0.3, 's': 15}, line_kws={'color': 'red'}, ax=axes[1])
axes[1].set_title('Mean Rank @ same snapshot (train_ss == test_ss)')
axes[1].set_xlabel('Negative Sampling Count')
axes[1].set_ylabel('Mean Rank (lower = better)')
axes[1].invert_yaxis()
axes[1].grid(True, alpha=0.3)

plt.suptitle('Performance of raw entities at the snapshot they were trained on (Unbinned)',
             fontsize=12, y=1.02)
plt.tight_layout()
plt.show()

# ── Cell 9: Summary table (pivot) ─────────────────────────────────────────────
pivot_mrr = df_exact.pivot_table(
    index=['train_ss', 'neg_count'],
    columns='test_ss',
    values='mrr',
    aggfunc='mean'
).round(4)
print("=== Mean MRR by (train_ss, neg_count) × test_ss ===")
print(pivot_mrr)

pivot_rank = df_exact.pivot_table(
    index=['train_ss', 'neg_count'],
    columns='test_ss',
    values='mean_rank',
    aggfunc='mean'
).round(1)
print("\n=== Mean Rank by (train_ss, neg_count) × test_ss ===")
print(pivot_rank)
