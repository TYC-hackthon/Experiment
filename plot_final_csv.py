#!/usr/bin/env python3
"""
Comprehensive Matplotlib Visualization Suite for final.csv
Generates 15 publication-grade figures exploring every facet of the experimental data:

1.  01_accuracy_comparison.png               - Benchmark Accuracy by Model & Branching Strategy
2.  02_token_consumption_comparison.png       - Mean & Distribution of Token Consumption
3.  03_token_trajectory_progression.png       - Sequential Token Drift & Accumulation (Q1 - Q298)
4.  04_latency_distribution.png               - Latency & Inference Time Distributions (Violin/Bar)
5.  05_pareto_accuracy_vs_tokens.png          - Pareto Efficiency Frontier (Tokens vs. Accuracy)
6.  06_confusion_matrices.png                 - Ground Truth vs. Predicted Option Heatmaps
7.  07_cdf_tokens_and_latency.png             - Empirical CDFs for Latency & Token Usage (P50/P90/P99)
8.  08_difficulty_and_agreement.png           - Question Difficulty Spectrum & Multi-Model Correlation
9.  09_sat_practice_test_breakdown.png        - Accuracy Across Individual Practice Benchmark Sets
10. 10_master_evaluation_dashboard.png        - 6-Panel Executive Overview Dashboard
11. 11_latency_vs_tokens_regression.png       - Latency Scaling vs. Input Tokens with Trend Lines
12. 12_accuracy_by_context_length_bins.png    - Accuracy Stability Across Context Length Bins
13. 13_option_selection_bias.png              - Model Option Choice Preference & Selection Bias
14. 14_token_savings_histogram.png            - Distribution of Token Reductions per Question
15. 15_model_disagreement_analysis.png        - Disagreement & Venn/Pairwise Intersection of Correct Answers
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set publication style
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'Liberation Sans']
plt.rcParams['axes.edgecolor'] = '#B0BEC5'
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['grid.color'] = '#ECEFF1'
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.alpha'] = 0.8
plt.rcParams['figure.dpi'] = 300

CSV_PATH = "/home/ysh/git-AI/Experiment/final.csv"
OUTPUT_DIR = "/home/ysh/git-AI/Experiment/figures"
ARTIFACT_DIR = "/home/ysh/.gemini/antigravity-cli/brain/7473cf41-17e2-4909-8f31-4c833e255b5d"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)

# Load data
df = pd.read_csv(CSV_PATH)
df['branch_label'] = df['branch'].apply(lambda x: 'Branching (Tree)' if str(x).lower() == 'true' else 'Linear (Flat)')
df['correct_num'] = df['correct'].astype(int)

# Extract test set
def extract_test_id(qid):
    m = re.match(r'(sat-practice_\d+)', str(qid))
    return m.group(1) if m else 'Other'

df['test_set'] = df['ID'].apply(extract_test_id)

model_order = ['llama3.2:1b', 'gemma3:4b', 'gemma3:12b']
model_labels = {
    'llama3.2:1b': 'Llama 3.2 (1B)',
    'gemma3:4b': 'Gemma 3 (4B)',
    'gemma3:12b': 'Gemma 3 (12B)'
}
branch_order = ['Linear (Flat)', 'Branching (Tree)']

palette_branch = {
    'Linear (Flat)': '#2563EB',      # Royal Blue
    'Branching (Tree)': '#EA580C'    # Ember Orange
}
model_palette = {
    'llama3.2:1b': '#6366F1',
    'gemma3:4b': '#0D9488',
    'gemma3:12b': '#9333EA'
}

generated_figures = []

def save_and_record(fig, filename):
    p1 = os.path.join(OUTPUT_DIR, filename)
    p2 = os.path.join(ARTIFACT_DIR, filename)
    fig.savefig(p1, dpi=300, bbox_inches='tight')
    fig.savefig(p2, dpi=300, bbox_inches='tight')
    plt.close(fig)
    generated_figures.append(filename)
    print(f"[Created] {filename}")

x = np.arange(len(model_order))
width = 0.35

# ==============================================================================
# Figure 1: Accuracy Benchmark Across Models & Branching Modes
# ==============================================================================
fig, ax = plt.subplots(figsize=(8.5, 5.5))
acc_stats = df.groupby(['model', 'branch_label'])['correct_num'].agg(['mean', 'count']).reset_index()
acc_stats['pct'] = acc_stats['mean'] * 100

r1 = ax.bar(x - width/2, 
            [acc_stats[(acc_stats['model']==m) & (acc_stats['branch_label']=='Linear (Flat)')]['pct'].values[0] for m in model_order],
            width, label='Linear (Flat Stream)', color=palette_branch['Linear (Flat)'], edgecolor='#1E40AF', linewidth=1.2, alpha=0.9)
r2 = ax.bar(x + width/2, 
            [acc_stats[(acc_stats['model']==m) & (acc_stats['branch_label']=='Branching (Tree)')]['pct'].values[0] for m in model_order],
            width, label='Branching (Tree Isolation)', color=palette_branch['Branching (Tree)'], edgecolor='#9A3412', linewidth=1.2, alpha=0.9)

for rect in r1 + r2:
    h = rect.get_height()
    ax.annotate(f'{h:.1f}%',
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 4), textcoords="offset points",
                ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
ax.set_title('SAT Reading Benchmark Accuracy by Model & Branching Strategy', fontsize=13, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels([model_labels[m] for m in model_order], fontsize=11, fontweight='bold')
ax.set_ylim(0, 105)
ax.legend(loc='upper left', frameon=True, fontsize=11)
ax.grid(axis='y', linestyle='--', alpha=0.6)
sns.despine(top=True, right=True)
save_and_record(fig, '01_accuracy_comparison.png')

# ==============================================================================
# Figure 2: Token Consumption Analysis (Mean vs Distribution)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
tok_stats = df.groupby(['model', 'branch_label'])['tokens'].agg(['mean', 'median', 'std']).reset_index()

r1 = ax1.bar(x - width/2,
             [tok_stats[(tok_stats['model']==m) & (tok_stats['branch_label']=='Linear (Flat)')]['mean'].values[0] for m in model_order],
             width, label='Linear (Flat)', color=palette_branch['Linear (Flat)'], edgecolor='#1E40AF', alpha=0.9)
r2 = ax1.bar(x + width/2,
             [tok_stats[(tok_stats['model']==m) & (tok_stats['branch_label']=='Branching (Tree)')]['mean'].values[0] for m in model_order],
             width, label='Branching (Tree)', color='#10B981', edgecolor='#047857', alpha=0.9)

for r in r1 + r2:
    h = r.get_height()
    ax1.annotate(f'{int(h):,} t',
                 xy=(r.get_x() + r.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points",
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

for i, m in enumerate(model_order):
    lin_val = tok_stats[(tok_stats['model']==m) & (tok_stats['branch_label']=='Linear (Flat)')]['mean'].values[0]
    br_val = tok_stats[(tok_stats['model']==m) & (tok_stats['branch_label']=='Branching (Tree)')]['mean'].values[0]
    savings = (1 - br_val / lin_val) * 100
    ax1.annotate(f'-{savings:.1f}% Tokens', xy=(x[i] + width/2, br_val / 2),
                 ha='center', va='center', fontsize=9, color='white', fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='#065F46', alpha=0.9, edgecolor='none'))

ax1.set_ylabel('Mean Tokens Consumed / Query', fontsize=11, fontweight='bold')
ax1.set_title('Mean Token Usage per Query', fontsize=12, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels([model_labels[m] for m in model_order], fontsize=10, fontweight='bold')
ax1.set_ylim(0, 2400)
ax1.legend(loc='upper right', frameon=True)
ax1.grid(axis='y', linestyle='--', alpha=0.6)

sns.boxplot(data=df, x='model', y='tokens', hue='branch_label', order=model_order,
            palette={'Linear (Flat)': '#2563EB', 'Branching (Tree)': '#10B981'}, ax=ax2,
            width=0.5, fliersize=2.5)
ax2.set_ylabel('Token Distribution per Query', fontsize=11, fontweight='bold')
ax2.set_title('Token Variance & Context Accumulation Spread', fontsize=12, fontweight='bold')
ax2.set_xticks(range(len(model_order)))
ax2.set_xticklabels([model_labels[m] for m in model_order], fontsize=10, fontweight='bold')
ax2.set_xlabel('')
ax2.legend(loc='upper right', frameon=True)
ax2.grid(axis='y', linestyle='--', alpha=0.6)

fig.suptitle('Token Consumption: Linear Accumulation vs. Tree Branching Efficiency', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
save_and_record(fig, '02_token_consumption_comparison.png')

# ==============================================================================
# Figure 3: Sequential Token Growth & Drift Trajectory (Question 1 -> 298)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), sharey=True)

for i, m in enumerate(model_order):
    ax = axes[i]
    df_lin = df[(df['model']==m) & (df['branch_label']=='Linear (Flat)')].reset_index(drop=True)
    df_br = df[(df['model']==m) & (df['branch_label']=='Branching (Tree)')].reset_index(drop=True)
    
    q_idx_lin = np.arange(1, len(df_lin) + 1)
    q_idx_br = np.arange(1, len(df_br) + 1)
    
    ax.plot(q_idx_lin, df_lin['tokens'], color='#EF4444', alpha=0.45, linewidth=1.2, label='Linear (Raw)')
    ax.plot(q_idx_br, df_br['tokens'], color='#10B981', alpha=0.55, linewidth=1.2, label='Branching (Raw)')
    ax.plot(q_idx_lin, df_lin['tokens'].rolling(15, min_periods=1).mean(), color='#991B1B', linewidth=2.5, linestyle='-', label='Linear (Moving Avg)')
    ax.plot(q_idx_br, df_br['tokens'].rolling(15, min_periods=1).mean(), color='#047857', linewidth=2.5, linestyle='--', label='Branching (Moving Avg)')
    
    ax.set_title(f'{model_labels[m]}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Question Sequence Index (1 to 298)', fontsize=10, fontweight='bold')
    if i == 0:
        ax.set_ylabel('Tokens Used per Query', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='upper left', fontsize=9, frameon=True)

fig.suptitle('Sequential Token Trajectory: Linear History Bloat vs. Bounded Branching Isolation', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
save_and_record(fig, '03_token_trajectory_progression.png')

# ==============================================================================
# Figure 4: Inference Latency and Response Time Profiles
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
time_stats = df.groupby(['model', 'branch_label'])['time'].agg(['mean', 'median', 'std']).reset_index()

r1 = ax1.bar(x - width/2,
             [time_stats[(time_stats['model']==m) & (time_stats['branch_label']=='Linear (Flat)')]['mean'].values[0] for m in model_order],
             width, label='Linear (Flat)', color='#6366F1', edgecolor='#4338CA', alpha=0.9)
r2 = ax1.bar(x + width/2,
             [time_stats[(time_stats['model']==m) & (time_stats['branch_label']=='Branching (Tree)')]['mean'].values[0] for m in model_order],
             width, label='Branching (Tree)', color='#EC4899', edgecolor='#BE185D', alpha=0.9)

for r in r1 + r2:
    h = r.get_height()
    ax1.annotate(f'{h:.2f}s',
                 xy=(r.get_x() + r.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points",
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

ax1.set_ylabel('Mean Inference Time (seconds)', fontsize=11, fontweight='bold')
ax1.set_title('Mean Query Latency', fontsize=12, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels([model_labels[m] for m in model_order], fontsize=10, fontweight='bold')
ax1.set_ylim(0, max(time_stats['mean']) * 1.25)
ax1.legend(loc='upper left', frameon=True)
ax1.grid(axis='y', linestyle='--', alpha=0.6)

sns.violinplot(data=df, x='model', y='time', hue='branch_label', order=model_order,
               palette={'Linear (Flat)': '#6366F1', 'Branching (Tree)': '#EC4899'},
               split=True, inner='quartile', ax=ax2, cut=0)
ax2.set_ylabel('Inference Time (seconds)', fontsize=11, fontweight='bold')
ax2.set_title('Latency Distribution & Density', fontsize=12, fontweight='bold')
ax2.set_xticks(range(len(model_order)))
ax2.set_xticklabels([model_labels[m] for m in model_order], fontsize=10, fontweight='bold')
ax2.set_xlabel('')
ax2.legend(loc='upper right', frameon=True)
ax2.grid(axis='y', linestyle='--', alpha=0.6)

fig.suptitle('Inference Latency Across Model Scales and Conversation Modes', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
save_and_record(fig, '04_latency_distribution.png')

# ==============================================================================
# Figure 5: Pareto Cost-Performance Frontier (Tokens vs Accuracy)
# ==============================================================================
fig, ax = plt.subplots(figsize=(8.5, 6))

summary = df.groupby(['model', 'branch_label']).agg(
    accuracy=('correct_num', 'mean'),
    tokens_mean=('tokens', 'mean'),
    time_mean=('time', 'mean')
).reset_index()
summary['accuracy_pct'] = summary['accuracy'] * 100

markers = {'Linear (Flat)': 'o', 'Branching (Tree)': 's'}

for _, row in summary.iterrows():
    m = row['model']
    b = row['branch_label']
    tok = row['tokens_mean']
    acc = row['accuracy_pct']
    ax.scatter(tok, acc, s=240, color=model_palette[m], marker=markers[b],
               edgecolor='black', linewidth=1.5, zorder=5,
               label=f"{model_labels[m]} ({b.split()[0]})")
    
    offset_y = 1.8 if b == 'Branching (Tree)' else -2.2
    offset_x = 25 if '12b' in m else -45
    ax.annotate(f"{model_labels[m]}\n({b.split()[0]}: {acc:.1f}%, {int(tok)}t)",
                xy=(tok, acc), xytext=(tok + offset_x, acc + offset_y),
                fontsize=9, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#555555', lw=1),
                bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#B0BEC5', alpha=0.9))

for m in model_order:
    lin_row = summary[(summary['model']==m) & (summary['branch_label']=='Linear (Flat)')].iloc[0]
    br_row = summary[(summary['model']==m) & (summary['branch_label']=='Branching (Tree)')].iloc[0]
    ax.annotate('', xy=(br_row['tokens_mean'], br_row['accuracy_pct']),
                xytext=(lin_row['tokens_mean'], lin_row['accuracy_pct']),
                arrowprops=dict(arrowstyle='->', color=model_palette[m], lw=2.2, linestyle=':'))

ax.set_xlabel('Mean Tokens Consumed per Query', fontsize=12, fontweight='bold')
ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
ax.set_title('Efficiency Trade-off: Accuracy vs. Token Consumption Frontier', fontsize=13, fontweight='bold', pad=15)
ax.set_xlim(800, 2250)
ax.set_ylim(40, 100)
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend(bbox_to_anchor=(1.03, 1), loc="upper left", frameon=True, fontsize=10)
sns.despine()
plt.tight_layout()
save_and_record(fig, '05_pareto_accuracy_vs_tokens.png')

# ==============================================================================
# Figure 6: Option Choice Confusion Matrices (A/B/C/D)
# ==============================================================================
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
options = ['A', 'B', 'C', 'D']

for col_idx, m in enumerate(model_order):
    for row_idx, b in enumerate(branch_order):
        ax = axes[row_idx, col_idx]
        sub = df[(df['model']==m) & (df['branch_label']==b)]
        
        cm = pd.crosstab(sub['answer'], sub['selection'], normalize='index').reindex(index=options, columns=options, fill_value=0) * 100
        
        sns.heatmap(cm, annot=True, fmt='.1f', cmap='Blues', cbar=False, ax=ax,
                    vmin=0, vmax=100, linewidths=0.8, linecolor='#CFD8DC',
                    annot_kws={'fontsize': 10, 'fontweight': 'bold'})
        
        acc = (sub['correct_num'].mean()) * 100
        ax.set_title(f"{model_labels[m]}\n{b} (Accuracy: {acc:.1f}%)", fontsize=11, fontweight='bold')
        ax.set_xlabel('Model Predicted Option' if row_idx == 1 else '', fontsize=10, fontweight='bold')
        ax.set_ylabel('Ground Truth Option' if col_idx == 0 else '', fontsize=10, fontweight='bold')

fig.suptitle('Ground Truth vs. Model Predicted Option Heatmaps (%)', fontsize=15, fontweight='bold', y=0.98)
plt.tight_layout()
save_and_record(fig, '06_confusion_matrices.png')

# ==============================================================================
# Figure 7: Cumulative Distribution Function (CDF) Analysis
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

cdf_styles = {
    ('llama3.2:1b', 'Linear (Flat)'): ('#6366F1', '--'),
    ('llama3.2:1b', 'Branching (Tree)'): ('#6366F1', '-'),
    ('gemma3:4b', 'Linear (Flat)'): ('#0D9488', '--'),
    ('gemma3:4b', 'Branching (Tree)'): ('#0D9488', '-'),
    ('gemma3:12b', 'Linear (Flat)'): ('#9333EA', '--'),
    ('gemma3:12b', 'Branching (Tree)'): ('#9333EA', '-'),
}

for (m, b), (c, ls) in cdf_styles.items():
    sub = df[(df['model']==m) & (df['branch_label']==b)]
    s_tok = np.sort(sub['tokens'])
    p_tok = np.linspace(0, 1, len(s_tok))
    ax1.plot(s_tok, p_tok, label=f"{model_labels[m]} ({b.split()[0]})", color=c, linestyle=ls, linewidth=2)
    
    s_t = np.sort(sub['time'])
    p_t = np.linspace(0, 1, len(s_t))
    ax2.plot(s_t, p_t, label=f"{model_labels[m]} ({b.split()[0]})", color=c, linestyle=ls, linewidth=2)

ax1.set_title('Cumulative Distribution Function: Token Usage', fontsize=12, fontweight='bold')
ax1.set_xlabel('Tokens Consumed per Query', fontsize=11, fontweight='bold')
ax1.set_ylabel('P(Tokens <= x)', fontsize=11, fontweight='bold')
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(loc='lower right', fontsize=9, frameon=True)

ax2.set_title('Cumulative Distribution Function: Inference Latency', fontsize=12, fontweight='bold')
ax2.set_xlabel('Response Time (seconds)', fontsize=11, fontweight='bold')
ax2.set_ylabel('P(Time <= x)', fontsize=11, fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.legend(loc='lower right', fontsize=9, frameon=True)

fig.suptitle('Empirical CDF Analysis: Token & Latency Distributions (P50, P90, P99)', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
save_and_record(fig, '07_cdf_tokens_and_latency.png')

# ==============================================================================
# Figure 8: Multi-Model Consensus & Question Difficulty Stratification
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

pivot_tree = df[df['branch_label']=='Branching (Tree)'].pivot(index='ID', columns='model', values='correct_num')
pivot_tree['solve_count'] = pivot_tree[['llama3.2:1b', 'gemma3:4b', 'gemma3:12b']].sum(axis=1)

solve_counts = pivot_tree['solve_count'].value_counts().sort_index()
diff_colors = ['#EF4444', '#F59E0B', '#3B82F6', '#10B981']
diff_labels = ['0/3 Models (Hardest)', '1/3 Model', '2/3 Models', '3/3 Models (Easiest)']

bars = ax1.bar(range(4), [solve_counts.get(i, 0) for i in range(4)], color=diff_colors, alpha=0.9, edgecolor='black', linewidth=1)
for b in bars:
    h = b.get_height()
    pct = (h / len(pivot_tree)) * 100
    ax1.annotate(f'{h} Qs\n({pct:.1f}%)',
                 xy=(b.get_x() + b.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points",
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

ax1.set_xticks(range(4))
ax1.set_xticklabels(diff_labels, fontsize=10, fontweight='bold')
ax1.set_ylabel('Number of Questions (N=298)', fontsize=11, fontweight='bold')
ax1.set_title('Question Difficulty Spectrum (Solve Count Across 3 Models)', fontsize=12, fontweight='bold')
ax1.grid(axis='y', linestyle='--', alpha=0.6)
ax1.set_ylim(0, max(solve_counts) * 1.25)

corr_matrix = pivot_tree[['llama3.2:1b', 'gemma3:4b', 'gemma3:12b']].rename(columns=model_labels).corr()
sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='viridis', ax=ax2, vmin=0, vmax=1,
            cbar_kws={'label': 'Pearson Correlation (Correctness)'},
            annot_kws={'fontsize': 11, 'fontweight': 'bold'})
ax2.set_title('Model Agreement Correlation Matrix', fontsize=12, fontweight='bold')

fig.suptitle('Benchmark Difficulty Stratification and Inter-Model Agreement', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
save_and_record(fig, '08_difficulty_and_agreement.png')

# ==============================================================================
# Figure 9: Benchmark Performance by Practice Test Suite
# ==============================================================================
fig, ax = plt.subplots(figsize=(12, 5.5))
test_stats = df.groupby(['test_set', 'model', 'branch_label'])['correct_num'].mean().reset_index()
test_stats['acc_pct'] = test_stats['correct_num'] * 100
test_order = sorted(df['test_set'].unique())

sns.barplot(data=test_stats, x='test_set', y='acc_pct', hue='model', order=test_order,
            palette=model_palette, ax=ax, edgecolor='black', linewidth=0.8, alpha=0.9)

ax.set_title('Accuracy Breakdown Across Individual SAT Benchmark Tests', fontsize=13, fontweight='bold', pad=15)
ax.set_xlabel('Benchmark Practice Test Suite', fontsize=11, fontweight='bold')
ax.set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
ax.set_ylim(0, 105)
ax.grid(axis='y', linestyle='--', alpha=0.6)

handles, labels = ax.get_legend_handles_labels()
ax.legend(handles, [model_labels[l] for l in labels], loc='upper right', frameon=True, fontsize=10)
plt.tight_layout()
save_and_record(fig, '09_sat_practice_test_breakdown.png')

# ==============================================================================
# Figure 10: Master Executive Summary Dashboard (6-Panel Composite)
# ==============================================================================
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
plt.subplots_adjust(hspace=0.35, wspace=0.25)

# Panel A: Accuracy
ax_a = axes[0, 0]
r1 = ax_a.bar(x - width/2, [acc_stats[(acc_stats['model']==m) & (acc_stats['branch_label']=='Linear (Flat)')]['pct'].values[0] for m in model_order], width, label='Linear', color='#2563EB', alpha=0.9)
r2 = ax_a.bar(x + width/2, [acc_stats[(acc_stats['model']==m) & (acc_stats['branch_label']=='Branching (Tree)')]['pct'].values[0] for m in model_order], width, label='Branching', color='#EA580C', alpha=0.9)
for r in r1 + r2:
    h = r.get_height()
    ax_a.annotate(f'{h:.1f}%', (r.get_x() + r.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
ax_a.set_title('A. Benchmark Accuracy (%)', fontsize=12, fontweight='bold')
ax_a.set_xticks(x)
ax_a.set_xticklabels([model_labels[m].split()[0] + '\n' + model_labels[m].split()[1] for m in model_order], fontsize=9)
ax_a.set_ylim(0, 105)
ax_a.grid(axis='y', linestyle='--', alpha=0.5)
ax_a.legend(loc='upper left', fontsize=9)

# Panel B: Tokens
ax_b = axes[0, 1]
r1 = ax_b.bar(x - width/2, [tok_stats[(tok_stats['model']==m) & (tok_stats['branch_label']=='Linear (Flat)')]['mean'].values[0] for m in model_order], width, label='Linear', color='#2563EB', alpha=0.9)
r2 = ax_b.bar(x + width/2, [tok_stats[(tok_stats['model']==m) & (tok_stats['branch_label']=='Branching (Tree)')]['mean'].values[0] for m in model_order], width, label='Branching', color='#10B981', alpha=0.9)
for r in r1 + r2:
    h = r.get_height()
    ax_b.annotate(f'{int(h):,}t', (r.get_x() + r.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
ax_b.set_title('B. Mean Token Consumption (t)', fontsize=12, fontweight='bold')
ax_b.set_xticks(x)
ax_b.set_xticklabels([model_labels[m].split()[0] + '\n' + model_labels[m].split()[1] for m in model_order], fontsize=9)
ax_b.set_ylim(0, 2400)
ax_b.grid(axis='y', linestyle='--', alpha=0.5)
ax_b.legend(loc='upper right', fontsize=9)

# Panel C: Latency
ax_c = axes[0, 2]
r1 = ax_c.bar(x - width/2, [time_stats[(time_stats['model']==m) & (time_stats['branch_label']=='Linear (Flat)')]['mean'].values[0] for m in model_order], width, label='Linear', color='#6366F1', alpha=0.9)
r2 = ax_c.bar(x + width/2, [time_stats[(time_stats['model']==m) & (time_stats['branch_label']=='Branching (Tree)')]['mean'].values[0] for m in model_order], width, label='Branching', color='#EC4899', alpha=0.9)
for r in r1 + r2:
    h = r.get_height()
    ax_c.annotate(f'{h:.2f}s', (r.get_x() + r.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
ax_c.set_title('C. Mean Latency per Query (s)', fontsize=12, fontweight='bold')
ax_c.set_xticks(x)
ax_c.set_xticklabels([model_labels[m].split()[0] + '\n' + model_labels[m].split()[1] for m in model_order], fontsize=9)
ax_c.grid(axis='y', linestyle='--', alpha=0.5)
ax_c.legend(loc='upper left', fontsize=9)

# Panel D: Sequential Drift
ax_d = axes[1, 0]
df_lin = df[(df['model']=='gemma3:4b') & (df['branch_label']=='Linear (Flat)')].reset_index(drop=True)
df_br = df[(df['model']=='gemma3:4b') & (df['branch_label']=='Branching (Tree)')].reset_index(drop=True)
ax_d.plot(df_lin.index + 1, df_lin['tokens'], color='#EF4444', alpha=0.4, label='Linear (Raw)')
ax_d.plot(df_br.index + 1, df_br['tokens'], color='#10B981', alpha=0.5, label='Branching (Raw)')
ax_d.plot(df_lin.index + 1, df_lin['tokens'].rolling(15, min_periods=1).mean(), color='#991B1B', lw=2, linestyle='-', label='Linear Trend')
ax_d.plot(df_br.index + 1, df_br['tokens'].rolling(15, min_periods=1).mean(), color='#047857', lw=2, linestyle='--', label='Branching Trend')
ax_d.set_title('D. Sequential Token Trajectory (Gemma 3 4B)', fontsize=12, fontweight='bold')
ax_d.set_xlabel('Question Sequence (1 to 298)', fontsize=9)
ax_d.set_ylabel('Tokens Used', fontsize=9)
ax_d.grid(True, linestyle='--', alpha=0.5)
ax_d.legend(loc='upper left', fontsize=8)

# Panel E: Pareto
ax_e = axes[1, 1]
for _, row in summary.iterrows():
    m = row['model']
    b = row['branch_label']
    ax_e.scatter(row['tokens_mean'], row['accuracy_pct'], s=140, color=model_palette[m], marker=markers[b], edgecolor='black', zorder=5)
    ax_e.annotate(f"{model_labels[m].split()[0]} {model_labels[m].split()[1]}\n({b.split()[0]})",
                  (row['tokens_mean'], row['accuracy_pct']),
                  xytext=(5, 3), textcoords="offset points", fontsize=8, fontweight='bold')
ax_e.set_title('E. Pareto Trade-Off: Accuracy vs. Tokens', fontsize=12, fontweight='bold')
ax_e.set_xlabel('Mean Tokens / Query', fontsize=9)
ax_e.set_ylabel('Accuracy (%)', fontsize=9)
ax_e.grid(True, linestyle='--', alpha=0.5)
ax_e.set_ylim(40, 100)

# Panel F: Difficulty
ax_f = axes[1, 2]
bars = ax_f.bar(range(4), [solve_counts.get(i, 0) for i in range(4)], color=diff_colors, alpha=0.9, edgecolor='black')
for b in bars:
    h = b.get_height()
    ax_f.annotate(f'{h} ({h/len(pivot_tree)*100:.0f}%)', (b.get_x() + b.get_width()/2, h), xytext=(0, 2), textcoords="offset points", ha='center', va='bottom', fontsize=8, fontweight='bold')
ax_f.set_xticks(range(4))
ax_f.set_xticklabels(['0/3', '1/3', '2/3', '3/3 (All)'], fontsize=9)
ax_f.set_title('F. Benchmark Question Difficulty Spectrum', fontsize=12, fontweight='bold')
ax_f.set_xlabel('Models Solving Question Correctly', fontsize=9)
ax_f.grid(axis='y', linestyle='--', alpha=0.5)

fig.suptitle('git-AI Empirical Evaluation Summary Dashboard (N=1,788 Benchmark Trials)', fontsize=16, fontweight='bold', y=0.98)
save_and_record(fig, '10_master_evaluation_dashboard.png')

# ==============================================================================
# Figure 11: Latency Scaling vs. Input Tokens (Scatter + Regression)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)

for i, m in enumerate(model_order):
    ax = axes[i]
    for b in branch_order:
        sub = df[(df['model']==m) & (df['branch_label']==b)]
        ax.scatter(sub['tokens'], sub['time'], alpha=0.45, s=25,
                   color=palette_branch[b], label=b)
        
        # Fit trend line
        z = np.polyfit(sub['tokens'], sub['time'], 1)
        p = np.poly1d(z)
        x_vals = np.linspace(sub['tokens'].min(), sub['tokens'].max(), 100)
        ax.plot(x_vals, p(x_vals), color=palette_branch[b], linewidth=2.5, linestyle='--')
        
    ax.set_title(f'{model_labels[m]}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Tokens Consumed per Query', fontsize=10, fontweight='bold')
    if i == 0:
        ax.set_ylabel('Inference Latency (seconds)', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='upper left', frameon=True, fontsize=9)

fig.suptitle('Latency Scaling vs. Token Length (Linear History Overhead vs. Tree Scaling)', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
save_and_record(fig, '11_latency_vs_tokens_regression.png')

# ==============================================================================
# Figure 12: Accuracy Across Context Length Bins
# ==============================================================================
fig, ax = plt.subplots(figsize=(10, 5.5))

df['token_bin'] = pd.qcut(df['tokens'], q=4, labels=['Q1 (Shortest Context)', 'Q2 (Medium-Short)', 'Q3 (Medium-Long)', 'Q4 (Longest Context)'])
bin_acc = df.groupby(['token_bin', 'model', 'branch_label'], observed=False)['correct_num'].mean().reset_index()
bin_acc['acc_pct'] = bin_acc['correct_num'] * 100

sns.barplot(data=bin_acc, x='token_bin', y='acc_pct', hue='model',
            palette=model_palette, ax=ax, edgecolor='black', linewidth=0.8, alpha=0.9)

ax.set_title('Accuracy Stability Across Context Length Quartiles', fontsize=13, fontweight='bold', pad=15)
ax.set_xlabel('Context Token Length Quartiles', fontsize=11, fontweight='bold')
ax.set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
ax.set_ylim(0, 105)
ax.grid(axis='y', linestyle='--', alpha=0.6)

handles, labels = ax.get_legend_handles_labels()
ax.legend(handles, [model_labels[l] for l in labels], loc='upper right', frameon=True, fontsize=10)
plt.tight_layout()
save_and_record(fig, '12_accuracy_by_context_length_bins.png')

# ==============================================================================
# Figure 13: Option Selection Bias (Model Choice Preference)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
ground_truth_dist = df[df['model']=='gemma3:4b']['answer'].value_counts(normalize=True).reindex(options) * 100

for i, m in enumerate(model_order):
    ax = axes[i]
    m_sub = df[df['model']==m]
    
    sel_lin = m_sub[m_sub['branch_label']=='Linear (Flat)']['selection'].value_counts(normalize=True).reindex(options, fill_value=0) * 100
    sel_br = m_sub[m_sub['branch_label']=='Branching (Tree)']['selection'].value_counts(normalize=True).reindex(options, fill_value=0) * 100
    
    x_opt = np.arange(len(options))
    w_opt = 0.25
    
    ax.bar(x_opt - w_opt, ground_truth_dist, w_opt, label='Ground Truth', color='#9CA3AF', alpha=0.7, edgecolor='black')
    ax.bar(x_opt, sel_lin, w_opt, label='Linear Predicted', color='#2563EB', alpha=0.85, edgecolor='black')
    ax.bar(x_opt + w_opt, sel_br, w_opt, label='Branching Predicted', color='#EA580C', alpha=0.85, edgecolor='black')
    
    ax.set_title(f'{model_labels[m]}', fontsize=12, fontweight='bold')
    ax.set_xticks(x_opt)
    ax.set_xticklabels(options, fontsize=11, fontweight='bold')
    ax.set_xlabel('Option Choice', fontsize=10, fontweight='bold')
    if i == 0:
        ax.set_ylabel('Selection Proportion (%)', fontsize=11, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.set_ylim(0, 45)
    ax.legend(loc='upper right', fontsize=8.5, frameon=True)

fig.suptitle('Option Selection Preference Bias: Ground Truth vs. Model Prediction', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
save_and_record(fig, '13_option_selection_bias.png')

# ==============================================================================
# Figure 14: Per-Question Token Savings Distribution (%)
# ==============================================================================
fig, ax = plt.subplots(figsize=(9, 5.5))

piv_tokens = df.pivot(index=['ID', 'model'], columns='branch_label', values='tokens').reset_index()
piv_tokens['token_saved'] = piv_tokens['Linear (Flat)'] - piv_tokens['Branching (Tree)']
piv_tokens['savings_pct'] = (piv_tokens['token_saved'] / piv_tokens['Linear (Flat)']) * 100

for m in model_order:
    m_data = piv_tokens[piv_tokens['model']==m]['savings_pct']
    sns.kdeplot(m_data, label=f"{model_labels[m]} (Mean: {m_data.mean():.1f}%)", 
                color=model_palette[m], fill=True, alpha=0.25, linewidth=2.5, ax=ax)

ax.axvline(0, color='black', linestyle=':', linewidth=1.5, alpha=0.7)
ax.set_title('Per-Question Token Savings Percentage Distribution (Branching vs. Linear)', fontsize=13, fontweight='bold', pad=15)
ax.set_xlabel('Token Savings Percentage (%) [Positive = Branching Saved Tokens]', fontsize=11, fontweight='bold')
ax.set_ylabel('Probability Density', fontsize=11, fontweight='bold')
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend(loc='upper left', frameon=True, fontsize=10)
sns.despine()
plt.tight_layout()
save_and_record(fig, '14_token_savings_histogram.png')

# ==============================================================================
# Figure 15: Model Prediction Agreement & Overlap Matrix
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# Under Linear Mode
piv_lin = df[df['branch_label']=='Linear (Flat)'].pivot(index='ID', columns='model', values='correct_num')
lin_agree = np.zeros((3, 3))
for i, m1 in enumerate(model_order):
    for j, m2 in enumerate(model_order):
        lin_agree[i, j] = ((piv_lin[m1] == 1) & (piv_lin[m2] == 1)).sum() / len(piv_lin) * 100

sns.heatmap(lin_agree, annot=True, fmt='.1f', cmap='YlGnBu', ax=ax1,
            xticklabels=[model_labels[m] for m in model_order],
            yticklabels=[model_labels[m] for m in model_order],
            vmin=30, vmax=100, annot_kws={'fontsize': 11, 'fontweight': 'bold'})
ax1.set_title('Linear Mode: Co-Correct Questions (%)', fontsize=12, fontweight='bold')

# Under Branching Mode
piv_tree = df[df['branch_label']=='Branching (Tree)'].pivot(index='ID', columns='model', values='correct_num')
tree_agree = np.zeros((3, 3))
for i, m1 in enumerate(model_order):
    for j, m2 in enumerate(model_order):
        tree_agree[i, j] = ((piv_tree[m1] == 1) & (piv_tree[m2] == 1)).sum() / len(piv_tree) * 100

sns.heatmap(tree_agree, annot=True, fmt='.1f', cmap='YlGnBu', ax=ax2,
            xticklabels=[model_labels[m] for m in model_order],
            yticklabels=[model_labels[m] for m in model_order],
            vmin=30, vmax=100, annot_kws={'fontsize': 11, 'fontweight': 'bold'})
ax2.set_title('Branching Mode: Co-Correct Questions (%)', fontsize=12, fontweight='bold')

fig.suptitle('Pairwise Correctness Overlap Between LLMs (N=298 SAT Questions)', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
save_and_record(fig, '15_model_disagreement_analysis.png')

print(f"\n=======================================================")
print(f" Successfully generated all {len(generated_figures)} publication figures!")
print(f" Output directory: {OUTPUT_DIR}")
print(f" Artifact directory: {ARTIFACT_DIR}")
print(f"=======================================================")
