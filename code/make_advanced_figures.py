# make_all_figures.py
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from math import pi
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

# ================= 绝对路径 =================
BASE = r'C:\Users\ZQX\Desktop\2026apmcm_coding\intermediate_results'
OUT  = os.path.join(BASE, 'paper_figures')
os.makedirs(OUT, exist_ok=True)

S2_CMP   = os.path.join(BASE, 'stage2_comparison_result.csv')
S2_HIST  = os.path.join(BASE, 'stage2_history_{group}.csv')
S3_SENS  = os.path.join(BASE, 'stage3_results', 'stage3_sensitivity_stats.csv')
S5_JSON  = os.path.join(BASE, 'stage5_results', 'stage5_assumptions.json')
S6_CMP   = os.path.join(BASE, 'stage6_results', 'stage6_scenario_comparison.csv')

DPI = 300
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['savefig.bbox'] = 'tight'

# ============================================================
# Fig 1: 阶段2 五模型对比（分组柱状图）
# ============================================================
def fig1_stage2_model_compare():
    if not os.path.exists(S2_CMP): return
    df = pd.read_csv(S2_CMP, encoding='utf-8-sig')
    short = {'基线组': 'Baseline\n(Lee+A)', '单模优化组': 'Single-SAR Opt.\n(BM3D+B)',
             '单源_BM3D_LossA': 'Single-SAR\n(BM3D+A)', '单源_Lee_LossB': 'Single-SAR\n(Lee+B)',
             '多源融合组': 'Multi-Source\nFusion'}
    labels = [short.get(g, g) for g in df['group']]
    dice = (df['Dice'].astype(float) * 100).tolist()
    iou  = (df['IoU'].astype(float) * 100).tolist()
    f1   = (df['F1'].astype(float) * 100).tolist()
    err  = (df['area_rel_err'].astype(float) * 100).tolist()

    x = np.arange(len(labels)); w = 0.20
    fig, ax = plt.subplots(figsize=(12, 6), dpi=DPI)
    b1 = ax.bar(x - 1.5*w, dice, w, label='Dice (%)', color='#2ecc71')
    b2 = ax.bar(x - 0.5*w, iou,  w, label='IoU (%)',  color='#3498db')
    b3 = ax.bar(x + 0.5*w, f1,   w, label='F1 (%)',   color='#9b59b6')
    b4 = ax.bar(x + 1.5*w, err,  w, label='Area Rel. Error (%)', color='#e74c3c')
    for bars in (b1, b2, b3):
        for b in bars: ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.8, f'{b.get_height():.1f}', ha='center', va='bottom', fontsize=7)
    for b in b4: ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.8, f'{b.get_height():.2f}', ha='center', va='bottom', fontsize=8, color='#c0392b', fontweight='bold')

    if 'is_best' in df.columns: best_idx = df.index[df['is_best'] == True][0]
    else: best_idx = int(df['area_rel_err'].astype(float).idxmin())
    ax.annotate('★ BEST', xy=(x[best_idx], max(dice)*1.12), ha='center', fontsize=14, color='#f39c12', fontweight='bold')

    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Value (%)', fontsize=11); ax.set_title('Model Comparison (5 Groups) — Dice / IoU / F1 / Area Error', fontsize=13, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9, ncol=4); ax.set_ylim(0, 105); ax.grid(axis='y', alpha=0.3, linestyle=':')
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig1_stage2_model_compare.png'), dpi=DPI); plt.close()
    print('[Fig1] 柱状图完成')

# ============================================================
# Fig 2: 阶段2 2×2 析因矩阵热力图
# ============================================================
def fig2_stage2_factorial():
    if not os.path.exists(S2_CMP): return
    df = pd.read_csv(S2_CMP, encoding='utf-8-sig')
    single = df[df['input_mode'] == 'sar'].copy()
    if len(single) < 4: return

    rows, cols = ['lee', 'bm3d'], ['A', 'B']
    dice_mat, err_mat = np.zeros((2, 2)), np.zeros((2, 2))
    for _, r in single.iterrows():
        ri = rows.index(r['filter_method']); ci = cols.index(r['loss'])
        dice_mat[ri, ci] = float(r['Dice']); err_mat[ri, ci] = float(r['area_rel_err'])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=DPI)
    ax = axes[0]; im = ax.imshow(dice_mat, cmap='YlGn', aspect='auto', vmin=0.75, vmax=0.85)
    ax.set_xticks([0,1]); ax.set_xticklabels(['LossA\n(CE+Dice+Edge)', 'LossB\n(Tversky+Focal)'], fontsize=10)
    ax.set_yticks([0,1]); ax.set_yticklabels(['Lee', 'BM3D'], fontsize=11)
    for i in range(2):
        for j in range(2): ax.text(j, i, f'{dice_mat[i,j]:.4f}', ha='center', va='center', fontsize=14, fontweight='bold', color='white' if dice_mat[i,j] > 0.82 else 'black')
    ax.set_title('Dice Coefficient (2×2 Factorial)', fontsize=12, fontweight='bold'); plt.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[1]; im = ax.imshow(err_mat*100, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=12)
    ax.set_xticks([0,1]); ax.set_xticklabels(['LossA\n(CE+Dice+Edge)', 'LossB\n(Tversky+Focal)'], fontsize=10)
    ax.set_yticks([0,1]); ax.set_yticklabels(['Lee', 'BM3D'], fontsize=11)
    for i in range(2):
        for j in range(2): ax.text(j, i, f'{err_mat[i,j]*100:.2f}%', ha='center', va='center', fontsize=14, fontweight='bold', color='white' if err_mat[i,j]*100 > 7 else 'black')
    ax.set_title('Area Relative Error (%)', fontsize=12, fontweight='bold'); plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig2_stage2_factorial.png'), dpi=DPI); plt.close()
    print('[Fig2] 析因图完成')

# ============================================================
# Fig 3: 阶段3 灵敏度曲线
# ============================================================
def fig3_stage3_sensitivity():
    if not os.path.exists(S3_SENS): return
    df = pd.read_csv(S3_SENS, encoding='utf-8-sig')
    xs, ys = df['sigma_pct'].astype(float).tolist(), (df['mismatch_rate'].astype(float) * 100).tolist()
    ups, downs = (df['upgrade_rate'].astype(float) * 100).tolist(), (df['downgrade_rate'].astype(float) * 100).tolist()

    xs_plot = np.concatenate(([0.0], np.array(xs))); ys_plot = np.concatenate(([0.0], np.array(ys)))
    y_at_116 = float(np.interp(1.16, xs_plot, ys_plot))

    fig, ax = plt.subplots(figsize=(9, 6), dpi=DPI)
    ax.plot(xs, ys, marker='o', linewidth=2.5, markersize=9, color='#c0392b', markerfacecolor='white', markeredgewidth=2, label='Overall mismatch rate', zorder=3)
    ax.plot(xs, ups, marker='^', linewidth=1.5, markersize=7, color='#e67e22', markerfacecolor='white', markeredgewidth=1.5, label='Upgrade rate', linestyle='--', zorder=2)
    ax.plot(xs, downs, marker='v', linewidth=1.5, markersize=7, color='#2980b9', markerfacecolor='white', markeredgewidth=1.5, label='Downgrade rate', linestyle='--', zorder=2)
    for x, y in zip(xs, ys): ax.annotate(f'{y:.2f}%', (x, y), xytext=(8, 10), textcoords='offset points', fontsize=9, color='#c0392b', fontweight='bold')

    ax.axvline(1.16, color='red', linestyle='-', linewidth=2, alpha=0.8, label='Stage-2 measured error = 1.16%', zorder=1)
    ax.plot([1.16], [y_at_116], marker='X', markersize=14, color='red', zorder=5)
    ax.annotate(f'At σ=1.16%:\nmismatch = {y_at_116:.2f}%\n(negligible)', xy=(1.16, y_at_116), xytext=(6, 25), textcoords='offset points', fontsize=10, color='darkred', fontweight='bold', bbox=dict(boxstyle='round,pad=0.5', facecolor='#fff5f5', edgecolor='red', alpha=0.9), arrowprops=dict(arrowstyle='->', color='red', lw=1.5))

    ax.set_xlabel('Injected Area Error Level σ (%)', fontsize=12); ax.set_ylabel('Mismatch Rate (%)', fontsize=12)
    ax.set_title('Sensitivity of Flood Intensity Classification\n(Monte Carlo, 10,000 runs)', fontsize=13, fontweight='bold')
    ax.grid(alpha=0.3, linestyle=':'); ax.set_xticks(xs); ax.set_xlim(0, max(xs)+0.5); ax.set_ylim(0, max(ys)*1.35); ax.legend(loc='upper left', fontsize=9.5)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig3_stage3_sensitivity.png'), dpi=DPI); plt.close()
    print('[Fig3] 灵敏度曲线完成')

# ============================================================
# Fig 4: 阶段5 7项指标权重对比
# ============================================================
def fig4_stage5_weights():
    if not os.path.exists(S5_JSON): return
    with open(S5_JSON, 'r', encoding='utf-8') as f: d = json.load(f)
    names_cn = [it['label'] for it in d['indicators']]
    keys = [it['name'] for it in d['indicators']]
    w_ent = [d['weights']['entropy'][k] for k in keys]
    w_cri = [d['weights']['critic'][k] for k in keys]
    w_com = [d['weights']['combined'][k] for k in keys]

    x = np.arange(len(names_cn)); w = 0.26
    fig, ax = plt.subplots(figsize=(13, 5.5), dpi=DPI)
    b1 = ax.bar(x - w, w_ent, w, label='Entropy Weight', color='#3498db', alpha=0.85)
    b2 = ax.bar(x,     w_cri, w, label='CRITIC Weight',  color='#e67e22', alpha=0.85)
    b3 = ax.bar(x + w, w_com, w, label='Combined Weight', color='#9b59b6', alpha=0.9)
    for bars in (b1, b2, b3):
        for b in bars: ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.005, f'{b.get_height():.3f}', ha='center', va='bottom', fontsize=7.5)

    ax.set_xticks(x); ax.set_xticklabels(names_cn, fontsize=9)
    ax.set_ylabel('Weight Value', fontsize=11); ax.set_title('Indicator Weights: Entropy vs CRITIC vs Combined', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10); ax.grid(axis='y', alpha=0.3, linestyle=':')
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig4_stage5_weights.png'), dpi=DPI); plt.close()
    print('[Fig4] 权重图完成')

# ============================================================
# Fig 5: 阶段5 一致性检验热力图
# ============================================================
def fig5_stage5_consistency():
    if not os.path.exists(S5_JSON): return
    with open(S5_JSON, 'r', encoding='utf-8') as f: d = json.load(f)
    cv = d['consistency']['cross_validation']
    seqs = ['TOPSIS(熵权)', 'TOPSIS(CRITIC)', 'VIKOR(熵权)', 'VIKOR(CRITIC)', 'TOPSIS(组合)', 'VIKOR(组合)']
    short = ['TOPSIS\n(Entropy)', 'TOPSIS\n(CRITIC)', 'VIKOR\n(Entropy)', 'VIKOR\n(CRITIC)', 'TOPSIS\n(Combined)', 'VIKOR\n(Combined)']
    n = len(seqs); mat = np.eye(n)
    for c in cv:
        i, j = seqs.index(c['a']), seqs.index(c['b'])
        mat[i, j] = mat[j, i] = c['rho']

    fig, ax = plt.subplots(figsize=(9, 7.5), dpi=DPI)
    im = ax.imshow(mat, cmap='RdYlGn', vmin=0.6, vmax=1.0, aspect='equal')
    for i in range(n):
        for j in range(n):
            v = mat[i, j]; color = 'white' if v > 0.92 else 'black'; weight = 'bold' if v > 0.8 and i != j else 'normal'
            ax.text(j, i, f'{v:.3f}', ha='center', va='center', fontsize=10, color=color, fontweight=weight)
    ax.set_xticks(range(n)); ax.set_xticklabels(short, fontsize=8.5)
    ax.set_yticks(range(n)); ax.set_yticklabels(short, fontsize=8.5)
    ax.set_title(f'Spearman Rank Correlation Matrix (6 Variants)\nPrimary rho = {d["consistency"]["primary"]["rho"]:.4f}', fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Spearman ρ')
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig5_stage5_consistency.png'), dpi=DPI); plt.close()
    print('[Fig5] 一致性热力图完成')

# ============================================================
# Fig 6: 阶段6 双场景疏散对比
# ============================================================
def fig6_stage6_evacuation():
    if not os.path.exists(S6_CMP): return
    df = pd.read_csv(S6_CMP, encoding='utf-8-sig'); d = dict(zip(df['metric'], zip(df['baseline'], df['planned'])))
    def get(key): 
        b, p = d.get(key, (0, 0)); return (float(b) if pd.notnull(b) else 0.0), (float(p) if pd.notnull(p) else 0.0)
    cov_b, cov_p = get('coverage_rate'); pop_b, pop_p = get('assigned_population'); unpop_b, unpop_p = get('unassigned_population'); shel_b, shel_p = get('n_shelters')

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=DPI)
    ax = axes[0]; bars = ax.bar(['Baseline\n(OSM only)', 'Planned\n(+134 temp.)'], [cov_b*100, cov_p*100], color=['#95a5a6', '#e74c3c'], edgecolor='black', linewidth=1.5)
    for b, v in zip(bars, [cov_b, cov_p]): ax.text(b.get_x()+b.get_width()/2, b.get_height()+1.5, f'{v*100:.2f}%', ha='center', fontsize=13, fontweight='bold')
    ax.set_ylabel('Evacuation Coverage (%)', fontsize=11); ax.set_title('Coverage Rate', fontsize=12, fontweight='bold'); ax.grid(axis='y', alpha=0.3, linestyle=':'); ax.set_ylim(0, max(cov_b, cov_p)*100*1.3)

    ax = axes[1]; bars = ax.bar(['Baseline', 'Planned'], [shel_b, shel_p], color=['#95a5a6', '#3498db'], edgecolor='black', linewidth=1.5)
    for b, v in zip(bars, [shel_b, shel_p]): ax.text(b.get_x()+b.get_width()/2, b.get_height()+3, f'{int(v)}', ha='center', fontsize=14, fontweight='bold')
    ax.set_ylabel('Number of Shelters', fontsize=11); ax.set_title('Shelter Count', fontsize=12, fontweight='bold'); ax.grid(axis='y', alpha=0.3, linestyle=':'); ax.set_ylim(0, shel_p*1.2)

    ax = axes[2]; x = np.arange(2); w = 0.5
    ax.bar(x, [pop_b/1000, pop_p/1000], w, label='Assigned (×1000)', color='#2ecc71', edgecolor='black')
    ax.bar(x, [unpop_b/1000, unpop_p/1000], w, bottom=[pop_b/1000, pop_p/1000], label='Unassigned (×1000)', color='#e74c3c', edgecolor='black')
    for i, (a, u) in enumerate([(pop_b, unpop_b), (pop_p, unpop_p)]):
        ax.text(i, (a+u)/1000 + 8, f'Total: {(a+u)/1000:.0f}k', ha='center', fontsize=10, fontweight='bold')
        ax.text(i, a/2000, f'{a/1000:.1f}k\n(assigned)', ha='center', fontsize=9, color='white', fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(['Baseline', 'Planned']); ax.set_ylabel('Population (×1000)', fontsize=11); ax.set_title('Population Distribution', fontsize=12, fontweight='bold'); ax.legend(fontsize=10, loc='upper right'); ax.grid(axis='y', alpha=0.3, linestyle=':')

    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig6_stage6_evacuation.png'), dpi=DPI); plt.close()
    print('[Fig6] 双场景疏散对比完成')

# ============================================================
# Fig 7: 五模型雷达图
# ============================================================
def fig7_radar():
    if not os.path.exists(S2_CMP): return
    df = pd.read_csv(S2_CMP, encoding='utf-8-sig')
    categories = ['Dice', 'IoU', 'F1', 'OA', '1 - Area Error']
    N = len(categories); angles = [n / float(N) * 2 * pi for n in range(N)]; angles += angles[:1]
    fig, ax = plt.subplots(figsize=(8, 8), dpi=DPI, subplot_kw=dict(polar=True))
    colors = ['#9b59b6', '#3498db', '#f1c40f', '#e67e22', '#e74c3c']
    labels = ['Baseline', 'Single-SAR Opt.', 'Single-SAR A', 'Single-SAR B', 'Multi-Source Fusion']
    for i, row in df.iterrows():
        err_fix = max(0, 1.0 - float(row['area_rel_err']))
        values = [float(row['Dice']), float(row['IoU']), float(row['F1']), float(row['OA']), err_fix]; values += values[:1]
        ax.plot(angles, values, linewidth=2.5, linestyle='solid', label=labels[i] if i < len(labels) else row['group'], color=colors[i % len(colors)])
        if i == 4: ax.fill(angles, values, color=colors[i % len(colors)], alpha=0.25)
    ax.set_theta_offset(pi / 2); ax.set_theta_direction(-1); ax.set_xticks(angles[:-1]); ax.set_xticklabels(categories, fontsize=13, fontweight='bold')
    ax.set_ylim(0, 1.0); ax.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.7)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10); plt.title('Multi-dimensional Performance Comparison', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig7_radar_5models.png'), dpi=DPI, bbox_inches='tight'); plt.close()
    print('[Fig7] 雷达图完成')

# ============================================================
# Fig 8: 阶段4+5 空间双联图
# ============================================================
def fig8_dual_map():
    p4_img = os.path.join(BASE, 'stage4_results', 'stage4_hengzhou_inundation_map.png')
    p5_img = os.path.join(BASE, 'stage5_results', 'stage5_risk_map.png')
    if not (os.path.exists(p4_img) and os.path.exists(p5_img)): return
    img4 = Image.open(p4_img); img5 = Image.open(p5_img); h = 800
    img4 = img4.resize((int(img4.width * (h / img4.height)), h), Image.LANCZOS)
    img5 = img5.resize((int(img5.width * (h / img5.height)), h), Image.LANCZOS)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=DPI)
    axes[0].imshow(img4); axes[0].set_title('(a) Problem 3: New Inundation Map', fontsize=14, fontweight='bold'); axes[0].axis('off')
    axes[1].imshow(img5); axes[1].set_title('(b) Problem 4: Comprehensive Risk Map', fontsize=14, fontweight='bold'); axes[1].axis('off')
    fig.text(0.5, 0.5, '→\nSpatial\nCorrelation', ha='center', va='center', fontsize=18, fontweight='bold', color='#2980b9', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig8_dual_spatial_map.png'), dpi=DPI, bbox_inches='tight'); plt.close()
    print('[Fig8] 双联图完成')

if __name__ == '__main__':
    print('='*50); print('开始生成 8 张一等奖级别图表'); print('='*50)
    fig1_stage2_model_compare()
    fig2_stage2_factorial()
    fig3_stage3_sensitivity()
    fig4_stage5_weights()
    fig5_stage5_consistency()
    fig6_stage6_evacuation()
    fig7_radar()
    fig8_dual_map()
    print('='*50); print(f'全部完成！文件在: {OUT}'); print('='*50)