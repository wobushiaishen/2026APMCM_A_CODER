# make_appendix_figures.py
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ================= 绝对路径 =================
BASE = r'C:\Users\ZQX\Desktop\2026apmcm_coding\intermediate_results'
OUT  = os.path.join(BASE, 'paper_figures')
os.makedirs(OUT, exist_ok=True)

DPI = 300
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# Fig 9: 阶段2 分地物误差 FN/FP 柱状图 (回应 Problem 1)
# ============================================================
def fig9_landcover_error():
    cmp_path = os.path.join(BASE, 'stage2_comparison_result.csv')
    if not os.path.exists(cmp_path): return
    df = pd.read_csv(cmp_path, encoding='utf-8-sig')
    if 'FN_veg' not in df.columns: return
    
    groups = df['group'].tolist()
    short = {'基线组': 'Baseline', '单模优化组': 'BM3D+B', 
             '单源_BM3D_LossA': 'BM3D+A', '单源_Lee_LossB': 'Lee+B', 
             '多源融合组': 'Fusion'}
    labels = [short.get(g, g) for g in groups]
    
    fn_veg = (df['FN_veg'].astype(float)*100).tolist()
    fn_crop = (df['FN_crop'].astype(float)*100).tolist()
    fn_build = (df['FN_build'].astype(float)*100).tolist()
    fp_veg = (df['FP_veg'].astype(float)*100).tolist()
    fp_crop = (df['FP_crop'].astype(float)*100).tolist()
    fp_build = (df['FP_build'].astype(float)*100).tolist()

    x = np.arange(len(labels)); w = 0.13
    fig, ax = plt.subplots(figsize=(13, 6), dpi=DPI)
    ax.bar(x-2.5*w, fn_veg, w, label='FN Vegetation', color='#2ecc71', alpha=0.85)
    ax.bar(x-1.5*w, fn_crop, w, label='FN Cropland', color='#f1c40f', alpha=0.85)
    ax.bar(x-0.5*w, fn_build, w, label='FN Building', color='#e67e22', alpha=0.85)
    ax.bar(x+0.5*w, fp_veg, w, label='FP Vegetation', color='#3498db', alpha=0.85)
    ax.bar(x+1.5*w, fp_crop, w, label='FP Cropland', color='#9b59b6', alpha=0.85)
    ax.bar(x+2.5*w, fp_build, w, label='FP Building', color='#e74c3c', alpha=0.85)

    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel('Error Rate (%)', fontsize=11)
    ax.set_title('False Negative / False Positive Rate by Land Cover Type\n(Problem 1: Impact of Land Cover)', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9, ncol=2); ax.grid(axis='y', alpha=0.3, linestyle=':')
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig9_landcover_error.png'), dpi=DPI); plt.close()
    print('[Fig9] 分地物误差图完成')

# ============================================================
# Fig 10: 阶段4 跨域迁移三策略对比图 (回应 Problem 3)
# ============================================================
def fig10_stage4_strategy():
    cmp_path = os.path.join(BASE, 'stage4_results', 'stage4_method_comparison.csv')
    if not os.path.exists(cmp_path): return
    df = pd.read_csv(cmp_path, encoding='utf-8-sig')
    
    labels = df['method_cn'].tolist()
    area = df['new_inundation_km2'].astype(float).tolist()
    conf = (df['high_conf_ratio'].astype(float) * 100).tolist()
    
    x = np.arange(len(labels))
    fig, ax1 = plt.subplots(figsize=(10, 5), dpi=DPI)
    
    color = '#3498db'
    ax1.set_xlabel('Transfer Strategy', fontsize=12)
    ax1.set_ylabel('New Inundation Area (km²)', color=color, fontsize=12)
    bars = ax1.bar(x - 0.15, area, 0.3, color=color, alpha=0.8, label='Area (km²)')
    ax1.tick_params(axis='y', labelcolor=color)
    for b, v in zip(bars, area):
        ax1.text(b.get_x()+b.get_width()/2, b.get_height()+0.1, f'{v:.2f}', ha='center', color=color, fontweight='bold')

    ax2 = ax1.twinx()
    color = '#e67e22'
    ax2.set_ylabel('High Confidence Ratio (%)', color=color, fontsize=12)
    bars2 = ax2.bar(x + 0.15, conf, 0.3, color=color, alpha=0.8, label='Confidence (%)')
    ax2.tick_params(axis='y', labelcolor=color)
    for b, v in zip(bars2, conf):
        ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f'{v:.1f}%', ha='center', color=color, fontweight='bold')

    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=10)
    plt.title('Cross-Domain Transfer Strategy Comparison (Hengzhou)', fontsize=13, fontweight='bold')
    fig.tight_layout(); plt.savefig(os.path.join(OUT, 'fig10_stage4_strategy.png'), dpi=DPI); plt.close()
    print('[Fig10] 三策略对比图完成')

# ============================================================
# Fig 11: 阶段6 瓶颈路段 Top10 与 避难所负载
# ============================================================
def fig11_stage6_bottlenecks():
    json_path = os.path.join(BASE, 'stage6_results', 'stage6_assumptions.json')
    if not os.path.exists(json_path): return
    with open(json_path, 'r', encoding='utf-8') as f: d = json.load(f)
    
    # 1. 瓶颈路段
    bottlenecks = d.get('bottlenecks', {}).get('planned_items', [])[:10]
    if bottlenecks:
        pops = [b['through_population'] for b in bottlenecks]
        labels = [f"Seg {i+1}" for i in range(len(bottlenecks))]
        
        fig, ax = plt.subplots(figsize=(10, 5), dpi=DPI)
        bars = ax.barh(labels, pops, color='#e74c3c', alpha=0.8)
        for b, v in zip(bars, pops):
            ax.text(b.get_width()+100, b.get_y()+b.get_height()/2, f'{int(v):,}', va='center', fontsize=10)
        ax.set_xlabel('Through Population', fontsize=12)
        ax.set_title('Top 10 Bottleneck Road Segments (Planned Scenario)', fontsize=13, fontweight='bold')
        ax.invert_yaxis()
        plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig11_stage6_bottlenecks.png'), dpi=DPI); plt.close()
        print('[Fig11] 瓶颈路段图完成')

    # 2. 避难所负载率
    csv_path = os.path.join(BASE, 'stage6_results', 'stage6_shelter_planned.csv')
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        util = df['utilization'].astype(float) * 100
        fig, ax = plt.subplots(figsize=(8, 5), dpi=DPI)
        ax.hist(util, bins=20, color='#2ecc71', edgecolor='black', alpha=0.7)
        ax.axvline(util.mean(), color='red', linestyle='--', label=f'Mean: {util.mean():.1f}%')
        ax.set_xlabel('Utilization Rate (%)', fontsize=12)
        ax.set_ylabel('Number of Shelters', fontsize=12)
        ax.set_title('Shelter Utilization Distribution (Planned Scenario)', fontsize=13, fontweight='bold')
        ax.legend()
        plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig12_stage6_utilization.png'), dpi=DPI); plt.close()
        print('[Fig12] 避难所负载图完成')

# ============================================================
# Fig 13: 阶段2 训练收敛曲线 (放附录)
# ============================================================
def fig13_training_curves():
    hist_path = os.path.join(BASE, 'stage2_history_多源融合组.csv')
    if not os.path.exists(hist_path): return
    df = pd.read_csv(hist_path, encoding='utf-8-sig')
    
    fig, ax1 = plt.subplots(figsize=(8, 5), dpi=DPI)
    ax1.plot(df['epoch'], df['loss'], color='#e74c3c', label='Training Loss')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', color='#e74c3c', fontsize=12)
    ax1.tick_params(axis='y', labelcolor='#e74c3c')
    
    ax2 = ax1.twinx()
    ax2.plot(df['epoch'], df['dice'] * 100, color='#3498db', label='Val Dice (%)')
    ax2.set_ylabel('Validation Dice (%)', color='#3498db', fontsize=12)
    ax2.tick_params(axis='y', labelcolor='#3498db')
    
    plt.title('Training Convergence of Multi-Source Fusion Model', fontsize=13, fontweight='bold')
    fig.tight_layout(); plt.savefig(os.path.join(OUT, 'fig13_training_curves.png'), dpi=DPI); plt.close()
    print('[Fig13] 训练曲线图完成')

if __name__ == '__main__':
    print('='*50); print('开始生成辅助/附录图表'); print('='*50)
    fig9_landcover_error()
    fig10_stage4_strategy()
    fig11_stage6_bottlenecks()
    fig13_training_curves()
    print('='*50); print('附录图生成完毕！'); print('='*50)