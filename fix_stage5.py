import re

path = 'stage5_assessment.py'

# 1. 用 utf-8-sig 读，会吃掉 BOM；重写时用 utf-8 无 BOM
with open(path, 'r', encoding='utf-8-sig') as f:
    content = f.read()

# 2. 把 critic_weight 里用到矩阵乘法的部分，替换成纯逐列计算
old = '''    # 手算皮尔逊相关矩阵，避免 np.corrcoef 底层异常
    mu = X.mean(axis=0)
    Xc = X - mu
    # 分母：每列的标准差（用 ddof=0 归一化，结果与 np.corrcoef 一致）
    sd = np.sqrt((Xc * Xc).mean(axis=0))
    sd_safe = np.where(sd < 1e-12, 1.0, sd)
    Xn = Xc / sd_safe  # 标准化，常数列自动变成 0

    # R[i,j] = mean(Xn[:,i] * Xn[:,j])
    R = (Xn.T @ Xn) / n

    # 常数列的行列相关性无意义，强制设为 0（等价于独立），
    # 这样 conflict = (1 - R).sum() 中常数列的贡献为 m-1（其他列的独立性）
    R[const_mask, :] = 0.0
    R[:, const_mask] = 0.0
    np.fill_diagonal(R, 1.0)
'''

new = '''    # 完全避开矩阵乘法（某些 BLAS 构建在 @ 上也会触发底层 C 库异常）
    # 逐列对计算皮尔逊相关系数
    mu = X.mean(axis=0)
    R = np.eye(m, dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            if const_mask[i] or const_mask[j]:
                R[i, j] = R[j, i] = 0.0
                continue
            xi = X[:, i] - mu[i]
            xj = X[:, j] - mu[j]
            num = float((xi * xj).sum())
            den_i = float(np.sqrt((xi * xi).sum()))
            den_j = float(np.sqrt((xj * xj).sum()))
            if den_i < 1e-12 or den_j < 1e-12:
                R[i, j] = R[j, i] = 0.0
            else:
                R[i, j] = R[j, i] = num / (den_i * den_j)
'''

if old not in content:
    print('❌ 未找到要替换的 critic_weight 片段')
    print('请把 critic_weight 函数整段发我，我手工改')
else:
    content = content.replace(old, new)
    with open(path, 'w', encoding='utf-8') as f:  # 无 BOM
        f.write(content)
    print('✅ BOM 已清理')
    print('✅ critic_weight 已改为逐列计算（无矩阵乘法）')
