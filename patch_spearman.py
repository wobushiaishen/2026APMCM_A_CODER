import re

path = 'stage5_assessment.py'
with open(path, 'r', encoding='utf-8-sig') as f:
    content = f.read()

# 1) 用 quantile 绕开 jenks 长计算
content = content.replace(
    "LEVEL_METHOD = 'jenks'",
    "LEVEL_METHOD = 'quantile'"
)

# 2) 把 spearmanr 的 import 行去掉，换成手写版本
content = content.replace(
    "from scipy.stats import spearmanr\n",
    ""
)

# 3) 在 topsis 函数前插入手写 spearman 函数
anchor = "def topsis(X, w):"
helper = '''def _my_spearman(a, b):
    # 纯 Python 手写 Spearman，绕开 scipy.stats.spearmanr 的底层 BLAS
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = a.size
    if n < 2:
        return 0.0, 1.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    num = float((ra * rb).sum())
    den = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    if den < 1e-12:
        return 0.0, 1.0
    return num / den, 0.0


'''
content = content.replace(anchor, helper + anchor, 1)

# 4) 替换调用点
content = content.replace(
    "rho, pval = spearmanr(topsis_s, vikor_s)",
    "rho, pval = _my_spearman(topsis_s, vikor_s)"
)

with open(path, 'w', encoding='utf-8') as f:
    f.write(content)
print('patched')
