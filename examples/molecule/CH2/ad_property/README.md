# 用 CH₂ 计算解析核导数

从本目录运行。示例几何是一个非对称的三重态 CH₂ 测试构型。下面的 HF 和 PBE0 示例使用不同的电子结构模型，适合分别检查调用和输出。

## 本机先试 XSF-TDA-down

在已安装当前 XTDDFT 的 CPU 环境运行下面的代码。HF 极限不依赖 Libxc 四阶导数。

```python
from pyscf import dft, gto
from XTDDFT.utils.backend import set_backend
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down

set_backend("cpu")
mol = gto.M(atom="geometry.xyz", basis="sto-3g", spin=2, verbose=4)
mf = dft.ROKS(mol, xc="HF").run(conv_tol=1e-13, conv_tol_grad=1e-11, max_cycle=200)
assert mf.converged
td = XSF_TDA_down(mf, method=2, SA=3, davidson=False)
td.kernel(nstates=3, remove=True)
r = td.property_method(
    ("gradient", "hessian", "nac", "nac_gradient", "transition_dipole", "dipole_gradient"),
    states=(1, 2), pairs=(1, 2), engine="ad",
).kernel()
g1, g2 = r["gradient"][1], r["gradient"][2]
h1, h2 = r["hessian"][1], r["hessian"][2]
d12, jac12 = r["nac"][1, 2], r["nac_gradient"][1, 2]
mu12, dmu12 = r["transition_dipole"][1, 2], r["dipole_gradient"][1, 2]
print(h1.shape, jac12.shape, dmu12.shape)  # (9, 9) (9, 9) (3, 3, 3)
```

单独计算时，把上面从 `r =` 开始的部分替换为需要的那一行。梯度和 NAC 的
`engine` 可以选 `"manual"` 或 `"ad"`。省略 `engine` 的 `td.nac_method()` 保留原有差分行为。

```python
g1 = td.nuc_grad_method(state=1, engine="manual").kernel()
g1_ad = td.nuc_grad_method(state=1, engine="ad").kernel()
h2 = td.hessian_method(state=2).kernel()
d12 = td.nac_method((1, 2), engine="ad").kernel()[1, 2]
jac12 = td.nac_grad_method((1, 2)).kernel()[1, 2]
dmu12 = td.transition_dipole_grad_method((1, 2)).kernel()[1, 2]
g1, g2, d12 = td.nac_method((1, 2), engine="ad").kernel_with_gradients()
```

若两个最低单重态对应 S₀、S₁，XSF 的 `(1, 2)` 就表示 S₀ 和 S₁。

## GPU 合算三个方法

[run.py](run.py) 使用 [GPU 四阶 Libxc 扩展](../../../../XTDDFT/ad_property/gpu/libxc4/README.md)、
三重态 ROKS/PBE0、def2-SVP、RI-JK 和固定网格。选好一张可用的 GPU，在当前目录运行
`python -u run.py > run.log 2>&1`。切换体系时将脚本复制到单独的任务目录，提供对应的
`geometry.xyz` 并核对顶部的电荷等参数。同名输出会被覆盖。

三个方法共用同一个参考态。第 3 根只用来检查能隙。梯度和 Hessian 包含前两根，NAC 和跃迁偶极矩取 1→2。
如只需 XSF 的某项性质，求解 XSF 后直接调用上面的对应单项方法。合算多个分区时可以这样取值。

```python
from XTDDFT.XTDDFT.properties import PropertyDriver

names = ("hessian", "nac_gradient", "soc", "soc_gradient", "dipole_gradient")
r = PropertyDriver([xtda, sf, xsf], names, states=(1, 2), pairs=(1, 2), engine="ad").kernel()
h2 = r["xsf"]["hessian"][2]
dhso = r["soc_gradient"]
```

完整脚本写出的 `omega` 和 SI 中的自旋自由激发能来自已收敛的 `td.e[:2]`。响应内部按原相位精化
振幅。输出文件可在普通 NumPy 环境读取。

```python
import numpy as np

with np.load("out/xsf_ad.npz") as data:  # 也可选 xtda_ad.npz、sf_ad.npz
    g1, g2 = data["gradient"]
    h1, h2 = data["hessian"]
    d12, jac12 = data["nac"], data["nac_gradient"]
    mu12, dmu12 = data["transition_dipole"], data["dipole_gradient"]

with np.load("out/si.npz") as data:
    hso, dhso = data["hso"], data["dSOC"]
```

`h1` 和 `jac12` 按原子的 x、y、z 展平。以第一个原子的 x 位移为例，
`jac12[:, 0]` 是整条 NAC 矢量的导数，`dmu12[0, 0, :]` 是偶极的三个分量导数，
`dhso[0, 0]` 是完整的复数 SOC 矩阵导数。详见[性质计算接口](../../../../README.md#analytic-molecular-properties)。
