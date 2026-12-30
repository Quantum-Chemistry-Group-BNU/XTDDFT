# GPU4PySCF 的四阶 Libxc 扩展

分子 DFT 的 Hessian 和 NAC 核导数可能用到交换关联能密度的四阶偏导数 Lxc。
[通用求解器](../../molecular/grid.py) 在 CuPy 后端检测到扩展时使用它。无扩展时
由主机上的 PySCF Libxc 提供泛函偏导数。可设置空的 `XTDDFT_CUDA_XC4` 强制通用路径
使用主机求值。主机上实际加载的库可以这样检查。

```python
from pyscf.dft import libxc

print(libxc.libxc_version(), libxc.max_deriv_order("PBE0"))
```

通过 `PropertyDriver` 请求高阶性质时，缺少 CUDA 扩展或积分接口版本不匹配会自动转到通用求解器。
主机库和泛函仍须支持请求的导数阶数。显式调用 [`gpu_derivatives`](../__init__.py) 需要带有四阶接口的 GPU4PySCF。这里保存已在
GPU4PySCF 1.9.4、CUDA 12.4、A30、A100 和 A800 上验证的安装材料。它们用于独立的 GPU4PySCF
环境，安装 XTDDFT 不会自动修改该环境。通过 [Python 接口](libxc4.py) 调用独立的
CUDA Libxc 7.2.2，并为该库创建及释放自己的泛函句柄。四阶泛函偏导数由 Libxc 计算，
梯度变量变换和核坐标链式法则用 CuPy 完成。

[补丁](gpu4pyscf.patch) 将 `XCfun.compute(do_lxc=True)` 和
`NumInt.eval_xc_eff(deriv=4)` 接到这个扩展。前三阶的常规 GPU4PySCF 调用沿用其自带库。
扩展默认加载 `gpu4pyscf/lib/libxc4.so`，也可通过 `XTDDFT_CUDA_XC4` 指定该库的绝对路径。
不支持自定义长程参数、拉普拉斯变量或原位覆盖。目标泛函和实际加载的库都需要支持所用阶数。

## 安装到独立环境

以下命令在本目录运行，针对 Linux 和 sm_80。先激活含 PySCF 和 GPU4PySCF 1.9.4 的
独立 conda 环境并准备 Libxc 7.2.2 源码包、CMake、patchelf 和兼容的主机编译器。
[构建脚本](build.sh) 核对输入散列并创建独立构建目录。
[安装脚本](install_env.sh) 先备份该环境内的 PySCF CPU Libxc 和 GPU4PySCF 接口，
然后替换这些文件并添加 GPU 扩展。它会拒绝覆盖已安装的扩展。重装上游软件包可能覆盖补丁。

```bash
export CUDA_HOME=/usr/local/cuda-12.4
bash build.sh /path/to/libxc-7.2.2.tar.gz "$PWD/build722"
export LIBXC4_CPU="$PWD/build722/libxc.so"
export LIBXC4_CUDA="$PWD/build722/cuda722/libxc.so"
bash install_env.sh
```

选好一张空闲 GPU 并设置 `CUDA_VISIBLE_DEVICES` 后，在仓库根目录单独运行
`python -Bu system_tests/ad_property/check_libxc4.py`，核对原始和变换后的各阶导数。
