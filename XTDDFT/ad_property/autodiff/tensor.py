"""实数静态张量图。构图时只有形状和标量，数值数组仅在生成的函数中出现。"""

import keyword
import operator
from dataclasses import dataclass
from math import prod
from numbers import Real
from string import ascii_letters

import numpy as np
from opt_einsum.parser import parse_einsum_input


def _shape(shape):
    shape = tuple(map(operator.index, shape))
    if min(shape, default=0) < 0:
        raise ValueError(f"Negative dimension {shape}")
    return shape


def _axes(axes, ndim):
    result = tuple(i + ndim if i < 0 else i for i in map(operator.index, axes))
    if len(set(result)) != len(result) or any(i < 0 or i >= ndim for i in result):
        raise ValueError(f"Invalid axes {axes} for rank {ndim}")
    return result


def _tensor(value):
    if isinstance(value, Accumulator):
        return value.value
    if isinstance(value, Tensor):
        return value
    if isinstance(value, Real) and np.isfinite(value):
        return Tensor("scalar", (), data=float(value))
    raise TypeError("Use a named real input for arrays and a finite real number for constants")


def variable(name, shape=()):
    if not name.isidentifier() or keyword.iskeyword(name) or name in ("xp", "contract"):
        raise ValueError(f"Invalid input name {name!r}")
    return Tensor("input", _shape(shape), data=name)


def zeros(shape):
    return Tensor("zeros", _shape(shape))


def _zero(x):
    return x.op == "zeros" or (x.op == "scalar" and x.data == 0)


class Accumulator:
    """每次原位写入产生新节点。别名共享当前值，已读取的表达式保留旧版本。"""

    def __init__(self, value):
        self.value = _tensor(value)

    def __bool__(self):
        return bool(self.value)

    def __iadd__(self, delta):
        self.value = self.value + _tensor(delta).broadcast_to(self.value.shape)
        return self

    def __isub__(self, delta):
        return self.__iadd__(-_tensor(delta))

    def __getitem__(self, key):
        return self.value[key]

    def __setitem__(self, key, value):
        self.value = self.value.set_at(key, value)


@dataclass(eq=False, frozen=True)
class Tensor:
    op: str
    shape: tuple
    args: tuple = ()
    data: object = None

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return prod(self.shape)

    def __bool__(self):
        raise TypeError("A symbolic value cannot determine control flow")

    __hash__ = object.__hash__

    def __eq__(self, other):
        raise TypeError("Symbolic equality cannot determine control flow. Use is for identity.")

    def __array__(self, *args, **kwargs):
        raise TypeError("Cannot convert a symbolic tensor to a numerical array")

    def __iter__(self):
        return (self[i] for i in range(self.shape[0]))

    def __add__(self, other):
        other = _tensor(other)
        shape = np.broadcast_shapes(self.shape, other.shape)
        if _zero(self) and shape == other.shape:
            return other
        if _zero(other) and shape == self.shape:
            return self
        return Tensor("+", shape, (self, other))

    __radd__ = __add__

    def __neg__(self):
        if _zero(self):
            return self
        if self.op == "neg":
            return self.args[0]
        return Tensor("neg", self.shape, (self,))

    def __sub__(self, other):
        return self + (-_tensor(other))

    def __rsub__(self, other):
        return _tensor(other) + (-self)

    def __mul__(self, other):
        other = _tensor(other)
        shape = np.broadcast_shapes(self.shape, other.shape)
        if _zero(self) or _zero(other):
            return zeros(shape)
        if other.op == "scalar" and other.data == 1:
            return self
        if self.op == "scalar" and self.data == 1:
            return other
        return Tensor("*", shape, (self, other))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = _tensor(other)
        if other.op == "scalar":
            return self * (1 / other.data)
        return Tensor("/", np.broadcast_shapes(self.shape, other.shape), (self, other))

    def __rtruediv__(self, other):
        return _tensor(other) / self

    def __matmul__(self, other):
        other = _tensor(other)
        if not self.ndim or not other.ndim:
            raise ValueError("matmul requires non-scalar operands")
        if self.shape[-1] != other.shape[-1 if other.ndim == 1 else -2]:
            raise ValueError(f"matmul shapes {self.shape} and {other.shape}")
        if self.ndim == 1 or other.ndim == 1:
            return (
                einsum("...i,i->...", self, other)
                if other.ndim == 1
                else einsum("i,...ij->...j", self, other)
            )
        batch = np.broadcast_shapes(self.shape[:-2], other.shape[:-2])
        return Tensor("@", (*batch, self.shape[-2], other.shape[-1]), (self, other))

    def dot(self, other):
        other = _tensor(other)
        if self.ndim > 2 or other.ndim > 2:
            raise NotImplementedError("dot requires vectors or matrices, use einsum for higher ranks")
        return self @ other

    def conj(self):
        return self  # 限定实数，生成函数入口拒绝复数数组。

    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], tuple):
            axes = axes[0]
        axes = _axes(axes or tuple(reversed(range(self.ndim))), self.ndim)
        if len(axes) != self.ndim:
            raise ValueError("Missing axis")
        if axes == tuple(range(self.ndim)):
            return self
        return Tensor("transpose", tuple(self.shape[i] for i in axes), (self,), axes)

    @property
    def T(self):
        return self.transpose()

    def swapaxes(self, i, j):
        axes = list(range(self.ndim))
        axes[i], axes[j] = axes[j], axes[i]
        return self.transpose(*axes)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if shape.count(-1) == 1 and prod(shape) != 0:
            shape = tuple(self.size // -prod(shape) if d == -1 else d for d in shape)
        shape = _shape(shape)
        if prod(shape) != self.size:
            raise ValueError(f"Cannot reshape {self.shape} to {shape}")
        return self if shape == self.shape else Tensor("reshape", shape, (self,))

    def broadcast_to(self, shape):
        shape = _shape(shape)
        if shape != np.broadcast_shapes(shape, self.shape):
            raise ValueError(f"Cannot broadcast {self.shape} to {shape}")
        return self if shape == self.shape else Tensor("broadcast", shape, (self,))

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        for i in key:
            if (
                i is not None
                and i is not Ellipsis
                and (isinstance(i, bool) or not isinstance(i, (int, np.integer, slice)))
            ):
                raise NotImplementedError("Only basic slices, integers, newaxis and ellipsis are supported")
        key = tuple(int(k) if isinstance(k, np.integer) else k for k in key)
        dummy = np.lib.stride_tricks.as_strided(np.empty(1), self.shape, (0,) * self.ndim)
        return Tensor("slice", dummy[key].shape, (self,), key)

    def __setitem__(self, key, value):
        raise NotImplementedError("Use Accumulator(x) for indexed writes, or x.add_at / x.set_at")

    def add_at(self, key, delta):
        part = self[key]
        return self + Tensor("scatter", self.shape, (_tensor(delta).broadcast_to(part.shape),), part.data)

    def set_at(self, key, value):
        part = self[key]
        return Tensor("set", self.shape, (self, _tensor(value).broadcast_to(part.shape)), part.data)

    def sum(self, axis=None, keepdims=False):
        if axis is None:
            axis = tuple(range(self.ndim))
        axes = _axes(axis if isinstance(axis, tuple) else (axis,), self.ndim)
        shape = tuple(1 if i in axes else n for i, n in enumerate(self.shape) if keepdims or i not in axes)
        return Tensor("sum", shape, (self,), (axes, keepdims))

    def trace(self, axis1=0, axis2=1):
        i, j = _axes((axis1, axis2), self.ndim)
        if self.shape[i] != self.shape[j]:
            raise NotImplementedError("Trace requires a square block")
        labels = list(ascii_letters[: self.ndim])
        labels[j] = labels[i]
        out = "".join(c for k, c in enumerate(labels) if k not in (i, j))
        return einsum("".join(labels) + "->" + out, self)


def concatenate(values, axis=0):
    values = tuple(values)
    if not values:
        raise ValueError("Need at least one tensor")
    shape = list(values[0].shape)
    (axis,) = _axes((axis,), len(shape))
    for x in values:
        if x.ndim != len(shape) or any(x.shape[j] != n for j, n in enumerate(shape) if j != axis):
            raise ValueError("Incompatible blocks")
    shape[axis] = sum(x.shape[axis] for x in values)
    return Tensor("concat", tuple(shape), values, axis)


def einsum(equation, *args):
    """在构图时展开省略号并检查每个指标，反向收缩沿用显式输出顺序。"""
    args = tuple(map(_tensor, args))
    inputs, output, _ = parse_einsum_input((equation, *(x.shape for x in args)), shapes=True)
    terms = inputs.split(",")
    if len(terms) != len(args) or len(set(output)) != len(output):
        raise ValueError(f"Invalid einsum {equation}")
    dims = {}
    for term, x in zip(terms, args):
        if len(term) != x.ndim:
            raise ValueError(f"Rank mismatch in {equation}: {x.shape}")
        local = {}
        for c, n in zip(term, x.shape):
            if local.setdefault(c, n) != n:
                raise ValueError(f"Unequal diagonal dimensions in {term}")
            dims[c] = np.broadcast_shapes((dims.get(c, 1),), (n,))[0]
    shape = tuple(dims[i] for i in output)
    if any(_zero(x) for x in args):
        return zeros(shape)
    # 去掉反向标量种子，避免在 GPU 上为乘以 1 发起收缩。
    if any(x.op == "scalar" for x in args):
        factor = prod(x.data for x in args if x.op == "scalar")
        keep = [(term, x) for term, x in zip(terms, args) if x.op != "scalar"]
        if not keep:
            return _tensor(factor)
        terms, args = zip(*keep)
        return einsum(",".join(terms) + "->" + output, *args) * factor
    if len(args) == 1 and inputs == output:
        return args[0]
    return Tensor("einsum", shape, args, (tuple(terms), output))
