"""对照独立的 PyTorch Autograd。生产代码及其生成器均不导入 torch。"""

import os

import numpy as np
from XTDDFT.utils.backend import asnumpy, set_backend, xp
from XTDDFT.XTDDFT.ad_property.autodiff import (
    Accumulator,
    Tensor,
    concatenate,
    einsum,
    jvp,
    variable,
    vjp,
)
from XTDDFT.XTDDFT.ad_property.autodiff.emit import HEADER, function


def products(e, cat, a, b, c):
    shared = a @ b
    return e("...ij,jk,kl->...li", shared, c, c.T) + shared.swapaxes(-1, -2) / (
        2.5 + e("ii->", c) * e("ii->", c)
    )


def repeated(e, cat, a, b, c):
    return e("biij,jk,k->bi", a, b, c) + e("bijk->ib", a).T + e("jj->", b)


def blocks(e, cat, a, b, c):
    shared = (a[1::2, 1:4] * b).T
    z = cat((shared, shared - b.T), 1).reshape(2, 6)
    if isinstance(z, Tensor):
        z = z.add_at((slice(None), slice(1, 4)), c)
        z = z.set_at((0, slice(0, 3)), shared[:, 0])
    else:
        z = z.clone()
        z[:, 1:4] += c
        z[0, :3] = shared[:, 0]
    return z.sum(0) + a[:, :2].sum(1).sum() + (b @ b.T).trace()


def writes(e, cat, a, b):
    buf = Accumulator(a) if isinstance(a, Tensor) else a.clone()
    alias = buf
    buf += b
    old = buf[0] if isinstance(a, Tensor) else buf[0].clone()
    alias[0, 1:] += b[:2]
    buf[:, 0] = old[1]
    alias -= b
    z = buf.value if isinstance(a, Tensor) else buf
    return z * old


def diagonal(e, cat, a, b):
    return e("ijiji,j->ij", a, b) - b + b.sum()


def quotient(e, cat, a, b, c):
    y = a @ b + c @ a.T
    return (y + b) / (1.0 + y * y) - y.sum()


def broadcast(e, cat, a, b, c):
    y = e("...ij,...ij->...i", a, b) + e("kj,kj->", c, c)
    return y[..., 1:] - y[..., :1] + a.sum(-1)


def mixed(e, cat, a, b, c):
    y = e("ia,xvv->xia", a, b)
    y += e("xvi,ia->xia", c, a)
    return y.sum() + (y[..., None] * y[:, :, None, :]).sum()


cases = [
    (products, [(3, 2, 4), (4, 5), (5, 5)]),
    (repeated, [(2, 3, 3, 4), (4, 4), (4,)]),
    (blocks, [(4, 5), (1, 3), (2, 3)]),
    (writes, [(2, 3), (3,)]),
    (diagonal, [(2, 3, 2, 3, 2), (3,)]),
    (quotient, [(3, 3), (3,), (3,)]),
    (broadcast, [(3, 1, 5), (1, 4, 5), (2, 3)]),
    (mixed, [(3, 2), (4, 2, 2), (4, 2, 3)]),
]


def _torch_reference(torch, fn, values, n):
    arrays = [torch.tensor(v, requires_grad=True) for v in values]
    tx, directions, tw, tdw = arrays[:n], arrays[n : 2 * n], arrays[-2], arrays[-1]

    def target(*args):
        return fn(torch.einsum, torch.cat, *args)

    ty = target(*tx)
    _, tdy = torch.autograd.functional.jvp(target, tuple(tx), tuple(directions))
    grads = torch.autograd.grad((ty * tw).sum(), tx, create_graph=True)
    dot = sum((g * d).sum() for g, d in zip(grads, directions))
    dgrads = torch.autograd.grad(dot + (ty * tdw).sum(), tx)
    return [v.detach().numpy() for v in (ty, tdy, *grads, *dgrads)]


def _compare(fn, shapes, torch=None):
    rng = np.random.default_rng(824)
    x = tuple(variable(f"x{i}", shape) for i, shape in enumerate(shapes))
    dx = tuple(variable("d" + v.data, v.shape) for v in x)
    y = fn(einsum, concatenate, *x)
    w, dw = variable("w", y.shape), variable("dw", y.shape)
    bar = vjp(y, x, w)
    dy, *dbar = jvp((y, *bar), dict(zip((*x, w), (*dx, dw))))
    result = dict(
        y=y,
        dy=dy,
        **{f"bar_{i}": v for i, v in enumerate(bar)},
        **{f"dbar_{i}": v for i, v in enumerate(dbar)},
    )
    args = (*x, *dx, w, dw)
    src = HEADER + function("evaluate", args, result)
    namespace = {}
    exec(compile(src, "<static tensor test>", "exec"), namespace)
    maximum = np.zeros(5)
    for _ in range(5):
        values = [rng.standard_normal(v.shape) for v in args]
        n = len(shapes)
        set_backend("cpu")
        cpu = namespace["evaluate"](*values)
        if torch is None:
            set_backend("gpu")
            actual = [asnumpy(v) for v in namespace["evaluate"](*map(xp.asarray, values))]
            expected = cpu
        else:
            actual = cpu
            expected = _torch_reference(torch, fn, values, n)
        assert len(actual) == len(expected)
        assert all(a.shape == b.shape for a, b in zip(actual, expected))
        err = [np.max(abs(a - b)) for a, b in zip(actual, expected)]
        adj = sum(np.vdot(g, d) for g, d in zip(actual[2 : 2 + n], values[n : 2 * n]))
        maximum = np.maximum(
            maximum,
            [
                err[0],
                err[1],
                max(err[2 : 2 + n]),
                max(err[2 + n :]),
                abs(adj - np.vdot(values[-2], actual[1])),
            ],
        )
    print(f" {fn.__name__:<12} max|value,JVP,VJP,dVJP,adjoint| = {maximum}")
    assert maximum.max() < 1e-11


def test_autograd():
    import pytest

    torch = pytest.importorskip("torch")
    for fn, shapes in cases:
        _compare(fn, shapes, torch)


if __name__ == "__main__":
    print(" NumPy / CuPy float64 cross-check on", os.environ["CUDA_VISIBLE_DEVICES"])
    for fn, shapes in cases:
        _compare(fn, shapes)
    print(f" PASS TENSORS  {len(cases) * 5} random cases")
