"""在静态张量图上构造 JVP、VJP 和它们的复合，不保存数值轨迹。"""

from .tensor import Tensor, _tensor, _zero, concatenate, einsum, zeros


def order(outputs):
    seen, nodes = set(), []

    def visit(t):
        if t not in seen:
            seen.add(t)
            for x in t.args:
                visit(x)
            nodes.append(t)

    for t in outputs:
        visit(t)
    return nodes


def _unbroadcast(t, shape):
    # einsum 的余项也可能只有长度 1 的轴，先恢复收缩前的公共维度。
    leading = t.ndim - len(shape)
    axes = list(range(leading))
    axes.extend(leading + i for i, n in enumerate(shape) if n == 1 and t.shape[leading + i] != 1)
    if axes:
        t = t.sum(tuple(axes), keepdims=True)
    if leading:
        t = t.reshape(t.shape[leading:])
    return t.broadcast_to(shape)


def _einsum_bar(t, i, bar):
    terms, out = t.data
    term = terms[i]
    labels = "".join(dict.fromkeys(term))
    shape = t.args[i].shape
    unique = tuple(shape[term.index(c)] for c in labels)
    sources = [out, *terms[:i], *terms[i + 1 :]]
    arrays = [bar, *t.args[:i], *t.args[i + 1 :]]
    # 只在被微分的操作数出现的指标（如 ij->i 中的 j）需显式广播。
    missing = "".join(c for c in labels if not any(c in src for src in sources))
    if missing:
        sources.append(missing)
        arrays.append(Tensor("ones", tuple(shape[term.index(c)] for c in missing)))
    result = einsum(",".join(sources) + "->" + labels, *arrays)
    result = _unbroadcast(result, unique)
    if term != labels:
        axes = tuple(labels.index(c) for c in term)
        result = Tensor("diagonal", shape, (result,), axes)
    return result


def _pullback(t, bar):
    op, args, data = t.op, t.args, t.data
    x = args[0]
    if op == "+":
        return bar, bar
    if op == "neg":
        return (-bar,)
    if op == "*":
        return bar * args[1], bar * x
    if op == "/":
        return bar / args[1], -bar * t / args[1]
    if op == "@":
        return bar @ args[1].swapaxes(-1, -2), x.swapaxes(-1, -2) @ bar
    if op == "einsum":
        return (_einsum_bar(t, i, bar) for i in range(len(args)))
    if op == "transpose":
        return (bar.transpose(*(data.index(i) for i in range(x.ndim))),)
    if op == "reshape":
        return (bar.reshape(x.shape),)
    if op == "broadcast":
        return (_unbroadcast(bar, x.shape),)
    if op == "sum":
        axes, keep = data
        if not keep:
            bar = bar.reshape(tuple(1 if i in axes else n for i, n in enumerate(x.shape)))
        return (bar.broadcast_to(x.shape),)
    if op == "slice":
        return (Tensor("scatter", x.shape, (bar,), data),)
    if op == "scatter":
        return (bar[data],)
    if op == "set":
        return bar.set_at(data, 0.0), bar[data]
    if op == "diagonal":
        labels = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        return (einsum("".join(labels[i] for i in data) + "->" + labels[: x.ndim], bar),)
    if op == "concat":
        parts, start = [], 0
        for arg in args:
            end = start + arg.shape[data]
            parts.append(bar[(slice(None),) * data + (slice(start, end),)])
            start = end
        return parts
    raise NotImplementedError(f"No reverse rule for {op}")


def vjp(output, inputs, seed=1.0):
    """返回一个输出对多个输入的伴随积。每个使用位置都累加一次。"""
    seed = _tensor(seed)
    if seed.shape != output.shape:
        raise ValueError("VJP seed shape must equal output shape")
    inputs = tuple(inputs)
    bars = {output: seed}
    for t in reversed(order((output,))):
        if not t.args or t not in bars:
            continue
        for x, grad in zip(t.args, _pullback(t, bars[t])):
            if t.op in ("+", "*", "/", "@"):
                grad = _unbroadcast(grad, x.shape)
            if grad.shape != x.shape:
                raise ValueError(f"Wrong {t.op} VJP shape {grad.shape}, expected {x.shape}")
            bars[x] = bars[x] + grad if x in bars else grad
    return tuple(bars.get(x, zeros(x.shape)) for x in inputs)


def _pushforward(t, dots):
    op, args, data = t.op, t.args, t.data
    if op == "+":
        return dots[0] + dots[1]
    if op == "/":
        return (dots[0] - t * dots[1]) / args[1]
    if op in ("*", "@", "einsum"):
        total = zeros(t.shape)
        for i, dot in enumerate(dots):
            if _zero(dot):
                continue
            slots = (*args[:i], dot, *args[i + 1 :])
            if op == "einsum":
                term = einsum(",".join(data[0]) + "->" + data[1], *slots)
            else:
                term = slots[0] * slots[1] if op == "*" else slots[0] @ slots[1]
            total = total + term
        return total
    if op == "concat":
        return concatenate(dots, data)
    if op in ("neg", "transpose", "reshape", "slice", "scatter", "diagonal", "broadcast", "sum", "set"):
        return Tensor(op, t.shape, dots, data)
    raise NotImplementedError(f"No forward rule for {op}")


def jvp(outputs, seeds):
    """对给定图作一次方向导数。对 vjp 的输出调用即为 forward-over-reverse。"""
    outputs = tuple(outputs)
    dots = {x: _tensor(dx) for x, dx in seeds.items()}
    if any(x.shape != dx.shape for x, dx in dots.items()):
        raise ValueError("JVP seed shape mismatch")
    for t in order(outputs):
        if t in dots or not any(x in dots for x in t.args):
            continue
        dot = _pushforward(t, tuple(dots.get(x, zeros(x.shape)) for x in t.args))
        if dot.shape != t.shape:
            raise ValueError(f"Wrong {t.op} JVP shape {dot.shape}, expected {t.shape}")
        if not _zero(dot):
            dots[t] = dot
    return tuple(dots.get(t, zeros(t.shape)) for t in outputs)
