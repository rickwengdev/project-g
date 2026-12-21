"""Layout-specific spatial output taps and physical decoder coordinates."""

import numpy as np

STRIDES = (8, 16, 32)
SIDE = 640


def kind(k):
    if k.startswith(("scrfd", "ys", "m6")):
        return "distance"
    if k.startswith(("y5", "y7", "yolo5")):
        return "anchor"
    if k.startswith(("yolo8", "yolo11", "yolo12")):
        return "dfl"
    if k == "yunet":
        return "cell"
    if k == "retina50":
        return "ssd"
    raise KeyError(k)


def anchors(k):
    if kind(k) == "anchor":
        return 3
    if k.startswith(("scrfd", "ys")) or k == "retina50":
        return 2
    return 1


def outputs(k, m):
    g = m.graph
    prod = {name: n for n in g.node for name in n.output}
    conv = {n.input[1]: n for n in g.node if n.op_type == "Conv"}

    def terminal(name, score=False):
        node = prod[name]
        while node.op_type in ("Transpose", "Reshape", "Sigmoid"):
            node = prod[node.input[0]]
        if node.op_type not in (("Conv",) if score else ("Conv", "Mul")):
            raise ValueError(node.op_type)
        return node.output[0]

    out = []
    for i in range(3):
        if kind(k) == "anchor":
            names = (g.output[i].name,)
        elif k.startswith("scrfd"):
            names = (terminal(g.output[i + 3].name), terminal(g.output[i].name, True))
        elif k.startswith("ys"):
            box = conv[f"bbox_head.bbox_head.{i}.weight"].output[0]
            next_nodes = [n for n in g.node if box in n.input]
            if len(next_nodes) != 1:
                raise ValueError(box)
            if next_nodes[0].op_type == "Mul":
                box = next_nodes[0].output[0]
            names = (box, conv[f"class_head.class_head.{i}.weight"].output[0])
        elif k.startswith("m6"):
            names = tuple(
                conv[f"detect.{tag}_preds.{i}.weight"].output[0]
                for tag in ("reg", "cls")
            )
        elif k == "yunet":
            names = tuple(g.node[j + 2 * i].output[0] for j in (59, 53, 65))
        elif k == "retina50":
            names = tuple(g.node[j + 10 * i].output[0] for j in (196, 227))
        elif kind(k) == "dfl":
            (prefix,) = [
                name.removesuffix(".dfl.conv.weight")
                for name in conv
                if name.endswith(".dfl.conv.weight")
            ]
            names = tuple(
                conv[f"{prefix}.cv{j}.{i}.2.weight"].output[0] for j in (2, 3)
            )
        out.append(names)
    return out


def needed(m, names):
    required = {x for group in names for x in group}
    prefix = []
    for n in reversed(m.graph.node):
        if required.intersection(n.output):
            required.update(n.input)
            prefix.append(n)
    return prefix[::-1]


def offsets(k, level, anchor):
    # One cell's decoder reference, and unit for the two output sizes in pixels.
    stride = STRIDES[level]
    center = 0 if k.startswith(("scrfd", "ys")) or k == "yunet" else 0.5
    if kind(k) == "ssd":
        size = (16, 64, 256)[level] * (1 + anchor)
        return center, np.array([size, size], dtype="d")
    if kind(k) == "anchor":
        # Same geometry tables as the frozen prior and the execution adapter.
        from experiments.adapt.prior import _Y5, _Y7

        return center, (_Y7 if k.startswith("y7") else _Y5)[level, anchor].copy()
    return center, np.array([stride, stride], dtype="d")


def center_extent(k, i, anchor, cell, b):
    """Return torch center and extent. Cell coordinates are x, y."""
    import torch

    style = kind(k)
    origin, unit = offsets(k, i, anchor)
    x = b.new_tensor(unit)
    grid = (b.new_tensor(cell) + origin) * STRIDES[i]
    if style in ("distance", "dfl"):
        if style == "dfl":
            b = torch.softmax(b.reshape(4, 16), dim=1) @ torch.arange(
                16, dtype=b.dtype, device=b.device
            )
        wh = (b[2:] + b[:2]) * x
        center = grid + (b[2:] - b[:2]) * x * 0.5
    elif style == "anchor":
        v = b.sigmoid()
        center = grid + STRIDES[i] * (2 * v[:2] - 1)
        wh = x * (2 * v[2:]) ** 2
    else:
        shift, scale = (0.1, 0.2) if style == "ssd" else (1.0, 1.0)
        center = grid + shift * x * b[:2]
        wh = x * torch.exp(scale * b[2:])
    return center, wh


def tap(k, i, a, cell, arr):
    """Extract differentiable raw regression and foreground score evidence."""
    import torch

    x, y = cell
    if kind(k) == "anchor":
        (head,) = arr
        v = head[0, a, y, x]
        b, s = v[:4], v[4:]
    else:
        location, *scores = [v[0, :, y, x] for v in arr]
        if k == "yunet":
            b = location
            s = torch.cat(scores)
        elif k == "retina50":
            b = location[4 * a : 4 * a + 4]
            s = (scores[0][2 * a + 1] - scores[0][2 * a]).reshape(1)
        elif kind(k) == "dfl":
            b = location
            s = scores[0]
        else:
            b = location[4 * a : 4 * a + 4]
            s = scores[0][a : a + 1]
    if s.numel() not in (1, 2) or b.numel() != (64 if kind(k) == "dfl" else 4):
        raise ValueError("Unexpected detector output")
    score = torch.nn.functional.logsigmoid(s).sum()
    if k == "yunet":
        score = 0.5 * score
    center, size = center_extent(k, i, a, cell, b)
    return b, score, center, size


def field(k, gray, noise=0, seed=0):
    """A constant or a bounded synthetic Rademacher signal. No image input."""
    base = np.full((1, 3, SIDE, SIDE), gray, dtype="f")
    if noise:
        rng = np.random.default_rng(seed)
        base += noise * (2 * rng.integers(2, size=base.shape) - 1)
    if k.startswith(("scrfd", "ys")):
        return (base - 127.5) / 128.0
    if k == "retina50":
        return base - np.array([104, 117, 123], dtype="f")[None, :, None, None]
    if k == "yunet":
        return base
    return base / 255.0
