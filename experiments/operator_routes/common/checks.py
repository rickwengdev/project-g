"""Sanity checks for the re-implemented models. Printed numbers are the evidence."""

import torch
from torch.nn import functional as F

from . import gpt2, images, mobilenet


def main():
    torch.set_num_threads(4)
    for size, expected in (("large", 5483032), ("small", 2542856)):
        net = mobilenet.load(size)
        n = sum(p.numel() for p in net.parameters())
        assert n == expected, (size, n)
        x = images.tensor(images.pixels()[:256])
        with torch.inference_mode():
            p = torch.cat([net(b) for b in x.split(64)]).softmax(1)
        top = p.max(1).values
        print(size, n, "median top-1 probability", round(float(top.median()), 3),
              "distinct classes", len(p.argmax(1).unique()))
    a, b = (mobilenet.load(s) for s in ("large", "small"))
    with torch.inference_mode():
        x = images.tensor(images.pixels()[:512])
        agree = torch.cat([a(t).argmax(1) == b(t).argmax(1) for t in x.split(64)]).float().mean()
    print("large/small top-1 agreement on photos", round(float(agree), 3), "(chance 0.001)")
    net, tok = gpt2.load(), gpt2.Tokenizer()
    s = "The quick brown fox jumps over the lazy dog. Don't panic, it's 42!"
    assert tok.decode(tok.encode(s)) == s
    print("token ids", tok.encode("Hello world"), "(published: 15496 995)")
    for prompt in ("The Eiffel Tower is located in the city of", "The capital of Japan is"):
        with torch.inference_mode():
            print(repr(prompt), "->", repr(tok.decode([net(torch.tensor([tok.encode(prompt)]))[0, -1].argmax()])))
    ids = gpt2.token_blocks("test", 200)
    with torch.inference_mode():
        loss = [F.cross_entropy(net(b)[:, :-1].flatten(0, 1), b[:, 1:].flatten()) for b in ids.split(20)]
    print("text blocks", tuple(ids.shape), "perplexity", round(float(torch.stack(loss).mean().exp()), 2))
    print("train passages", len(gpt2.paragraphs("train")))


if __name__ == "__main__":
    main()
