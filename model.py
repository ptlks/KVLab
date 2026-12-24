import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

KEYS, VALUES, WIDTH = 64, 32, 32


def softmax(logits):
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def train(seed=42, steps=500):
    rng = np.random.default_rng(seed)
    params = [rng.normal(0, 0.18, (count, WIDTH)) for count in (KEYS, KEYS, VALUES, VALUES)]
    first = [np.zeros_like(param) for param in params]
    second = [np.zeros_like(param) for param in params]
    batch, length = 128, 16
    rows = np.arange(batch)
    query, key, value, head = params
    for step in range(1, steps+1):
        ids = rng.random((batch, KEYS)).argsort(axis=1)[:, :length]
        labels = rng.integers(VALUES, size=ids.shape)
        positions = rng.integers(length, size=batch)
        ask = ids[rows, positions]
        truth = labels[rows, positions]
        queries, keys, values = query[ask], key[ids], value[labels]
        attention = softmax(np.einsum("bd,bld->bl", queries, keys)/np.sqrt(WIDTH))
        context = np.einsum("bl,bld->bd", attention, values)
        probs = softmax(context @ head.T)
        if step == 1 or step % 100 == 0:
            print(step, "loss", round(-np.log(probs[rows, truth]).mean(), 4),
                  "accuracy", (probs.argmax(1) == truth).mean())
        probs[rows, truth] -= 1
        probs /= batch
        grad_context = probs @ head
        grad_attention = np.einsum("bd,bld->bl", grad_context, values)
        grad_scores = attention * (grad_attention - (grad_attention*attention).sum(1, keepdims=True))/np.sqrt(WIDTH)
        grads = [np.zeros_like(param) for param in params]
        grads[3] = probs.T @ context
        np.add.at(grads[2], labels, attention[:, :, None]*grad_context[:, None])
        np.add.at(grads[1], ids, grad_scores[:, :, None]*queries[:, None])
        np.add.at(grads[0], ask, np.einsum("bl,bld->bd", grad_scores, keys))
        for param, mean, variance, grad in zip(params, first, second, grads):
            mean[:] = 0.9*mean + 0.1*grad
            variance[:] = 0.999*variance + 0.001*grad**2
            param -= 0.025 * (mean/(1-0.9**step)) / (np.sqrt(variance/(1-0.999**step))+1e-8)
    np.savez("weights.npz", query=query, key=key, value=value, head=head)


if __name__ == "__main__":
    train()
