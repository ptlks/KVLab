from model import KEYS, VALUES, WIDTH, softmax, np
import csv

BATCH = 256
ROWS = np.arange(BATCH)
POLICIES = ("fifo", "mass", "decay", "hybrid")


def workload(kind, seed):
    rng = np.random.default_rng(seed)
    ids = rng.random((BATCH, KEYS)).argsort(axis=1)
    labels = rng.integers(VALUES, size=ids.shape)
    asks = []
    for now in range(KEYS):
        random_pos = rng.integers(now+1, size=BATCH)
        start = now//16*16 if kind == "shift" else 0
        hot = rng.integers(start, min(start+4, now+1), size=BATCH)
        probability = {"uniform": 0, "stable": 0.8, "shift": 0.8}[kind]
        asks.append(np.where(rng.random(BATCH) < probability, hot, random_pos))
    return ids, labels, asks


def replay(model, trace, budget, policy):
    ids, labels, asks = trace
    slots = np.zeros((BATCH, budget), dtype=int)
    mass = np.zeros_like(slots, dtype=float)
    key_cache = np.empty((BATCH, budget, WIDTH), dtype=model["key"].dtype)
    value_cache = np.empty_like(key_cache)
    hits, correct = [], []
    for now, ask in enumerate(asks):
        if now < budget:
            victim = np.full(BATCH, now)
        elif policy == "fifo":
            victim = slots.argmin(1)
        else:
            scores = mass
            if policy == "hybrid":
                scores = np.where(slots >= now-budget//4, np.inf, mass)
            victim = scores.argmin(1)
        slots[ROWS, victim] = now
        key_cache[ROWS, victim] = model["key"][ids[:, now]]
        value_cache[ROWS, victim] = model["value"][labels[:, now]]
        mass[ROWS, victim] = 0
        live = slots[:, :now+1]
        query = model["query"][ids[ROWS, ask]]
        keys = key_cache[:, :now+1]
        values = value_cache[:, :now+1]
        attention = softmax(np.einsum("bd,bld->bl", query, keys)/np.sqrt(WIDTH))
        logits = np.einsum("bl,bld->bd", attention, values) @ model["head"].T
        if policy in ("decay", "hybrid"):
            mass *= 0.8
        mass[:, :now+1] += attention
        if now >= 32:
            hits.append((live == ask[:, None]).any(1))
            correct.append(logits.argmax(1) == labels[ROWS, ask])
    return np.mean(hits), np.mean(correct)


def main():
    model = dict(np.load("weights.npz"))
    with open("results.csv", "w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["workload", "slots", "policy", "hit_rate", "accuracy", "kv_bytes_per_stream"])
        for kind in ("uniform", "stable", "shift"):
            trace = workload(kind, 2026)
            for budget in (64, 8, 16, 32):
                for policy in (("full",) if budget == 64 else POLICIES):
                    hit, accuracy = replay(model, trace, budget, policy)
                    size = budget*2*WIDTH*model["key"].itemsize
                    writer.writerow([kind, budget, policy, round(hit, 6), round(accuracy, 6), size])
                    print(kind, budget, policy, f"{hit:.2%}", f"{accuracy:.2%}")


if __name__ == "__main__":
    main()
