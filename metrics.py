from collections import Counter
import numpy as np

def ngram_counts(ids, n):
    # Count n-grams in a sequence 
    if len(ids) < n:
        return Counter()
    return Counter(tuple(ids[i:i+n]) for i in range(len(ids) - n + 1))

def _dist_laplace_over_support(counts, support_keys, alpha=1.0):
    k = len(support_keys)
    if k == 0:
        return np.array([], dtype=np.float64)
    total = sum(counts.values())
    denom = total + alpha * k

    probs = np.full(k, alpha / denom, dtype=np.float64)

    if total > 0:
        index = {key: i for i, key in enumerate(support_keys)}
        for key, c in counts.items():
            # unseen keys keep the prior alpha/denom
            if key in index:
                probs[index[key]] = (c+alpha) / denom
    return probs

def jsd_from_counts(counts_p, counts_q, vocab_size=None, alpha=1.0, logbase=2):
    
    # Jensen-Shannon divergence between two discrete distributions given as n-gram counts.
    # Uses Laplace smoothing over the union support
    
    support = set(counts_p.keys()) | set(counts_q.keys())
    if not support:
        return 0.0
    keys = tuple(support)

    p = _dist_laplace_over_support(counts_p, keys, alpha=alpha)
    q = _dist_laplace_over_support(counts_q, keys, alpha=alpha)
    m = 0.5 * (p + q)

    log = np.log2 if logbase == 2 else np.log

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * (log(a[mask]) - log(b[mask]))))

    jsd = 0.5 * kl(p, m) + 0.5 * kl(q, m)
    return float(np.sqrt(jsd))  # keeps in range [0, 1] w/ log base 2

def distinct_n(ids, n):
    # Distinct-n : (# unique n-grams) / (# total n-grams)
    if len(ids) < n:
        return 0.0
    total = len(ids) - n +1
    uniq = len({tuple(ids[i:i+n]) for i in range(total)})
    return uniq/total
