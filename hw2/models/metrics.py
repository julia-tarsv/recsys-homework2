from itertools import islice

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def votes(pairs, scores, keep, offset=60):
    values = pd.Series(scores).where(keep)
    position = values.groupby(pairs.src).rank(ascending=False, method='first')
    return (1 / (offset + position)).fillna(0).to_numpy()


def recommend(known, pairs, weights, k):
    n, size = known.shape
    lists = csr_matrix((weights, (pairs.src, pairs.dst)), shape=(size, size))
    lists.eliminate_zeros()
    result = np.full((n, k), -1, dtype='i4')
    for start in range(0, n, 256):
        block = known[start:start + 256]
        scores = (block == 2) @ lists
        scores -= scores.multiply(block > 0)
        scores.eliminate_zeros()
        for u, (a, b) in enumerate(zip(scores.indptr, scores.indptr[1:])):
            ids = scores.indices[a:b]
            order = np.lexsort((ids, -scores.data[a:b]))[:k]
            result[start + u, :len(order)] = ids[order]
    return result


def popular(known, likes, k=10):
    order = np.argsort(-likes, kind='stable')
    result = []
    for a, b in zip(known.indptr, known.indptr[1:]):
        seen = set(known.indices[a:b])
        result.append(list(islice((i for i in order if i not in seen), k)))
    return np.array(result)


def targets(heldout, known, total):
    relevant = (heldout == 2).astype('i1')
    missing = total - relevant.nnz
    overlap = relevant.multiply(known > 0)
    relevant -= overlap
    cold = (known == 2).getnnz(axis=1) == 0
    valid = ~cold & (relevant.getnnz(axis=1) > 0)
    report = pd.Series({'Всего пользователей': len(valid), 'Без опор': cold.sum(),
                        'С опорами, без целей': (~cold & ~valid).sum(),
                        'Исключено пользователей': (~valid).sum(),
                        'В оценке': valid.sum(), 'Всего целей': total,
                        'Вне каталога': missing, 'Известны': overlap.nnz,
                        'У пользователей без опор': relevant[cold].nnz,
                        'Исключено целей': total - relevant[valid].nnz,
                        'Целей в оценке': relevant[valid].nnz})
    return relevant[valid], valid, report


def metrics(ranking, target, valid, k=10):
    items = ranking[valid, :k]
    hits = target[np.arange(len(items))[:, None], items.clip(0)].toarray() * (items >= 0)
    counts = target.getnnz(axis=1)
    weights = 1 / np.log2(np.arange(k) + 2)
    ideal = weights.cumsum()[np.minimum(k, counts) - 1]
    return {f'NDCG@{k}': np.mean((hits @ weights) / ideal),
            f'Recall@{k}': np.mean(hits.sum(axis=1) / counts)}
