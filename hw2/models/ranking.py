import numpy as np
from catboost import CatBoostRanker, Pool
from scipy.sparse import csr_matrix


def row(matrix, user):
    start, stop = matrix.indptr[user:user + 2]
    return matrix.indices[start:stop], matrix.data[start:stop]


def groups(history, heldout, pairs, keep):
    edges = np.flatnonzero(keep)
    index = csr_matrix((edges, (pairs.src[keep], pairs.dst[keep])),
                       shape=(history.shape[1],) * 2)
    lookup = np.zeros(history.shape[1], dtype='i1')
    examples = []
    src = pairs.src.to_numpy()
    for user in range(history.shape[0]):
        seen, score = row(history, user)
        items, labels = row(heldout, user)
        lookup[items] = labels
        block = index[seen[score == 2]]
        target = lookup[block.indices]
        matched = target > 0
        if matched.any():
            edge = block.data[matched]
            group = user * len(lookup) + src[edge].astype('i8')
            examples.append(np.column_stack((edge, target[matched] - 1, group)))
        lookup[items] = 0

    edge, y, keys = np.vstack(examples).T
    group = np.unique(keys, return_inverse=True)[1]
    wins = np.bincount(group, weights=y)
    mixed = (wins > 0) & (wins < np.bincount(group))
    return edge[mixed[group]], y[mixed[group]], group[mixed[group]]


def fit_ranker(features, train, seed):
    edge, y, group = train
    data = Pool(features.iloc[edge], label=y, group_id=group)
    model = CatBoostRanker(loss_function='YetiRank', iterations=100, depth=6,
                           learning_rate=.08, random_seed=seed, thread_count=2,
                           verbose=False, allow_writing_files=False)
    model.fit(data)
    return model.predict(features, thread_count=2)


def group_ndcg(sample, scores):
    edge, y, group = sample
    starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    position = np.arange(len(y)) - np.repeat(starts, np.diff(np.r_[starts, len(y)]))
    weight = (position < 10) / np.log2(position + 2)

    def dcg(values):
        order = np.lexsort((edge, -values, group))
        return np.add.reduceat(y[order] * weight, starts)

    return (dcg(scores[edge]) / dcg(y)).mean()
