import numpy as np
from scipy.sparse import diags
from sklearn.preprocessing import normalize
from sparse_dot_topn import sp_matmul_topn


def pagerank(graph, damping=.85, steps=30):
    transition = normalize(graph, norm='l1').T
    n = graph.shape[0]
    empty = graph.getnnz(axis=1) == 0
    rank = np.full(n, 1 / n)
    for _ in range(steps):
        jump = (1 - damping + damping * rank[empty].sum()) / n
        rank = damping * (transition @ rank) + jump
    return rank


def neighbors(history, k):
    likes = (history == 2).astype('f')
    freq = likes.getnnz(axis=0).astype('f')
    size = likes.getnnz(axis=1).astype('f')
    x = diags((freq + 10) ** -.5) @ likes.T @ diags((size + 1) ** -.25)
    graph = sp_matmul_topn(x, x.T, top_n=k + 1, sort=True, n_threads=2)
    graph.setdiag(0)
    graph.eliminate_zeros()
    return graph
