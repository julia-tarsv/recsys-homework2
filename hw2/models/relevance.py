import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sparse_dot_topn import sp_matmul_topn

from .graph import neighbors, pagerank


def similarity(x, a, b):
    values = np.empty(len(a), dtype='f')
    for start in range(0, len(a), 10000):
        s = slice(start, start + 10000)
        left, right = x[a[s]], x[b[s]]
        if isinstance(x, np.ndarray):
            values[s] = np.einsum('ij,ij->i', left, right)
        else:
            values[s] = left.multiply(right).sum(axis=1).A1
    return values


def build_pairs(meta, history, k, text_k):
    graph = neighbors(history, k)
    rank = pagerank(graph)
    tfidf = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 3), min_df=3,
                             max_df=.1, dtype=np.float32)
    title = tfidf.fit_transform(meta.title)
    text = sp_matmul_topn(title, title.T, top_n=text_k + 1, n_threads=2)
    text.setdiag(0)
    text.eliminate_zeros()
    src, dst = (graph + text).nonzero()
    likes = (history == 2).getnnz(axis=0)
    views = history.getnnz(axis=0)
    rate = (likes + 30 * likes.sum() / views.sum()) / (views + 30)
    audience = normalize((history > 0).T.astype('f'))
    return pd.DataFrame(dict(src=src, dst=dst, graph=graph[src, dst].A1,
                             title=similarity(title, src, dst),
                             audience=similarity(audience, src, dst),
                             src_likes=likes[src], likes=likes[dst], views=views[dst],
                             rate=rate[dst], pagerank=rank[dst])).astype(
                                 {'rate': 'f', 'pagerank': 'f'})


def label_pairs(meta, pairs, seed):
    vectorizer = TfidfVectorizer(token_pattern=r'(?u)\b\w{4,}\b', min_df=4, max_df=.2,
                                 max_features=40000, sublinear_tf=True, dtype=np.float32)
    words = vectorizer.fit_transform(meta.content.str[:2500])
    topics = normalize(TruncatedSVD(64, random_state=seed).fit_transform(words))
    a, b = pairs.src.to_numpy(), pairs.dst.to_numpy()
    lexical = similarity(words, a, b)
    semantic = similarity(topics, a, b)
    return (lexical >= .12) | ((lexical >= .04) & (semantic >= .55))


def relevance(pairs, labels, n, seed):
    rng = np.random.default_rng(seed)
    heldout = rng.random(n) < .2
    check = heldout[pairs.src]
    train = np.flatnonzero(~check & ~heldout[pairs.dst])
    sample = rng.choice(train, min(400000, len(train)), replace=False)
    features = pairs[['graph', 'title', 'audience', 'src_likes', 'likes']]
    model = CatBoostClassifier(iterations=100, depth=6, learning_rate=.1, random_seed=seed,
                               verbose=False, thread_count=2, allow_writing_files=False)
    model.fit(features.iloc[sample], labels[sample])
    return model.predict_proba(features, thread_count=2)[:, 1], check
