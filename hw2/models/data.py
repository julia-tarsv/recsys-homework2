import csv
import gzip
import json
from zlib import crc32

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

def parse(raw):
    return json.loads(raw.replace("'", '"'))

def load_ratings(path, seed, step):
    rng = np.random.default_rng(seed)
    all_items, selected = set(), set()
    rows, test = [], []
    total = kept = 0
    with gzip.open(path, 'rt', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for n, row in enumerate(reader, 1):
            ratings = parse(row['trainRatings'])
            holdout = row['testRatings']
            keys = [*ratings, *parse(holdout)]
            all_items.update(keys)
            total += len(keys)
            if crc32(row['userId'].encode(), seed) % step:
                continue
            selected.update(keys)
            kept += len(keys)
            size = len(ratings)
            order = rng.permutation(size)
            split = (order >= int(.6 * size)).astype('i1')
            split += order >= int(.8 * size)
            rows.append((np.full(size, len(test), 'i4'), np.fromiter(ratings, 'i8'), np.fromiter(ratings.values(), 'i1'), split))
            test.append(holdout)

    columns = ['user', 'item', 'rating', 'split']
    events = pd.DataFrame({k: np.concatenate(v) for k, v in zip(columns, zip(*rows))})
    stats = pd.DataFrame([[n, len(all_items), total], [len(test), len(selected), kept]],
                         columns=['Пользователи', 'Объекты', 'Оценки'],
                         index=['Архив', 'Выборка'])
    return events, test, stats

def matrix(events, catalog, n_users):
    columns = catalog.get_indexer(events.item)
    valid = columns >= 0
    values = events.rating.to_numpy()[valid] + 1
    return csr_matrix((values, (events.user.to_numpy()[valid], columns[valid])), shape=(n_users, len(catalog)))

def test_likes(test):
    pairs = [(u, int(i)) for u, row in enumerate(test) for i, y in parse(row).items() if y == 1]
    result = pd.DataFrame(pairs, columns=['user', 'item'])
    result['rating'] = np.int8(1)
    return result

def load_meta(path, events, min_likes):
    counts = events.loc[(events.split == 0) & (events.rating == 1), 'item'].value_counts()
    items = counts[counts >= min_likes].index
    chunks = pd.read_csv(path, index_col='itemId', usecols=['itemId', 'title', 'content'], chunksize=5000)
    meta = pd.concat(chunk[chunk.index.isin(items)] for chunk in chunks)
    return meta.dropna().sort_index()
