"""
clustering.py

Finds historically similar failures for a new incoming failure using
cosine similarity over TF-IDF vectors. This gives an engineer instant
context: "this looks like failure #482 from last week."
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def find_similar_failures(
    query_vector,
    corpus_vectors,
    corpus_records: List[dict],
    top_k: int = 3,
) -> List[Tuple[dict, float]]:
    """
    Parameters
    ----------
    query_vector: TF-IDF vector (1 x n_features) for the new failure
    corpus_vectors: TF-IDF matrix (n_samples x n_features) for historical failures
    corpus_records: list of dicts (e.g. {"test_name":..., "category":..., "message":...})
                     aligned row-for-row with corpus_vectors
    top_k: number of most similar historical failures to return

    Returns
    -------
    List of (record, similarity_score) sorted by descending similarity.
    """
    similarities = cosine_similarity(query_vector, corpus_vectors)[0]
    top_indices = np.argsort(similarities)[::-1][:top_k]
    return [(corpus_records[i], float(similarities[i])) for i in top_indices]
