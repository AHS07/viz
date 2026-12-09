"""Compute the sibling signal for a part using same-type clustering.

Siblings are parts sharing the same part_type_id. The signal uses agglomerative
clustering of ROI embeddings to separate present and absent parts. No part names
are used.
"""

from __future__ import annotations

import numpy as np

from cadsight.config import Config
from cadsight.schemas import CadPart


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D float32 vectors.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Cosine similarity in [-1, 1].
    """
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _mean_cosine_sim(embs: np.ndarray, refs: np.ndarray) -> float:
    """Mean pairwise cosine similarity between two sets of embeddings.

    Args:
        embs: (N, D) float32 array of ROI embeddings.
        refs: (N, D) float32 array of reference (CAD) embeddings.

    Returns:
        Mean cosine similarity.
    """
    sims = [_cosine_sim(embs[i], refs[i]) for i in range(len(embs))]
    return float(np.mean(sims)) if sims else 0.0


def _sigmoid(x: float) -> float:
    """Sigmoid in (0, 1).

    Args:
        x: Input value.

    Returns:
        Sigmoid output in (0, 1).
    """
    import math

    return 1.0 / (1.0 + math.exp(-x))


def compute_sibling_signal(
    part: CadPart,
    all_parts: list[CadPart],
    real_roi_embeddings: dict[int, np.ndarray],
    cad_embeddings: dict[int, np.ndarray],
    detect_scores: dict[int, float],
    background_embeddings: dict[int, np.ndarray],
    config: Config,
) -> float | None:
    """Compute a sibling-based presence score for a single part.

    Finds all visible parts with the same part_type_id, clusters them into
    present/absent groups using agglomerative clustering on ROI embeddings,
    and returns a score indicating which cluster the target part belongs to.

    Args:
        part: The target CadPart to score.
        all_parts: All CadPart objects in the inventory.
        real_roi_embeddings: Dict mapping stencil_value -> (1536,) float32 ROI embedding.
        cad_embeddings: Dict mapping stencil_value -> (1536,) float32 CAD reference embedding.
        detect_scores: Dict mapping stencil_value -> OWLv2 detection score in [0, 1].
        background_embeddings: Dict mapping stencil_value -> (1536,) float32 bg embedding.
        config: Loaded Config (currently unused; kept for interface consistency).

    Returns:
        0.85 if the part appears in the present cluster, 0.15 if in the absent
        cluster, or None if there are fewer than 2 other siblings.
    """
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    # Find siblings: same type_id, visible, excluding the target part itself
    target_type_id = part.part_type_id
    siblings = [
        p
        for p in all_parts
        if p.visibility == "visible"
        and p.part_type_id == target_type_id
        and p.stencil_value != part.stencil_value
    ]

    if len(siblings) < 2:
        return None

    # Collect all parts including the target for clustering
    cluster_parts = [part] + siblings

    # Build embedding matrix; fall back to zero vector for missing embeddings
    dim = 1536
    roi_matrix = np.array(
        [
            real_roi_embeddings.get(p.stencil_value, np.zeros(dim, dtype=np.float32))
            for p in cluster_parts
        ],
        dtype=np.float32,
    )  # (N, dim)

    n = len(cluster_parts)
    if n < 3:
        # Cannot cluster into 2 groups meaningfully with fewer than 3 samples
        return _single_group_fallback(
            cluster_parts, roi_matrix, cad_embeddings, background_embeddings
        )

    try:
        clustering = AgglomerativeClustering(
            n_clusters=2,
            metric="cosine",
            linkage="average",
        ).fit(roi_matrix)
        labels = clustering.labels_

        # Check silhouette score and centroid separation with cosine metric
        sil = float(silhouette_score(roi_matrix, labels, metric="cosine"))
        c0 = roi_matrix[labels == 0].mean(axis=0)
        c1 = roi_matrix[labels == 1].mean(axis=0)
        cdist = 1.0 - _cosine_sim(c0, c1)
        if sil < 0.1 or cdist < 0.45:
            return _single_group_fallback(
                cluster_parts, roi_matrix, cad_embeddings, background_embeddings
            )

    except Exception:
        return _single_group_fallback(
            cluster_parts, roi_matrix, cad_embeddings, background_embeddings
        )

    # Compute part-likeness per cluster
    # part-likeness = mean_sim(roi, cad_ref) - mean_sim(roi, bg) + 0.3 * mean_detect
    target_label = int(labels[0])  # labels[0] corresponds to `part`

    cluster_scores: dict[int, float] = {}
    for lbl in [0, 1]:
        indices = [i for i, lval in enumerate(labels) if lval == lbl]
        if not indices:
            cluster_scores[lbl] = -1.0
            continue

        embs = roi_matrix[indices]  # (k, dim)
        centroid = embs.mean(axis=0)  # (dim,)

        cad_ref_embs = np.array(
            [
                cad_embeddings.get(cluster_parts[i].stencil_value, np.zeros(dim, dtype=np.float32))
                for i in indices
            ],
            dtype=np.float32,
        )
        bg_embs = np.array(
            [
                background_embeddings.get(
                    cluster_parts[i].stencil_value, np.zeros(dim, dtype=np.float32)
                )
                for i in indices
            ],
            dtype=np.float32,
        )
        det_scores = [detect_scores.get(cluster_parts[i].stencil_value, 0.0) for i in indices]

        sim_cad = float(
            np.mean([_cosine_sim(centroid, cad_ref_embs[j]) for j in range(len(indices))])
        )
        sim_bg = float(np.mean([_cosine_sim(centroid, bg_embs[j]) for j in range(len(indices))]))
        mean_det = float(np.mean(det_scores))

        cluster_scores[lbl] = sim_cad - sim_bg + 0.3 * mean_det

    sorted_scores = sorted(cluster_scores.values(), reverse=True)
    if len(sorted_scores) >= 2 and (sorted_scores[0] - sorted_scores[1]) < 0.05:
        return _single_group_fallback(
            cluster_parts, roi_matrix, cad_embeddings, background_embeddings
        )

    present_label = max(cluster_scores, key=lambda k: cluster_scores[k])

    return 0.85 if target_label == present_label else 0.15


def _single_group_fallback(
    cluster_parts: list[CadPart],
    roi_matrix: np.ndarray,
    cad_embeddings: dict[int, np.ndarray],
    background_embeddings: dict[int, np.ndarray],
) -> float:
    """Fallback when clustering is not meaningful: use CAD-vs-background margin.

    Args:
        cluster_parts: All parts including the target.
        roi_matrix: (N, dim) float32 ROI embedding matrix.
        cad_embeddings: Dict of CAD reference embeddings.
        background_embeddings: Dict of background embeddings.

    Returns:
        A float in [0, 1] reflecting whether the unified group matches CAD more
        than background.
    """
    dim = roi_matrix.shape[1] if roi_matrix.ndim == 2 else 1536
    margins: list[float] = []
    for i, p in enumerate(cluster_parts):
        cad_ref = cad_embeddings.get(p.stencil_value, np.zeros(dim, dtype=np.float32))
        bg_ref = background_embeddings.get(p.stencil_value, np.zeros(dim, dtype=np.float32))
        margins.append(_cosine_sim(roi_matrix[i], cad_ref) - _cosine_sim(roi_matrix[i], bg_ref))
    mean_margin = float(np.mean(margins)) if margins else 0.0
    return _sigmoid(mean_margin * 5.0 + 1.5)
