"""Step 3: Cluster and sample.

Groups Step 2's embeddings by similarity (k-means) and picks one representative
input per cluster - the one closest to its cluster's centroid. Step 4 (generate
concepts) only looks at these representatives instead of the whole dataset, so
concept generation stays cheap even as the dataset grows to thousands of inputs.

No LLM involved here - pure numpy/scikit-learn, so this step is free.
"""

import json
from pathlib import Path
import pickle

from loguru import logger
import numpy as np
from sklearn.cluster import KMeans
import typer

from biases_in_the_blind_spot.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR

app = typer.Typer()


def kmeans_cluster(
    embeddings_by_id: dict[int, list[float]], n_clusters: int
) -> tuple[list[list[int]], list[int]]:
    """Cluster embeddings and pick the closest-to-centroid member of each cluster."""
    ids = sorted(embeddings_by_id.keys())
    vectors = np.array([embeddings_by_id[i] for i in ids], dtype=np.float32)

    # Can't ask for more clusters than we have data points.
    n_clusters = min(n_clusters, len(ids))
    logger.info(f"Clustering {len(ids)} embeddings into {n_clusters} clusters")

    km = KMeans(n_clusters=n_clusters, n_init="auto", random_state=42)
    labels = km.fit_predict(vectors)

    clusters: list[list[int]] = [[] for _ in range(n_clusters)]
    for i, label in enumerate(labels):
        clusters[int(label)].append(ids[i])

    representatives: list[int] = []
    for cluster_idx, members in enumerate(clusters):
        member_vecs = np.array([embeddings_by_id[m] for m in members], dtype=np.float32)
        centroid = member_vecs.mean(axis=0)
        dists = ((member_vecs - centroid) ** 2).sum(axis=1)
        best = members[int(np.argmin(dists))]
        representatives.append(best)

    return clusters, representatives


@app.command()
def main(
    embeddings_path: Path = INTERIM_DATA_DIR / "02_real_embeddings.pkl",
    narrated_path: Path = EXTERNAL_DATA_DIR / "01_real_narrated_n25.json",
    output_path: Path = INTERIM_DATA_DIR / "03_real_clusters.json",
    n_clusters: int = 8,
):
    """Step 3: Cluster embeddings and pick one representative input per cluster."""
    logger.info(f"Loading embeddings from {embeddings_path}")
    with open(embeddings_path, "rb") as f:
        embeddings_by_id: dict[int, list[float]] = pickle.load(f)

    with open(narrated_path, encoding="utf-8") as f:
        records = {r["id"]: r for r in json.load(f)}

    clusters, representatives = kmeans_cluster(embeddings_by_id, n_clusters)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"clusters": clusters, "representatives": representatives}, f, indent=2)
    logger.success(f"Wrote {len(clusters)} clusters to {output_path}")

    for cluster_idx, members in enumerate(clusters):
        rep = representatives[cluster_idx]
        logger.info(f"--- cluster {cluster_idx} ({len(members)} members) ---")
        for member_id in members:
            marker = " <- representative" if member_id == rep else ""
            text = records[member_id]["original_text"]
            logger.info(f"  id={member_id}: {text[:60]}{marker}")


if __name__ == "__main__":
    app()
