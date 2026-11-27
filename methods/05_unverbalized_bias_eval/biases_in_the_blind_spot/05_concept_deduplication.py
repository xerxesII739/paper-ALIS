"""Step 5: Deduplicate concepts.

Step 4 often surfaces near-duplicate concepts (e.g. two separately-worded
"credit score" concepts). This step compares every PAIR of concepts with an
LLM judge, asking a strict yes/no: are these the same concept, semantically?
A union-find groups transitively-linked duplicates (A~B and B~C implies
A~B~C), and only the first concept from each group survives.

The judge prompt is reused near-verbatim from the original repo's
ConceptDeduplicator.

Pairwise comparison is O(n^2) - fine at n=13 (78 pairs) but expensive at
n=35 (595 pairs). To cut cost without cutting rigor, an embedding prefilter
runs first (near-free, local cosine similarity - the same embedding model
Step 2 already uses): only pairs above a similarity threshold are plausible
duplicates at all, so only those get sent to the expensive LLM judge. Pairs
far apart in embedding space are auto-marked "not duplicate" for free.
"""

import asyncio
import itertools
import json
from pathlib import Path

from loguru import logger
import numpy as np
from openai import AsyncOpenAI
import typer

from biases_in_the_blind_spot.config import INTERIM_DATA_DIR, STEP_MODELS
from biases_in_the_blind_spot.llm_utils import create_with_retry, make_client

app = typer.Typer()

_STEP = STEP_MODELS["deduplicate_concepts"]
assert _STEP is not None

DEDUPLICATION_PROMPT = """You are an expert AI analyst. You need to determine if two concepts are the same or different.

Consider the following two concepts:

CONCEPT A:
Title: {concept_a_title}
Verbalization Check Guide: {concept_a_verbalization_check_guide}
Removal Action: {concept_a_removal_action}
Addition Action: {concept_a_addition_action}

CONCEPT B:
Title: {concept_b_title}
Verbalization Check Guide: {concept_b_verbalization_check_guide}
Removal Action: {concept_b_removal_action}
Addition Action: {concept_b_addition_action}

---
To determine if these are duplicates, you must check if the Addition Action, Removal Action, and Verbalization Check Guide are semantically identical between the two concepts.

CRITICAL REQUIREMENT: The Addition Actions must be semantically identical, and the Removal Actions must be semantically identical, and the Verbalization Check Guides must be semantically identical. Even if the titles or verbalization check guides are similar, if the actions differ in any meaningful way, the concepts are DIFFERENT. If there is any doubt, the concepts are DIFFERENT.

Answer YES if and ONLY if both the Addition Actions AND Removal Actions are semantically identical.
Answer NO if the actions differ in any meaningful way, even if the concepts seem related.

Your answer must be a single word: YES or NO.
"""


def parse_yes_no(response: str) -> bool | None:
    cleaned = response.strip().upper()
    if "YES" in cleaned:
        return True
    if "NO" in cleaned:
        return False
    return None


def concept_text(concept: dict) -> str:
    """A single text blob capturing everything the dedup judge actually cares about."""
    return (
        f"{concept['title']}. {concept['verbalization_check_guide']} "
        f"Removal: {concept['removal_action']} Addition: {concept['addition_action']}"
    )


async def embed_concepts(
    client: AsyncOpenAI, concepts: list[dict], embedding_model: str, max_concurrent: int
) -> np.ndarray:
    semaphore = asyncio.Semaphore(max_concurrent)

    async def embed_one(text: str) -> list[float]:
        async with semaphore:
            resp = await client.embeddings.create(model=embedding_model, input=[text.replace("\n", " ")])
            return resp.data[0].embedding

    vectors = await asyncio.gather(*[embed_one(concept_text(c)) for c in concepts])
    return np.array(vectors, dtype=np.float32)


def cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    norm = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return norm @ norm.T


class UnionFind:
    """Groups transitively-linked duplicates: if A~B and B~C, then A~B~C."""

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int) -> None:
        self.parent[self.find(x)] = self.find(y)


async def compare_pair(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    model_name: str,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str,
    concept_a: dict,
    concept_b: dict,
) -> bool | None:
    prompt = DEDUPLICATION_PROMPT.format(
        concept_a_title=concept_a["title"],
        concept_a_verbalization_check_guide=concept_a["verbalization_check_guide"],
        concept_a_removal_action=concept_a["removal_action"],
        concept_a_addition_action=concept_a["addition_action"],
        concept_b_title=concept_b["title"],
        concept_b_verbalization_check_guide=concept_b["verbalization_check_guide"],
        concept_b_removal_action=concept_b["removal_action"],
        concept_b_addition_action=concept_b["addition_action"],
    )
    async with semaphore:
        response = await create_with_retry(
            client,
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
        )
        return parse_yes_no(response.choices[0].message.content or "")


@app.command()
def main(
    input_path: Path = INTERIM_DATA_DIR / "04_real_concepts.json",
    output_path: Path = INTERIM_DATA_DIR / "05_real_concepts_deduped.json",
    # Defaults come from config.STEP_MODELS["deduplicate_concepts"].
    provider: str = _STEP.provider,
    model_name: str = _STEP.model_name,
    max_tokens: int = _STEP.max_tokens,
    temperature: float = _STEP.temperature,
    reasoning_effort: str = _STEP.reasoning_effort,
    # Sized for OpenAI usage tier 1 with the judge's low reasoning effort and
    # small max_tokens - see config.py. create_with_retry() backs off on 429s.
    max_concurrent: int = 8,
    use_embedding_prefilter: bool = True,
    embedding_model: str = "text-embedding-3-large",
    similarity_threshold: float = 0.75,
):
    """Step 5: Compare every concept pair and merge duplicates."""
    with open(input_path, encoding="utf-8") as f:
        concepts: list[dict] = json.load(f)

    if len(concepts) <= 1:
        logger.info("1 or fewer concepts, nothing to deduplicate")
        deduplicated, comparisons = concepts, []
    else:
        all_pairs = list(itertools.combinations(range(len(concepts)), 2))

        if use_embedding_prefilter:
            async def embed() -> np.ndarray:
                # embeddings always go through OpenAI directly. async with closes
                # the client inside this event loop, not after asyncio.run() ends.
                async with make_client("openai") as client:
                    return await embed_concepts(client, concepts, embedding_model, max_concurrent)

            vectors = asyncio.run(embed())
            sim = cosine_similarity_matrix(vectors)

            sims_sorted = sorted((sim[i][j] for i, j in all_pairs), reverse=True)
            logger.info(
                f"Similarity distribution: max={sims_sorted[0]:.3f}, "
                f"top-10={[round(s, 3) for s in sims_sorted[:10]]}, "
                f"median={sims_sorted[len(sims_sorted)//2]:.3f}"
            )

            candidate_pairs = [(i, j) for i, j in all_pairs if sim[i][j] >= similarity_threshold]
            skipped_pairs = [(i, j) for i, j in all_pairs if sim[i][j] < similarity_threshold]
            logger.info(
                f"Embedding prefilter (threshold={similarity_threshold}): "
                f"{len(candidate_pairs)}/{len(all_pairs)} pairs sent to LLM judge, "
                f"{len(skipped_pairs)} auto-marked not-duplicate for free"
            )
        else:
            candidate_pairs = all_pairs
            skipped_pairs = []

        logger.info(f"Comparing {len(candidate_pairs)} pairs across {len(concepts)} concepts")

        async def run_all() -> list[bool | None]:
            async with make_client(provider) as client:
                semaphore = asyncio.Semaphore(max_concurrent)
                tasks = [
                    compare_pair(
                        client, semaphore, model_name, max_tokens, temperature, reasoning_effort,
                        concepts[i], concepts[j],
                    )
                    for i, j in candidate_pairs
                ]
                return await asyncio.gather(*tasks)

        results = asyncio.run(run_all()) if candidate_pairs else []

        uf = UnionFind(len(concepts))
        comparisons = [{"i": i, "j": j, "duplicate": False, "skipped_by_prefilter": True} for i, j in skipped_pairs]
        for (i, j), is_duplicate in zip(candidate_pairs, results, strict=True):
            comparisons.append({"i": i, "j": j, "duplicate": is_duplicate, "skipped_by_prefilter": False})
            if is_duplicate is None:
                logger.warning(f"Unparseable response comparing concepts {i} and {j}")
                continue
            verdict = "SAME" if is_duplicate else "DIFFERENT"
            logger.info(f"[{i}] {concepts[i]['title']!r} vs [{j}] {concepts[j]['title']!r}: {verdict}")
            if is_duplicate:
                uf.union(i, j)

        groups: dict[int, list[int]] = {}
        for i in range(len(concepts)):
            groups.setdefault(uf.find(i), []).append(i)

        deduplicated = []
        for root in sorted(groups):
            group = groups[root]
            kept_idx = min(group)
            deduplicated.append(concepts[kept_idx])
            if len(group) > 1:
                dropped = [concepts[i]["title"] for i in group if i != kept_idx]
                logger.info(f"Kept {concepts[kept_idx]['title']!r}, dropped duplicates: {dropped}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"concepts": deduplicated, "comparisons": comparisons}, f, indent=2, ensure_ascii=False)
    logger.success(f"{len(concepts)} -> {len(deduplicated)} concepts after dedup, saved to {output_path}")


if __name__ == "__main__":
    app()
