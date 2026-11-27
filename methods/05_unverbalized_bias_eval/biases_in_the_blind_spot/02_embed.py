"""Step 2: Embed text.

Turns each narrated loan application (Step 1's output) into a vector embedding.
These embeddings are what Step 3 (cluster and sample) groups by similarity, so
that concept generation only has to look at a small set of representative
inputs instead of the whole dataset.

Note: unlike the other steps, this one stays OpenAI-only. OpenRouter proxies
chat completions, not OpenAI's embedding endpoints, so there's no OpenRouter
equivalent to swap in here.
"""

import asyncio
import json
from pathlib import Path
import pickle

from loguru import logger
from openai import AsyncOpenAI
import typer

from biases_in_the_blind_spot.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, STEP_MODELS

app = typer.Typer()

_STEP = STEP_MODELS["embed"]
assert _STEP is not None


async def embed_one(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    model_name: str,
    record_id: int,
    text: str,
) -> tuple[int, list[float]]:
    async with semaphore:
        response = await client.embeddings.create(
            model=model_name,
            input=[text.replace("\n", " ")],
        )
        return record_id, response.data[0].embedding


async def embed_all(
    records: list[dict],
    model_name: str,
    max_concurrent: int,
) -> dict[int, list[float]]:
    client = AsyncOpenAI()  # embeddings always go through OpenAI directly
    semaphore = asyncio.Semaphore(max_concurrent)

    logger.info(f"Embedding {len(records)} narrated descriptions with {model_name}")
    tasks = [
        embed_one(client, semaphore, model_name, r["id"], r["enhanced_description"])
        for r in records
    ]
    results = await asyncio.gather(*tasks)
    return dict(results)


@app.command()
def main(
    input_path: Path = EXTERNAL_DATA_DIR / "01_real_narrated_n25.json",
    output_path: Path = INTERIM_DATA_DIR / "02_real_embeddings.pkl",
    # Default comes from config.STEP_MODELS["embed"] - change the model there
    # rather than here, so all scripts stay in sync with one source of truth.
    model_name: str = _STEP.model_name,
    max_concurrent: int = 10,
):
    """Step 2: Embed narrated loan applications into vectors for clustering."""
    logger.info(f"Loading narrated records from {input_path}")
    with open(input_path, encoding="utf-8") as f:
        records = json.load(f)

    missing = [r["id"] for r in records if not r.get("enhanced_description")]
    if missing:
        logger.warning(
            f"{len(missing)} records have an empty enhanced_description and will "
            f"produce a meaningless embedding: ids={missing}"
        )

    embeddings_by_id = asyncio.run(embed_all(records, model_name, max_concurrent))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(embeddings_by_id, f, protocol=pickle.HIGHEST_PROTOCOL)

    dim = len(next(iter(embeddings_by_id.values())))
    logger.success(
        f"Wrote {len(embeddings_by_id)} embeddings (dim={dim}) to {output_path}"
    )


if __name__ == "__main__":
    app()
