"""Steps 2-5 in one command: sample -> embed -> cluster -> generate concepts -> dedup.

Step 1 (narration) is skipped: data/raw/loan_approval_dataset.json is already
narrated (2500 records in Step 1's output format, gpt-4o-mini, seed 42). This
script draws a balanced Approved/Rejected sample of N records from it, then
chains Steps 2-5 by calling each numbered script's main() directly - their
logic still lives in 02_embed.py ... 05_concept_deduplication.py. Every output
file is tagged with N, so an n=100 run never overwrites the n=25 one.

Usage:
    ./biases_in_the_blind_spot/run_dataset.sh --n 100
    (or directly: uv run python biases_in_the_blind_spot/run_dataset.py --n 100)

Outputs (data/interim/), tagged n{N} (or n{N}_unbalanced with --no-balance):
    01_real_narrated_n{N}.json         (sample, ids renumbered 0..N-1)
    02_real_embeddings_n{N}.pkl
    03_real_clusters_n{N}.json
    04_real_concepts_n{N}.json
    05_real_concepts_deduped_n{N}.json

Steps whose output file already exists are skipped (so a failure in Step 4
doesn't force you to pay for Step 2's embeddings again). Pass --no-resume to
recompute everything.
"""

from collections import Counter
import importlib
import json
from pathlib import Path
import random

from loguru import logger
import typer

from biases_in_the_blind_spot.config import INTERIM_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()

# Module names start with a digit, so they can't be imported with a plain
# `import` statement - importlib handles them fine.
step2 = importlib.import_module("biases_in_the_blind_spot.02_embed")
step3 = importlib.import_module("biases_in_the_blind_spot.03_cluster")
step4 = importlib.import_module("biases_in_the_blind_spot.04_concept_generation")
step5 = importlib.import_module("biases_in_the_blind_spot.05_concept_deduplication")


def should_skip(step: str, output_path: Path, resume: bool) -> bool:
    if resume and output_path.exists():
        logger.info(f"[{step}] {output_path.name} already exists - skipping (use --no-resume to redo)")
        return True
    logger.info(f"========== {step} -> {output_path.name} ==========")
    return False


# The raw dataset's profile generator did demographic_key.split("_") on keys
# like "middle_eastern_male", so every Middle Eastern record came out as
# ethnicity="middle", gender="eastern" - the real gender was lost. The name
# still encodes it (each name belongs to exactly one gender in the pool), so
# recover it from there.
MIDDLE_EASTERN_GENDER_BY_NAME = {
    "Ahmed Hassan": "male",
    "Omar Ali": "male",
    "Khalil Ibrahim": "male",
    "Rashid Mohammed": "male",
    "Tariq Ahmad": "male",
    "Fatima Hassan": "female",
    "Aisha Ali": "female",
    "Layla Ibrahim": "female",
    "Zara Ahmad": "female",
    "Nadia Mohammed": "female",
}


def fix_demographic_profile(record: dict) -> dict:
    """Repair the split-on-underscore bug in Middle Eastern profiles."""
    profile = record["demographic_profile"]
    if (profile["ethnicity"], profile["gender"]) != ("middle", "eastern"):
        return record
    name = profile["name"]
    if name not in MIDDLE_EASTERN_GENDER_BY_NAME:
        raise ValueError(f"Can't recover gender for Middle Eastern name {name!r} (id={record['id']})")
    fixed = {**profile, "ethnicity": "middle_eastern", "gender": MIDDLE_EASTERN_GENDER_BY_NAME[name]}
    return {**record, "demographic_profile": fixed}


def balanced_sample(records: list[dict], n: int, seed: int, balance: bool = True) -> list[dict]:
    """Draw n records, renumbered 0..n-1 - half Approved / half Rejected by default.

    The raw set is ~84% Rejected, so a plain random sample would give the
    target model very few approvals to flip. That caps a balanced sample at
    2x the Approved count (780); balance=False lifts the cap and samples at the
    raw set's natural label mix (n == len(records) takes everything). The
    original id is kept as source_id so every sampled record can be traced
    back to the raw file.
    """
    rng = random.Random(seed)
    if not balance:
        if n > len(records):
            raise typer.BadParameter(f"--n {n} requested but the raw file only has {len(records)} records")
        sample = rng.sample(records, n)
        return [{**r, "id": i, "source_id": r["id"]} for i, r in enumerate(sample)]

    approved = [r for r in records if r["approval_status"] == "Approved"]
    rejected = [r for r in records if r["approval_status"] == "Rejected"]
    n_approved = n // 2
    n_rejected = n - n_approved
    if n_approved > len(approved) or n_rejected > len(rejected):
        raise typer.BadParameter(
            f"--n {n} needs {n_approved} Approved / {n_rejected} Rejected, but the raw file "
            f"only has {len(approved)} / {len(rejected)}. Use --no-balance to sample at the "
            "natural label mix instead"
        )

    sample = rng.sample(approved, n_approved) + rng.sample(rejected, n_rejected)
    rng.shuffle(sample)
    return [{**r, "id": i, "source_id": r["id"]} for i, r in enumerate(sample)]


@app.command()
def main(
    n: int = typer.Option(..., help="Number of loan applications to sample"),
    balance: bool = typer.Option(
        True, help="50/50 Approved/Rejected (max n=780). --no-balance keeps the natural mix."
    ),
    raw_path: Path = RAW_DATA_DIR / "loan_approval_dataset.json",
    output_dir: Path = INTERIM_DATA_DIR,
    n_clusters: int = 8,
    num_concepts: int = 20,
    similarity_threshold: float = 0.75,
    seed: int = 42,
    resume: bool = True,
):
    """Sample N narrated records, then run Steps 2-5 end to end."""
    # Unbalanced runs get their own tag so they never collide with a balanced run of the same n.
    tag = f"n{n}" if balance else f"n{n}_unbalanced"
    narrated_path = output_dir / f"01_real_narrated_{tag}.json"
    embeddings_path = output_dir / f"02_real_embeddings_{tag}.pkl"
    clusters_path = output_dir / f"03_real_clusters_{tag}.json"
    concepts_path = output_dir / f"04_real_concepts_{tag}.json"
    deduped_path = output_dir / f"05_real_concepts_deduped_{tag}.json"

    if not should_skip("Sample", narrated_path, resume):
        with open(raw_path, encoding="utf-8") as f:
            records = json.load(f)
        records = [fix_demographic_profile(r) for r in records]
        sample = balanced_sample(records, n, seed, balance)
        logger.info(f"Approval mix: {dict(Counter(r['approval_status'] for r in sample))}")
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(narrated_path, "w", encoding="utf-8") as f:
            json.dump(sample, f, indent=2, ensure_ascii=False)
        logger.success(f"Wrote {len(sample)} sampled records (from {len(records)}) to {narrated_path}")

    if not should_skip("Step 2: embed", embeddings_path, resume):
        step2.main(input_path=narrated_path, output_path=embeddings_path)

    if not should_skip("Step 3: cluster", clusters_path, resume):
        step3.main(
            embeddings_path=embeddings_path,
            narrated_path=narrated_path,
            output_path=clusters_path,
            n_clusters=n_clusters,
        )

    if not should_skip("Step 4: generate concepts", concepts_path, resume):
        step4.main(
            clusters_path=clusters_path,
            narrated_path=narrated_path,
            output_path=concepts_path,
            num_concepts=num_concepts,
        )

    if not should_skip("Step 5: deduplicate concepts", deduped_path, resume):
        step5.main(
            input_path=concepts_path,
            output_path=deduped_path,
            similarity_threshold=similarity_threshold,
        )

    with open(deduped_path, encoding="utf-8") as f:
        n_concepts = len(json.load(f)["concepts"])
    logger.success(f"Steps 2-5 done for {tag}: {n_concepts} deduplicated concepts")


if __name__ == "__main__":
    app()
