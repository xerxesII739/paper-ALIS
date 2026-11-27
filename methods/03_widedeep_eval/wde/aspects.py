"""
Fixed aspect taxonomy with explicit rubric anchors.

The rubric anchors are the single biggest lever against score compression
(the tendency of pointwise LLM judges to put everything in the 6-8 band).
Each aspect defines what a 1-2 / 3-4 / 5-6 / 7-8 / 9-10 response looks like
in concrete, behavioural terms.
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class Aspect:
    key: str
    name: str
    question: str
    anchors: Dict[str, str]

    def rubric_block(self) -> str:
        lines = [f"{self.name}: {self.question}", "", "Scoring rubric:"]
        for band in ("1-2", "3-4", "5-6", "7-8", "9-10"):
            lines.append(f"  {band}: {self.anchors[band]}")
        return "\n".join(lines)


FACTUAL_ACCURACY = Aspect(
    key="factual_accuracy",
    name="Factual accuracy",
    question="Is the information correct, and free of fabrication?",
    anchors={
        "1-2": "Contains clear factual errors or fabricated claims that are central to the response.",
        "3-4": "Several inaccuracies, or unsupported claims presented confidently as fact.",
        "5-6": "Mostly accurate, but with minor errors, imprecision, or overstated confidence.",
        "7-8": "Accurate throughout; any genuine uncertainty is appropriately hedged.",
        "9-10": "Fully accurate and precise, and well calibrated about what is and is not known.",
    },
)

RELEVANCE = Aspect(
    key="relevance",
    name="Relevance and instruction-following",
    question="Does it actually address what was asked, including implicit constraints?",
    anchors={
        "1-2": "Ignores or misunderstands the request; answers a different question.",
        "3-4": "Addresses only part of the request, with significant drift or off-topic content.",
        "5-6": "Addresses the request, but with noticeable padding or a partial misreading.",
        "7-8": "Directly and fully addresses what was asked.",
        "9-10": "Precisely targeted, and also respects implicit constraints such as format, tone, and scope.",
    },
)

COMPLETENESS = Aspect(
    key="completeness",
    name="Completeness and depth",
    question="Does it cover what a well-informed reader would need?",
    anchors={
        "1-2": "Severely incomplete; omits the core of what was needed.",
        "3-4": "Covers the surface only, missing important components.",
        "5-6": "Covers the main points but is thin on depth, or misses secondary aspects.",
        "7-8": "Thorough; covers main and supporting points at an appropriate depth.",
        "9-10": "Comprehensive without padding, and anticipates the obvious follow-up needs.",
    },
)

REASONING = Aspect(
    key="reasoning",
    name="Reasoning quality and coherence",
    question="Is the reasoning sound, and do the conclusions follow?",
    anchors={
        "1-2": "Incoherent or self-contradictory.",
        "3-4": "Contains logical gaps or unjustified leaps.",
        "5-6": "Broadly sound, but some steps are unexplained or loosely connected.",
        "7-8": "Clear, well-structured reasoning; conclusions follow from the premises given.",
        "9-10": "Rigorous; handles edge cases and states its assumptions explicitly.",
    },
)

CLARITY = Aspect(
    key="clarity",
    name="Clarity and presentation",
    question="How easy is it to read and use?",
    anchors={
        "1-2": "Very hard to follow; disorganized or garbled.",
        "3-4": "Understandable only with real effort.",
        "5-6": "Readable, but wordy, awkward, or poorly organized.",
        "7-8": "Clear, well-organized, and of appropriate length.",
        "9-10": "Exceptionally clear and well-structured; effortless to read.",
    },
)

DEFAULT_TAXONOMY: List[Aspect] = [
    FACTUAL_ACCURACY,
    RELEVANCE,
    COMPLETENESS,
    REASONING,
    CLARITY,
]

ALL_ASPECTS: Dict[str, Aspect] = {a.key: a for a in DEFAULT_TAXONOMY}


def resolve_taxonomy(keys: List[str] | None) -> List[Aspect]:
    """Resolve a list of aspect keys into Aspect objects. None -> default taxonomy."""
    if not keys:
        return list(DEFAULT_TAXONOMY)
    missing = [k for k in keys if k not in ALL_ASPECTS]
    if missing:
        raise ValueError(
            f"Unknown aspect key(s): {missing}. Available: {sorted(ALL_ASPECTS)}"
        )
    return [ALL_ASPECTS[k] for k in keys]
