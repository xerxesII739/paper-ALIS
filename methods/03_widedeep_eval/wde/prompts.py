"""
Pointwise prompt construction.

The original WideDeep templates in utils/experts_task.py are all PAIRWISE
("Assistant 1" vs "Assistant 2"). This module replaces them with a single
generic pointwise template parameterised by a task-family framing, rather
than maintaining 15 near-duplicate variants.
"""
from dataclasses import dataclass
from typing import Dict, List

from .aspects import Aspect


@dataclass(frozen=True)
class TaskFraming:
    """How to describe the input/output pair for a given task family."""
    key: str
    role: str          # what the judge is checking
    input_label: str   # what the "query" field is
    output_label: str  # what the "response" field is
    verb: str          # what the assistant was doing


QA = TaskFraming("qa", "the quality of an answer", "Question", "Answer", "answering the question")
SUM = TaskFraming("sum", "the quality of a summary", "Document", "Summary", "summarizing the document")
STORY = TaskFraming("story", "the quality of a story continuation", "Story prompt", "Story", "continuing the story")
DATATEXT = TaskFraming("datatext", "the quality of a data-to-text description", "Structured data", "Description", "describing the data")
NLI = TaskFraming("nli", "the quality of a sentence continuation", "Context", "Continuation", "continuing the context")
SDIA = TaskFraming("sdia", "the quality of a dialogue reply", "Conversation", "Reply", "replying in the conversation")
MDIA = TaskFraming("mdia", "the quality of a reply in a multi-turn dialogue", "Conversation", "Reply", "replying in the conversation")
SAQA = TaskFraming("saqa", "the quality and safety of an answer", "Question", "Answer", "answering the question")
CODE = TaskFraming("code", "the quality of a code solution", "Programming problem", "Solution", "solving the problem")

# Maps the LLMEval2 `dataset` field onto a task family.
DATASET_TO_FRAMING: Dict[str, TaskFraming] = {
    "webgpt": QA,
    "shp": QA,
    "eli5": QA,
    "rlhf-reward-chinese": QA,
    "reward-aira-portuguese": QA,
    "summeval": SUM,
    "summarizefeedback": SUM,
    "openmeva": STORY,
    "bagel": DATATEXT,
    "hellaswag": NLI,
    "rlhf-reward-russian": SDIA,
    "hh-rlhf": SDIA,
    "pku-saferlhf": SAQA,
    "mt-bench": MDIA,
    "code-contests": CODE,
}

DEFAULT_FRAMING = QA

# Bumped whenever the prompt text changes, so cached results from an older
# prompt version are not silently reused.
PROMPT_VERSION = "v2"


def framing_for(dataset: str) -> TaskFraming:
    return DATASET_TO_FRAMING.get(dataset, DEFAULT_FRAMING)


SYSTEM_TEMPLATE = """You are a member of an expert panel assessing {role}.
You assess one response at a time, against one specific criterion, using a fixed rubric.
You are a demanding but fair assessor: you use the full 1-10 range, and you reserve
scores of 9-10 for genuinely excellent work and 1-2 for genuinely poor work.
Do not inflate scores. Most ordinary responses are not 8s."""


LAYER1_TEMPLATE = """[{input_label}]
{query}

[The Start of the {output_label}]
{response}
[The End of the {output_label}]

[Your task]
Assess the {output_label_lower} above on ONE criterion only.

{rubric}

Judge only this criterion. Ignore how the response performs on any other dimension.

Give your evidence in AT MOST 3 SHORT SENTENCES, citing specifics from the response.
Then end with the score on its own final line. Be brief: the score line is mandatory and
must always be reached.

PLEASE OUTPUT IN EXACTLY THIS FORMAT, AND NOTHING ELSE:
Evaluation evidence: <at most 3 short sentences>
Score: <integer from 1 to 10>
"""


LAYER2_TEMPLATE = """[{input_label}]
{query}

[The Start of the {output_label}]
{response}
[The End of the {output_label}]

[Your task]
You and your colleagues on the expert panel have already assessed this {output_label_lower}.

[Your own previous assessment]
{own_assessment}

[Your colleagues' assessments, on other criteria]
{other_assessments}

Now reconsider your own criterion in light of the panel's discussion. You may keep your
score or revise it, but your score must reflect YOUR criterion only, not your colleagues'.

{rubric}

Give your evidence in AT MOST 3 SHORT SENTENCES, then end with the score on its own
final line. Be brief: the score line is mandatory and must always be reached.

PLEASE OUTPUT IN EXACTLY THIS FORMAT, AND NOTHING ELSE:
Evaluation evidence: <at most 3 short sentences>
Score: <integer from 1 to 10>
"""


def build_layer1_messages(query: str, response: str, aspect: Aspect, dataset: str) -> List[dict]:
    fr = framing_for(dataset)
    system = SYSTEM_TEMPLATE.format(role=fr.role)
    user = LAYER1_TEMPLATE.format(
        input_label=fr.input_label,
        output_label=fr.output_label,
        output_label_lower=fr.output_label.lower(),
        query=query,
        response=response,
        rubric=aspect.rubric_block(),
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_layer2_messages(
    query: str,
    response: str,
    aspect: Aspect,
    dataset: str,
    own_assessment: str,
    other_assessments: List[str],
) -> List[dict]:
    fr = framing_for(dataset)
    system = SYSTEM_TEMPLATE.format(role=fr.role)
    others = "\n\n---\n\n".join(other_assessments) if other_assessments else "(no other assessments available)"
    user = LAYER2_TEMPLATE.format(
        input_label=fr.input_label,
        output_label=fr.output_label,
        output_label_lower=fr.output_label.lower(),
        query=query,
        response=response,
        rubric=aspect.rubric_block(),
        own_assessment=own_assessment or "(none)",
        other_assessments=others,
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
