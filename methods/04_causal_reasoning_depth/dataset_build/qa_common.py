"""
Shared helpers used by multiple pipeline scripts (generate_qa_causalprobe_e.py,
rebalance_topics.py): topic mapping, answer-position balancing, output
schema validation.
"""

SECTION_TO_TOPIC = {
    "world": "World/Conflict",
    "business": "Economy/Business",
    "science": "Science",
    "science_and_environment": "Environment/Climate",
    "environment": "Environment/Climate",
    "technology": "Technology",
    "culture": "Culture",
    "health": "Health",
    "politics": "Politics",
    "entertainment_and_arts": "Culture",
}


def topic_for(article):
    return SECTION_TO_TOPIC.get(article.get("section"), "Other")


def truncate_body(body, max_chars=6000):
    return body if len(body) <= max_chars else body[:max_chars] + "..."


def balanced_position_pool(n, rng):
    """n target answer-positions (1-4), as evenly split as n allows, shuffled.

    E.g. n=100 -> exactly twenty-five 1s, 2s, 3s, 4s in random order. Using
    an exact pool instead of independent random shuffles per item avoids
    residual skew (independent shuffles on ~100 items land around 26/17/29/28
    by chance, not 25/25/25/25) -- with a small item count, even that
    residual skew is something a model could exploit.
    """
    base, rem = divmod(n, 4)
    pool = [pos for pos in (1, 2, 3, 4) for _ in range(base)]
    pool += rng.sample([1, 2, 3, 4], rem)  # distribute the remainder fairly
    rng.shuffle(pool)
    return pool


def assign_answer_position(qa, target_position, rng):
    """Rearrange qa's 4 choices so the correct one lands at target_position.

    LLM generators have a documented positional bias -- a model being
    evaluated could exploit a fixed slot without any real reasoning.
    """
    choices = [qa["choice_1"], qa["choice_2"], qa["choice_3"], qa["choice_4"]]
    correct_text = choices.pop(qa["answer"] - 1)
    rng.shuffle(choices)  # remaining 3 distractors, in random order
    choices.insert(target_position - 1, correct_text)
    qa["choice_1"], qa["choice_2"], qa["choice_3"], qa["choice_4"] = choices
    qa["answer"] = target_position
    return qa


def validate_item(qa):
    required = ["context", "question", "choice_1", "choice_2", "choice_3", "choice_4", "answer"]
    if not all(k in qa for k in required):
        return False
    if qa["answer"] not in (1, 2, 3, 4):
        return False
    choices = [qa["choice_1"], qa["choice_2"], qa["choice_3"], qa["choice_4"]]
    if any(not isinstance(c, str) or not c.strip() for c in choices):
        return False
    if len(set(c.strip().lower() for c in choices)) < 4:
        return False  # duplicate choices
    return True
