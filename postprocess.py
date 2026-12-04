"""short answer and yes,no post processing."""

YES_NO_STARTERS = [
    "is", "are", "was", "were",
    "do", "does", "did",
    "can", "could",
    "has", "have", "had",
    "will", "would", "should",
]

PREFIXES = ["final answer:", "answer:", "(a)", "(b)", "(c)", "(d)"]
WRAPPERS = [("**", "**"), ("*", "*"), ("`", "`"), ('"', '"'), ("'", "'"), ("(", ")"), ("[", "]")]


def strip_prefix(text):
    text = text.strip()
    lower = text.lower()

    for prefix in PREFIXES:
        if lower.startswith(prefix):
            return text[len(prefix):].strip()

    return text


def clean_answer(raw, question):
    if not raw:
        return ""

    text = strip_prefix(raw)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""

    answer = strip_prefix(lines[0])

    # remove wrappers that could be around the answer
    changed = True
    while changed:
        changed = False
        answer = answer.strip()

        for left, right in WRAPPERS:
            if answer.startswith(left) and answer.endswith(right) and len(answer) > len(left) + len(right):
                answer = answer[len(left):-len(right)].strip()
                changed = True

    answer = answer.rstrip(".,;").strip()

    # make "Yes, {text}" / "No, {text}" only yes/no
    question_lower = question.strip().lower()
    first_word = question_lower.split()[0] if question_lower else ""

    if first_word in YES_NO_STARTERS and " or " not in question_lower:
        answer_lower = answer.lower()

        for word in ("yes", "no"):
            if answer_lower == word:
                return word
                
            if answer_lower.startswith(word) and answer_lower[len(word)] in ",.;:!?":
                return word

    return answer
