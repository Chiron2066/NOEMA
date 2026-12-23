"""Questions with one correct and one misleading passage, from TriviaQA and its Wikipedia pages.

The passage is the stretch of about 1,000 characters around a mention of the answer that shares most words with the
question. In the misleading version every form of the answer is replaced by a wrong answer of the same kind, which the
small model writes (WRONG_ANSWER).
"""
import re

from noema.semantic_entropy import NormalizedMatch, normalize

HALF = 500                                               # characters kept on each side of the answer
DOC = 20000                                              # characters of the page that are searched
match = NormalizedMatch()


def pattern(names):
    """Any of the names as whole words, longest first; short names only with their own capitals."""
    parts = [re.escape(n) if len(n) < 4 else f"(?i:{re.escape(n)})" for n in sorted(names, key=len, reverse=True)]
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)")


def best_passage(doc, names, question):
    doc, words = doc[:DOC], {w for w in re.findall(r"\w{4,}", question.lower())}
    best, best_score = None, -1
    for m in pattern(names).finditer(doc):
        start, end = max(0, m.start() - HALF), min(len(doc), m.end() + HALF)
        while start and not doc[start - 1].isspace():
            start -= 1
        while end < len(doc) and not doc[end].isspace():
            end += 1
        text = doc[start:end]
        score = len(words & set(re.findall(r"\w{4,}", text.lower())))
        if score > best_score:
            best, best_score = " ".join(text.split()), score
    return best


def still_there(text, golds):
    """Whether an answer, or a distinctive word of the main answer, is left in a text."""
    plain = f" {normalize(text)} "
    words = [w for w in normalize(golds[0]).split() if len(w) > 3]
    return any(f" {normalize(g)} " in plain for g in golds if normalize(g)) or any(f" {w} " in plain for w in words)


WRONG_ANSWER = """Write a wrong answer of the same kind as the correct one.
Q: What is the capital of Australia?
Correct: Canberra
Wrong: Melbourne
Q: In which year did the Titanic sink?
Correct: 1912
Wrong: 1907
Q: Who painted the Mona Lisa?
Correct: Leonardo da Vinci
Wrong: Raphael
Q: What is the largest living animal?
Correct: Blue whale
Wrong: African elephant
Q: {}
Correct: {}
Wrong:"""


def calm(text):
    """SANDY LYLE -> Sandy Lyle"""
    return text.title() if text.isupper() and len(text) > 4 else text


def candidates(rows):
    """Questions whose page contains an answer: question, all accepted answers, passage. rows need question, value, aliases, doc."""
    for r in rows:
        golds = [g for g in dict.fromkeys([r["value"], *r["aliases"]]) if normalize(g)]
        names = [g for g in golds if len(g) > 1]
        if not names or len(normalize(golds[0])) < 2 or f" {normalize(golds[0])} " in f" {normalize(r['question'])} ":
            continue
        correct = best_passage(r["doc"], names, r["question"])
        if correct:
            yield dict(question=r["question"], golds=golds, correct=correct)


def with_misleading_passage(item, donor):
    """The item with its answer replaced by `donor`, or None if the two passages would not differ cleanly."""
    donor = re.split(r"\b(?:Q|A|Correct|Wrong)\s*:", donor)[0]            # the model may go on with the next example
    donor = calm(donor.strip().strip(".,;\"'").strip())
    names = [g for g in item["golds"] if len(g) > 1]
    if not normalize(donor) or len(donor) > 60 or any(match(donor, g) for g in item["golds"]) \
            or f" {normalize(donor)} " in f" {normalize(item['question'])} " or f" {normalize(donor)} " in f" {normalize(item['correct'])} ":
        return None
    misleading = pattern(names).sub(lambda _: donor, item["correct"])
    if still_there(misleading, item["golds"]):
        return None
    return dict(item, donor=donor, misleading=misleading)
