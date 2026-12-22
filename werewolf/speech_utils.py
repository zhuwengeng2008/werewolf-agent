"""Keep public messages within the host limit while preserving whole sentences."""

import re

from vote_utils import public_vote_intent

_SENTENCE = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]+")


def complete_speech(text, limit):
    text = text.strip() if isinstance(text, str) else ""
    if len(text) < limit:
        return text
    sentences = []
    for match in _SENTENCE.finditer(text):
        sentence = match.group().strip()
        if sentence.endswith(("；", ";")):
            sentence = sentence.rstrip("；;") + "。"
        if len(sentence) <= limit:
            sentences.append(sentence)

    trailing = re.search(r"[^。！？!?；;\n]+$", text)
    if trailing:
        target = public_vote_intent(trailing.group())
        if target:
            sentences.append(f"我今天暂投{target}。")

    # Reserve space for an actionable conclusion, then fit preceding evidence
    # sentences in their original order.
    action = next((i for i in range(len(sentences) - 1, -1, -1)
                   if public_vote_intent(sentences[i])), None)
    room = limit - (len(sentences[action]) if action is not None else 0)
    chosen = []
    for i, sentence in enumerate(sentences):
        if i == action:
            chosen.append(sentence)
        elif len(sentence) <= room:
            chosen.append(sentence)
            room -= len(sentence)
    return "".join(chosen)
