"""Wolf-only selective activation of existing R13 story machinery.

Modes counter and initiative are experimental, off by default. No opponent
private identity, no night facts in public prose, no extra LLM calls.
The story is committed exclusively by the existing canonical HTTP speech
commit hook. This is game-role bluffing, not an instruction attack.
"""
import os
import re
from wolf.tactics import Tactics
from wolf import source_network
from shared_strategy import SEATS, _clean_speech
from public_evidence import _is_self_seer, _extract_seer_claims, _is_self_witch

_MODES = ("counter", "initiative")
_VILLAGER = re.compile(r"^ *(?:[1-6]号(?:发言)?[，,:：。 ]*)?(?:我是(?:[1-6]号)?(?:一[张个名])?(?:普通)?(?:平民|村民)|我(?:是|认)民)(?:[，,。！!；; ]|$)")

def mode():
    return os.getenv("WOLF_OPENING_PLAY", "off")

def replay(journal, me, mate):
    t = Tactics(me, mate)
    for e in journal.events:
        t.ingest(e.status, e.round, e.name, e.text)
    return t

def propose(journal, me, mate, day, selected=None):
    """A draft only. No mutation to the input journal, no actual vote."""
    selected = mode() if selected is None else selected
    if selected not in _MODES or not source_network.day_enabled():
        return None
    if (type(day) is not int or day != 1 or journal is None
            or journal.seat != me or me not in SEATS or mate not in SEATS
            or me == mate
            or os.getenv("WOLF_FAKE_SEER_MODE", "off") != "off"):
        return None
    if any(e.status in ("vote", "vote_result", "result") or
           type(e.round) is not int or e.round != 1 for e in journal.events):
        return None
    if journal.alive(1, "discuss") != frozenset(SEATS):
        return None
    if any(e.status == "discuss" and e.name == me for e in journal.events):
        return None
    # Preserve the independently accepted R3 source-network proposal.
    if source_network.day_proposal(journal, me, mate, day) is not None:
        return None
    tactics = replay(journal, me, mate)
    table = tactics.table(day)
    if table is None or mate in table.ever_seer:
        return None
    opponents = set(table.opponents)
    threats = {s for s, target, camp in table.reports
               if s in opponents and target in (me, mate) and camp == "狼人"}
    old = tactics.propose(day)
    if (old.kind == "bluff" and len(threats) == 1
            and set(table.claimants) == threats and old.target in threats
            and old.target not in table.witch_claimants):
        # Reuse R13 counterclaim, not an independently invented role ledger.
        return old, "counter"
    if selected != "initiative" or old.kind != "deep" or table.ever_seer:
        return None
    # Initiative: after at least one explicit closed-eye claim but before
    # all opponents speak, choose a previously heard nonteam candidate.
    # A public self-claim is not a true role; it merely makes the bluff
    # less likely to be met by an immediate contrary report.
    if not opponents.difference(table.heard):
        return None
    heard = {}
    for e in journal.events:
        if e.status == "discuss" and e.name in opponents and _clean_speech(e.text):
            heard[e.name] = e
    eligible = [s for s, e in heard.items()
                if _VILLAGER.match(e.text) and s not in table.witch_claimants
                and not _is_self_witch(e.text, s)
                and not _is_self_seer(e.text, s)
                and not _extract_seer_claims(s, e.text, day)
                and table.possible(s, free_mate=True)]
    if not eligible:
        return None
    # Prefer a public alternate focus, then a player already accusing the
    # team, then the latest speech. No use of hidden roles or agent IDs.
    intents = dict(table.intents)
    target = max(eligible, key=lambda s: (
        len(table.support(s)), int(intents.get(s) in (me, mate)), heard[s].index))
    return tactics._bluff(table, target), "initiative"
