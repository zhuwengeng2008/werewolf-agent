"""R17 first-two-day evidence-led disclosure.

Public statements never become official checks. Preserve the R16 night
check selection and avoid unsupported identity assertions.
"""
from collections import defaultdict
import os
import re

from public_evidence import _extract_seer_claims, _is_self_seer, _is_seer_retraction
from vote_utils import public_vote_intent


def enabled():
    return os.getenv('SEER_R17_LEADERSHIP', 'on').strip().lower() == 'on'


def active_reports(events, alive, me, day):
    """Only explicit own accounts, by source, not repeated independent votes."""
    active = set()
    reports = defaultdict(dict)
    for event in events:
        if event.status != 'discuss' or event.round > day:
            continue
        s = event.name
        if s not in alive or s == me:
            continue
        if _is_seer_retraction(event.text):
            active.discard(s)
            reports.pop(s, None)
            continue
        if _is_self_seer(event.text, s):
            active.add(s)
        if s not in active:
            continue
        for c in _extract_seer_claims(s, event.text, event.round, previously_claimed=True):
            if c['confidence'] == 'explicit' and c['source']:
                reports[s].setdefault((c['target'], c['verdict']), event.round)
    # Reject conflicting/over-budget accounts rather than selecting one reading.
    usable = {}
    for s in active:
        rows = reports[s]
        if (rows and len(rows) <= day and len({t for t, _ in rows}) == len(rows)
                and all(sum(first <= d for first in rows.values()) <= d for d in range(1,day+1))):
            usable[s] = frozenset(rows)
    return active, usable


def speech_addition(speech, council, journal, checked, day, last_words=False):
    """Strengthen a disclosed truthful report, without changing its vote anchor."""
    if (not enabled() or last_words or council is None or journal is None
            or day not in (1, 2) or not checked):
        return speech
    if journal.alive(day, 'vote') != frozenset(council.board.alive):
        return speech
    known = {n: s for n, s in checked}
    known[journal.seat] = '好人'
    # Existing template is the only authorized disclosure. Don't introduce a
    # check that the old path would not disclose.
    if any(n+'是'+s not in speech for n, s in checked):
        return speech
    active, accounts = active_reports(journal.events, council.board.alive, journal.seat, day)
    if len(active) != 1:
        return speech
    claimant = next(iter(active))
    conflicts = [(n, side) for n, side in sorted(accounts.get(claimant, ()))
                 if n in known and known[n] != side]
    if len(conflicts) != 1:
        return speech
    n, side = conflicts[0]
    if n == journal.seat:
        tail = f'{claimant}对我的报验与我的真实阵营冲突，请核对双方原话。'
    else:
        tail = f'{claimant}对{n}的报验与我的已确认查验相反，请核对双方原话。'
    lead = public_vote_intent(speech, round_no=day)
    allies = tuple(s for s, v in checked if v == '好人' and s in council.board.alive)
    if lead:
        support = set(council.board.supporters(lead))
        known_support = sorted(support.intersection(allies))
        audience = [s for s in council.board.other_audience(lead) if s != claimant]
        if known_support and audience:
            tail += f'请{audience[0]}独立核对{known_support[0]}的归票理由，不把金水意见当查验。'
        elif allies:
            tail += f'请{allies[0]}独立比较证据并说明票向。'
    updated = speech + tail
    if len(updated) <= 210 and public_vote_intent(updated, round_no=day) == lead:
        return updated
    return speech


def first_day_gold_lead(speech, council, checked, scores, reasons, events, day):
    """A provisional main vote only if the existing unique best evidence is
    already backed by gold AND at least one other public preference. The vote
    path independently rechecks the latest evidence; no forced stale plan.
    """
    if not enabled() or day != 1 or council is None or not scores:
        return speech
    gold = {n for n, v in checked if v == '好人' and n in council.board.alive}
    best = max(scores.values())
    leaders = [s for s in scores if scores[s] == best]
    if best <= 0 or len(leaders) != 1 or council.active:
        return speech
    t = leaders[0]
    support = set(council.board.supporters(t))
    if len(support) < 2 or not support & gold or dict(council.board.reach()[0]).get(t) != 0:
        return speech
    # The new appeal must be based on the target's latest own, direct
    # statement. Historical score alone (including a withdrawn assertion)
    # is insufficient. Do not claim an event never happened on the server.
    latest = next((e for e in reversed(events) if e['speaker'] == t and e['round']==day),None)
    if not latest:
        return speech
    text = latest['text']
    if re.search(r'如果|假设|假如|若|据说|听说|转述|引用|撤回|更正|说错|口误|改口|改正|纠正|[“”「」『』"？?]',text):
        return speech
    claims = re.findall(r'(?:^|[。！!])\s*([1-6]号)\s*(?:刚才说|刚刚说|前面说|之前说)',text)
    if (any(n != t and n not in latest.get('previous_speakers',()) for n in claims)
            and any(isinstance(r,str) and r.startswith('attributes_earlier_speech_to_unheard_player:') for r in reasons[t])):
        reason = f'{t}引用的前序发言未出现在我当时收到的记录中，请解释具体依据。'
    elif (any(re.search(r'(?:^|[。！!])\s*(?:我认为)?'+re.escape(g)+r'\s*(?:是狼人|是狼)(?:[。！!,，]|$)',text) for g in gold)
            and any(isinstance(r,str) and r.startswith('accuses_officially_verified_good:') for r in reasons[t])):
        reason = f'{t}对已验好人的指控需要重新核对。'
    else:
        return speech
    updated = speech + reason + f'今天建议投{t}，这是暂定推断，有可靠反证再改。'
    updated = council.appeal(updated, t)
    if len(updated) <= 210 and public_vote_intent(updated, round_no=day) == t:
        return updated
    return speech
