"""E05: bounded historical ballot provenance; no role or action inference."""
from collections import defaultdict
import re
import unicodedata

from shared_strategy import SEATS, _settlement


def settled_records(votes, settlements, before):
    """Prior, unambiguous, recognized host settlements only, in receipt order.

    A partial set is still partial, and no unreceived vote is inferred. A
    contradictory/invalid duplicate of a voter or settlement invalidates that
    item. Current and future rounds cannot enter a normal decision.
    """
    if type(before) is not int or not 1 <= before <= 5:
        return []
    outcomes = defaultdict(set)
    for day, status, name, text in settlements:
        if status != 'vote_result' or type(day) is not int or not 1 <= day < before:
            continue
        value = _settlement(status, name, text)
        if value is not None and ((not value and name in SEATS) or
                                  (name not in (None, '') and name not in SEATS)):
            value = None
        outcomes[day].add(value)
    closed = {d for d, rs in outcomes.items() if len(rs) == 1 and None not in rs}
    targets = defaultdict(set)
    for row in votes:
        day, voter, target = row.get('round'), row.get('voter'), row.get('target')
        if type(day) is int and day in closed and voter in SEATS:
            targets[day, voter].add(target if target in SEATS and target != voter else None)
    result, seen = [], set()
    for row in votes:
        day, voter, target = row.get('round'), row.get('voter'), row.get('target')
        key = (day, voter)
        if (type(day) is int and day in closed and voter in SEATS and target in SEATS
                and target != voter and key not in seen and targets[key] == {target}):
            seen.add(key)
            result.append(dict(round=day, voter=voter, target=target))
    return result


def ballot_line(row):
    return f"第{row['round']}轮{row['voter']}投{row['target']}"


def visible_history(history, records):
    """Only filter entire SDK-authored ballot entries, never parse player text."""
    prefix = '[公开投票事件] '
    allowed = {prefix + ballot_line(row) for row in records}
    return '\n'.join(str(item) for item in history
                     if not str(item).startswith(prefix) or str(item) in allowed)


# This is NOT a general Chinese semantic validator. Only a literal, complete,
# explicit historical ballot list, with an explicit day and no other clauses,
# can trigger a diagnostic. No inference from 'maybe', quotes, or predictions.
_HEADER = re.compile(r'(?:回顾|复盘)?(?:R([1-4])|第([1-4一二三四])(?:天|轮|日))票型\s*:\s*(.+)', re.I)
_ACTOR = r'(?:我|[1-6]号?)'
_GROUP = re.compile(r'(?P<only>仅|只有)?(?P<voters>'+_ACTOR+r'(?:、'+_ACTOR+r')*)\s*(?:均|都|全部|实际)?\s*投(?:票)?(?:给)?\s*(?P<target>[1-6])号?')
_QUOTE = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"]*"|‘[^’]*’')
_CHINESE = dict(zip('一二三四', range(1,5)))


def contradictory_days(speech, me, before, records):
    if me not in SEATS or type(before) is not int or not isinstance(speech, str):
        return ()
    # Mask quotes before splitting; do not accidentally parse inside a quote.
    text = unicodedata.normalize('NFKC', speech)
    text = _QUOTE.sub(' [引语] ', text)
    if re.search(r"[“”「」『』\"‘’']", text):
        return ()
    by_day = defaultdict(dict)
    for row in records:
        by_day[row['round']][row['voter']] = row['target']
    days = set()
    for sentence in re.split(r'[。.!！?？；;\n]', text):
        header = _HEADER.fullmatch(sentence.strip())
        if not header:
            continue
        day_text = header.group(1) or header.group(2)
        day = int(day_text) if day_text.isascii() else _CHINESE[day_text]
        if not day < before or day not in by_day:
            continue
        observed, claimed, only = by_day[day], {}, []
        valid = True
        for clause in header.group(3).split(','):
            group = _GROUP.fullmatch(clause.strip())
            if not group:
                valid = False; break
            tokens = group['voters'].split('、')
            voters = {me if v == '我' else v[0]+'号' for v in tokens}
            target = group['target']+'号'
            if len(voters) != len(tokens) or voters & claimed.keys() or not voters <= observed.keys():
                valid = False; break
            claimed.update({v:target for v in voters})
            if group['only']:
                only.append((voters,target))
        if valid and (any(observed[v] != t for v,t in claimed.items()) or
                      any(any(t == target and v not in voters for v,t in observed.items())
                          for voters,target in only)):
            days.add(day)
    return tuple(sorted(days))

