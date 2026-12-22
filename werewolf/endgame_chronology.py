"""R4 phase-4 research: exact continuation constraints, conditional claims.

Rules: six seats, two wolves, terminate at zero wolves or wolf parity after
each completed night/day. A continuing action proves that every preceding
settlement was nonterminal. Neither a dead seat nor a player's report alone
is an authenticated identity. Research gate defaults off.
"""
import os
from dataclasses import dataclass
from collections import defaultdict
from shared_strategy import ALL_WORLDS, SEATS, _settlement
from canonical_evidence import collect
from vote_utils import public_vote_intent

def enabled():
    return os.getenv("WEREWOLF_R4_CHRONOLOGY_ENDGAME", "off").strip().lower() == "on"

@dataclass(frozen=True)
class Census:
    alive: frozenset
    stages: tuple
    worlds: tuple
    forced_good: frozenset
    forced_wolf: frozenset

def continuing(world, alive):
    wolves = sum(world[s] == "wolf" for s in alive)
    return 0 < wolves < len(alive) - wolves

def census(journal, day):
    """Return possible worlds under the exact observed game continuation.

    A complete trusted chronology is mandatory; no inferred death list or
    hidden replay role may enter. Only an ongoing pre-ballot action qualifies.
    """
    if (journal is None or journal.seat not in SEATS
            or journal.role != "witch" or type(day) is not int or not 1 <= day <= 4):
        return None
    expected = [(r,k) for r in range(1,day+1)
                for k in ("night_info","vote_result") if r<day or k=="night_info"]
    rows = {}
    order = []
    for e in journal.events:
        if (e.status == "result" or type(e.round) is not int or not 1<=e.round<=day
                or (e.round==day and e.status in ("vote","vote_result"))):
            return None
        if e.status not in ("night_info","vote_result"):
            continue
        key=(e.round,e.status)
        dead=_settlement(e.status,e.name,e.text)
        if dead is None or len(dead)>(2 if e.status=="night_info" else 1):
            return None
        if key in rows:
            if rows[key]!=dead:
                return None
            continue
        rows[key]=dead
        order.append(key)
    if order!=expected:
        return None
    alive=frozenset(SEATS)
    stages=[]
    for key in expected:
        dead=rows[key]
        if not dead<=alive:
            return None
        alive=alive-dead
        if journal.seat not in alive or len(alive)<3:
            return None
        stages.append((key[0],key[1],dead,alive))
    if alive!=journal.alive(day,"vote"):
        return None
    worlds=tuple(w for w in ALL_WORLDS if w[journal.seat]=="witch"
                 and all(continuing(w,a) for _,_,_,a in stages))
    if not worlds:
        return None
    return Census(alive,tuple(stages),worlds,
                  frozenset(s for s in SEATS if all(w[s]!="wolf" for w in worlds)),
                  frozenset(s for s in SEATS if all(w[s]=="wolf" for w in worlds)))

@dataclass(frozen=True)
class ConditionalLine:
    speaker: str
    checks: tuple
    compatible_worlds: int
    live_wolf_sets: tuple

def conditional_lines(journal, c, recorded, withdrawn):
    """Only concordant explicit claims, with provenance in original journal.

    Conditional worlds assume a speaker is the seer AND their reports are
    accurate. An empty set refutes that conjunction, not the speaker's camp.
    The unconditioned census worlds are never removed by these soft claims.
    """
    if not c or withdrawn or len(recorded)!=2 or journal.seat in recorded:
        return ()
    parsed=collect(journal)
    if parsed.conflicts or parsed.suppressed_roles:
        return ()
    claimants={x.speaker for x in parsed.claims
               if x.kind=="role_claim" and x.value=="seer"}
    if claimants!=set(recorded):
        return ()
    result=[]
    for speaker in sorted(claimants):
        info=recorded[speaker]
        if not info.get("explicit"):
            return ()
        pairs=tuple(sorted({(x.target,x.value) for x in parsed.claims
                            if x.kind=="check_claim" and x.speaker==speaker}))
        if not pairs or set(pairs)!=set(info.get("checks") or ()):
            return ()
        if any(n==speaker or n not in SEATS or v not in ("好人","狼人") for n,v in pairs):
            return ()
        worlds=tuple(w for w in c.worlds if w[speaker]=="seer" and
                     all((w[n]=="wolf")== (v=="狼人") for n,v in pairs))
        live=tuple(sorted({tuple(sorted(s for s in c.alive if w[s]=="wolf")) for w in worlds}))
        result.append(ConditionalLine(speaker,pairs,len(worlds),live))
    return tuple(result)

@dataclass(frozen=True)
class ChronologyPlan:
    target: str
    speech: str
    kind: str
    sources: tuple

def terminal_plan(journal, day, recorded, withdrawn, rescues):
    """A narrow vote research rule, not authentication of a seer.

    Require a complete 5->4->3 path, two dead explicit seer claimants,
    a proven contradiction in the expelled player's report, a compatible
    rival's report against that player, and a full settled 3:2 ballot.
    The remaining claimant can still be false; the final target is either
    a conditional inference or a behavior-based hypothesis.
    """
    c=census(journal,day)
    if c is None or len(c.alive)!=3 or day<2:
        return None
    prev,dawn=c.stages[-2:]
    if (prev[:2]!=(day-1,"vote_result") or dawn[:2]!=(day,"night_info")
            or len(prev[2])!=1 or len(prev[3])!=4 or len(dawn[2])!=1):
        return None
    a=next(iter(dawn[2]))
    b=next(iter(prev[2]))
    if a not in c.forced_good or b not in recorded or len(recorded)!=2:
        return None
    other=next(iter(set(recorded)-{b}))
    if other in c.alive:
        return None
    lines={x.speaker:x for x in conditional_lines(journal,c,recorded,withdrawn)}
    if set(lines)!={other,b}:
        return None
    A,B=lines[other],lines[b]
    if ((b,"狼人") not in A.checks or (a,"狼人") not in B.checks
            or not A.compatible_worlds or B.compatible_worlds
            or any(t in c.alive and v=="狼人" for t,v in A.checks+B.checks)):
        return None
    own=journal.seat
    before=c.stages[-3][3]
    if len(before)!=5 or before!=c.alive|{a,b}:
        return None
    # Full prior ballot: cannot derive a new partner relationship from
    # missing, invalid, conflicting or unclosed ballots.
    night_end = next(e.index for e in journal.events
                     if e.status=="night_info" and e.round==day-1)
    vote_end = next(e.index for e in journal.events
                    if e.status=="vote_result" and e.round==day-1)
    ballots=defaultdict(set)
    for e in journal.events:
        if e.status=="vote" and e.round==day-1:
            if (not night_end < e.index < vote_end
                    or e.name not in before or e.text.strip() not in before
                    or e.text.strip()==e.name):
                return None
            ballots[e.name].add(e.text.strip())
    if set(ballots)!=set(before) or any(len(v)!=1 for v in ballots.values()):
        return None
    suspects={p for p in c.alive-{own} if ballots[p]=={a}}
    if len(suspects)!=1:
        return None
    target=next(iter(suspects))
    alternative=next(iter(c.alive-{own,target}))
    if (target in rescues or ballots[b]!={a}
            or any(ballots[p]!={b} for p in (a,own,alternative))
            or not any((target,) == wolfset for wolfset in A.live_wolf_sets)):
        return None
    if A.live_wolf_sets==((target,),) and (alternative,"好人") in A.checks:
        kind="conditional_gold"
        support=(f"这不等于{other}必是真预；若他的报验可信，{alternative}是金水，狼在{target}。")
    elif (set(A.live_wolf_sets)=={(target,),(alternative,)}
          and (target,"好人") in B.checks and (alternative,"好人") not in B.checks):
        kind="false_gold_ballot"
        support=(f"{b}还给{target}报了金水，这份保护不能当真。"
                 f"{other}报过{b}查杀，但剩下两人的身份仍需比较。")
    else:
        return None
    text=(f"昨天{b}出局后剩四人，昨夜{a}出局后还在打三人局。"
          f"按胜负规则，{a}只能是好人，所以{b}报他查杀的说法不成立。"
          +support+
          f"昨天的实票：{target}、{b}→{a}；{alternative}和我→{b}。"
          f"这是查验矛盾和实票推断，我今天先投{target}。")
    if len(text)>210 or public_vote_intent(text,round_no=day)!=target:
        return None
    return ChronologyPlan(target,text,kind,(a,b,other,alternative))
