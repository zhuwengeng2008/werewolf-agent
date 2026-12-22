"""Seat-local strategic medicine. Referee facts are hard; reports are not.

No model call or probability calibration. All new choices require a complete
pre-night census. Inventory/receipt validation and action reservation remain
in WitchAgent. Ordinary one-action-per-night rules are preserved.
"""
from collections import Counter
from dataclasses import dataclass
import os

from public_evidence import (_extract_seer_claims, _is_self_seer,
                             _is_seer_retraction)
from shared_strategy import ALL_WORLDS, SEATS, _settlement
from vote_utils import public_vote_intent


def enabled():
    return os.getenv('WITCH_STRATEGIC_MEDICINE', 'on').strip().lower() == 'on'


@dataclass(frozen=True)
class Night:
    me: str
    day: int
    alive: frozenset
    wolf_counts: tuple
    ballots: tuple
    reports: tuple
    active: tuple
    intents: tuple


def snapshot(journal, me, day, known_out):
    """Only received public events, prior complete host results, own role."""
    if (journal is None or journal.seat != me or me not in SEATS or
            type(day) is not int or day != 2):
        return None
    if any(e.status == 'result' or e.round >= day for e in journal.events):
        return None
    alive = journal.alive(day, 'skill')
    if alive is None or me not in alive or alive != set(SEATS)-set(known_out) or len(alive)<3:
        return None
    # Every previous stage followed by another stage must have been ongoing.
    stages=[]
    for rnd in range(1,day):
        after_night=journal.alive(rnd,'vote')
        after_vote=journal.alive(rnd,'vote',last_words=True)
        if after_night is None or after_vote is None:
            return None
        stages.extend((after_night,after_vote))
    worlds=[w for w in ALL_WORLDS if w[me]=='witch' and all(
        0 < 2*sum(w[t]=='wolf' for t in stage) < len(stage) for stage in stages)]
    if not worlds:
        return None
    counts=tuple(sorted({sum(w[t]=='wolf' for t in alive) for w in worlds}))
    # Only full, internally consistent, settled previous ballot, not intentions.
    prior=journal.alive(day-1,'vote')
    votes={}
    for e in journal.events:
        if e.status=='vote' and e.round==day-1 and e.name in prior:
            votes.setdefault(e.name,set()).add(e.text)
    ballots=()
    if set(votes)==set(prior) and all(len(ts)==1 and next(iter(ts)) in prior-{s} for s,ts in votes.items()):
        pairs=tuple(sorted((s,next(iter(ts))) for s,ts in votes.items()))
        tally=Counter(t for _,t in pairs)
        tops={t for t,n in tally.items() if n==max(tally.values())}
        outcome=frozenset(tops) if len(tops)==1 else frozenset()
        actual={_settlement(e.status,e.name,e.text) for e in journal.events if e.status=='vote_result' and e.round==day-1}
        if actual=={outcome}:ballots=pairs
    # Active, explicit accounts only, including earlier claims by dead seats.
    # None is elevated to a private check.
    active=set(); reports={}; withdrawn=set(); intents={}
    first_ballot=min((e.index for e in journal.events if e.round==day-1 and e.status in ("vote","vote_result")),default=0)
    for e in journal.events:
        s=e.name
        if e.status!='discuss' or s not in SEATS or s==me:continue
        if e.index<first_ballot and e.text.strip():
            intents[s]=public_vote_intent(e.text,round_no=day-1)
        if _is_seer_retraction(e.text):
            withdrawn.add(s);active.discard(s);reports.pop(s,None);continue
        if s in withdrawn:continue
        if _is_self_seer(e.text,s):active.add(s)
        if s not in active or e.index>=first_ballot:continue
        for c in _extract_seer_claims(s,e.text,e.round,previously_claimed=True):
            if c['confidence']=='explicit' and c['source'] and c['target']!=s:
                reports.setdefault(s,set()).add((c['target'],c['verdict']))
    accounts=[]
    for s in sorted(active):
        checks=reports.get(s,set())
        if (not checks or (me,'狼人') in checks or len(checks)>day-1 or
                len({t for t,v in checks})!=len(checks)):
            continue
        # At least one feasible complete truthful account. No hard assumption
        # that such an account is true, or that some account must be true.
        if any(w[s]=='seer' and all((w[t]=='wolf')==(v=='狼人') for t,v in checks) for w in worlds):
            accounts.append((s,tuple(sorted(checks))))
    return Night(me,day,alive,counts,ballots,tuple(accounts),tuple(sorted(active)),
                 tuple(sorted((s,t) for s,t in intents.items() if t in SEATS)))


def choose(night, baseline, inventory, knife, scores, *, confirmed_rescues=()):
    """Only add a second-night poison to an otherwise unused action.

    A conditional partner inference is *not* a confirmed alignment. Require
    an actual closed ballot against our known-good self, a feasible earlier
    explicit report and a unique candidate. Do not sacrifice an actual rescue
    recipient on this weaker evidence. Preserve all R14 active medicines.
    """
    if (night is None or night.day!=2 or baseline!='不使用' or
            'antidote' in inventory or 'poison' not in inventory or
            len(night.alive)!=5 or not confirmed_rescues or knife is not None or
            len(night.reports)!=1 or not night.ballots):
        return None
    reporter,checks=night.reports[0]
    votes=dict(night.ballots)
    removed=[t for t,v in checks if v=='狼人' and t not in night.alive
             and votes.get(reporter)==t and votes.get(t)==night.me]
    if len(removed)!=1 or reporter not in night.alive or reporter not in confirmed_rescues:
        return None
    # The sole plausible account must have the independent, PRIVATE rescue
    # record as corroboration. This is still not an alignment check.
    if set(night.active)-{reporter,removed[0]}:
        return None
    # A 3:2:1 profile leaves another independent alternative. Only act on a
    # closed 4:2 split where every other voter actually supported the black.
    if Counter(votes.values()) != {removed[0]:4,night.me:2} or votes.get(night.me)!=removed[0]:
        return None
    # Count all co-voters before exclusions: excluding the rescued player must
    # not magically turn a multiple-candidate accusation into a unique one.
    legal=night.alive-{night.me,reporter}
    cand=sorted(t for t in legal if votes.get(t)==night.me and (t,'好人') not in checks)
    if (len(cand)==1 and cand[0] not in confirmed_rescues and scores.get(cand[0],0)>=0
            and dict(night.intents).get(cand[0])==night.me):
        return '毒'+cand[0], 'closed_ballot_partner_under_report'
    return None
