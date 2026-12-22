"""Per-role wire-plan evidence audit (not a new voting policy).

Track actual successful notices, stable semantic keys, and exact source
digests. A new signal is not proof of a rational change, and an unparsed
message can contain evidence the bounded grammar did not understand.
"""
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
from collections import defaultdict
from public_evidence import (_is_self_seer, _is_self_witch, _is_seer_retraction,
                             _extract_seer_claims)
from shared_strategy import SEATS, _settlement
from vote_utils import public_vote_read, public_vote_focus

DECISION_CONTEXT = ContextVar("r4_decision_context", default=None)
ROLES = frozenset(("wolf","villager","seer","witch"))
STATUSES = frozenset(("discuss","night_info","vote","vote_result","skill_result","result"))


def record_decision(role, day, target, reason):
    """Attach the actual selected role reason to this request, not the game.

    A late worker cannot annotate a subsequent request's returned ballot.
    Keep this audit out of decision control flow.
    """
    try:
        meta = DECISION_CONTEXT.get()
        if (meta is not None and not meta.get("decision_sealed")
                and meta.get("status") == "vote" and meta.get("role") == role
                and meta.get("round") == day and target in SEATS):
            rows = meta.setdefault("role_decisions", [])
            if len(rows) < 12:
                rows.append((target, str(reason)[:240]))
    except Exception:
        pass


@dataclass(frozen=True)
class EvidenceVersion:
    raw: frozenset
    signals: tuple
    complete: bool


@dataclass(frozen=True)
class WirePlan:
    text_hash: str
    target: object
    kind: str
    state: str
    focus: object
    evidence: EvidenceVersion


class EvidenceTrail:
    def __init__(self):
        self.reset()

    def reset(self):
        self.rows = {}
        self.seen = {}
        self.incomplete = set()

    def start(self, role):
        self.rows.pop(role, None)
        self.seen.pop(role, None)
        self.incomplete.discard(role)

    def record(self, role, status, name, text, day):
        if role not in ROLES or status not in STATUSES:
            return
        if type(day) is not int or not 1 <= day <= 4:
            self.incomplete.add(role)
            return
        name = name if name in SEATS else ""
        text = str(text or "")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        identity = (day,status,name,digest)
        seen = self.seen.setdefault(role,set())
        if identity in seen:
            return
        if len(seen)>=128 or len(text)>4000:
            self.incomplete.add(role)
            return
        seen.add(identity)
        self.rows.setdefault(role,[]).append((day,status,name,text,digest))

    def snapshot(self, role, day, own):
        # "complete" refers ONLY to this bounded audit buffer, not to the
        # host's delivery completeness or full natural-language understanding.
        raw, facts = set(), {}
        declared, retracted = set(), set()
        prefs = {}
        ballot_rows = defaultdict(dict)
        settlements = defaultdict(set)
        for rnd,status,name,text,digest in self.rows.get(role,()):
            if rnd>day or (status=="discuss" and name==own):
                continue
            src=(rnd,status,name,digest[:16])
            raw.add(src)
            if status=="discuss" and name in SEATS:
                if _is_seer_retraction(text):
                    retracted.add(name)
                    declared.discard(name)
                    for key in list(facts):
                        if key[0] in ("seer_claim","check_claim") and key[1]==name:
                            del facts[key]
                    facts.setdefault(("seer_withdrawal",name),src)
                if name not in retracted:
                    if _is_self_seer(text,name):
                        declared.add(name)
                        facts.setdefault(("seer_claim",name),src)
                    for c in _extract_seer_claims(name,text,rnd,previously_claimed=name in declared):
                        facts.setdefault(("check_claim",name,c["target"],c["verdict"],c["confidence"]),src)
                if _is_self_witch(text,name):
                    facts.setdefault(("witch_claim",name),src)
                read=public_vote_read(text,round_no=rnd)
                key=(rnd,name)
                if read.target and read.target!=name:
                    # The same preference with rephrased reasoning is not
                    # a new structured preference. Keep its first source.
                    item=("preference",rnd,name,read.target,read.kind)
                    old=prefs.get(key)
                    prefs[key]=(item,old[1] if old and old[0]==item else src)
                else:
                    focus=public_vote_focus(text,round_no=rnd)
                    if focus and focus!=name:
                        item=("focus",rnd,name,focus)
                        old=prefs.get(key)
                        prefs[key]=(item,old[1] if old and old[0]==item else src)
                    else:
                        prefs.pop(key,None)
            elif status in ("night_info","vote_result"):
                dead=_settlement(status,name,text)
                settlements[(rnd,status)].add(dead)
                if dead is not None:
                    facts.setdefault(("settlement",rnd,status,*sorted(dead)),src)
            elif status=="vote" and name in SEATS:
                # Only settled, nonconflicting legal ballots are projected.
                target=text.strip()
                ballot_rows[(rnd,name)].setdefault(target,src)
            # A private skill_result is a raw receipt notice only. This
            # projection cannot verify it or infer an official role fact.
        facts.update(dict(prefs.values()))
        for (rnd,name),values in ballot_rows.items():
            settled=settlements.get((rnd,"vote_result"),set())
            if len(settled)==1 and None not in settled and len(values)==1:
                target,src=next(iter(values.items()))
                if target in SEATS and target!=name:
                    facts.setdefault(("settled_ballot",rnd,name,target),src)
        complete=(role not in self.incomplete and own in SEATS)
        return EvidenceVersion(frozenset(raw),
                               tuple(sorted(facts.items(),key=lambda p:repr(p[0]))),complete)


def compare(before, after):
    a,b=dict(before.signals),dict(after.signals)
    added=sorted(set(b)-set(a),key=repr)
    removed=sorted(set(a)-set(b),key=repr)
    raw_new=len(after.raw-before.raw)
    if not (before.complete and after.complete):
        status="audit_incomplete"
    elif added or removed:
        status="tracked_signal_change"
    elif raw_new:
        status="new_delivery_no_tracked_change"
    else:
        status="no_new_tracked_delivery"
    return {"status":status,"raw_new":raw_new,
            "added":[[k,b[k]] for k in added],
            "removed":[[k,a[k]] for k in removed]}
