"""Weak-fallback temporal duel adapter; research-only, no identity proof."""
import os
from dataclasses import dataclass
from types import SimpleNamespace
from shared_strategy import SEATS, Event, ALL_WORLDS
from shared_argument_graph import analyze
from shared_argument_rank import compare
from shared_report_ledger import preference, independent

def enabled():
    return os.getenv("VILLAGER_ARGUMENT_DUEL","off").strip().lower()=="on"

@dataclass(frozen=True)
class Duel:
    later:str
    earlier:str
    probabilities:tuple
    supporters:tuple

def build(me,day,choices,speeches):
    # A general graph may have any number of accounts. This *specific
    # action* compares a unique live, noncontradicted reciprocal duel.
    if not enabled() or day!=1 or me not in SEATS or me in choices:return None
    rows=[s for s in speeches if s.get("round")==day and s.get("speaker") in SEATS and isinstance(s.get("text"),str)]
    if len(rows)>32:return None
    events=tuple(Event(i+1,"discuss",day,s["speaker"],s["text"]) for i,s in enumerate(rows))
    graph=analyze(SimpleNamespace(seat=me,events=events),day)
    active={a.actor:a for a in graph.accounts if a.active}
    if len(active)!=2 or any(a.conflicts or a.withdrawn for a in active.values()):return None
    pairs={(x.actor,x.target) for x in graph.signals if x.kind=="counterblack" and x.day==day and {x.actor,x.target}==set(active)}
    if len(pairs)!=1:return None
    later,earlier=next(iter(pairs))
    # Timing advantage is not credible when the earlier claimant's own
    # stated check reason depends on information from after that check.
    if any(x.kind=="n1_future_reason" and x.actor==earlier for x in graph.signals):return None
    if not {later,earlier}<=set(choices):return None
    book=compare(graph,tuple(w for w in ALL_WORLDS if w[me]=="villager"),me)
    if not book:return None
    probabilities=tuple((s,book[s]["wolf"]) for s in sorted(set(choices)))
    p=dict(probabilities)
    if p[later]-p[earlier]<.08:return None
    latest={s["speaker"]:s["text"] for s in rows}
    supporters=tuple(s for s,t in sorted(latest.items()) if s in choices and s not in (later,earlier) and independent(t) and preference(s,t,day)==later)
    return Duel(later,earlier,probabilities,supporters)

def choose(duel,old,choices,evidence,reason,raw_valid,speech_target):
    if not enabled() or duel is None:return None
    if raw_valid or speech_target in choices or old not in choices or old==duel.later:return None
    if reason not in ("stable_legal_last_resort_no_evidence","soft_gold_avoidance_no_model","public_evidence_fallback",
                      "contested_role_reciprocal_push_weak_fallback","contested_stale_anchor_reciprocal_fallback"):
        return None
    if any(evidence.get(k) for k in ("self_false_target","seer_coherent_targets","seer_tiebreak_target","duel_self_target",
                                     "split_report_target","vote_double_standards","wolf_targets")):return None
    if duel.later in set(evidence.get("claimed_witches") or ())|set(evidence.get("gold_targets") or ())|set(evidence.get("provisional_good") or ()):return None
    p=dict(duel.probabilities)
    if p.get(duel.later,0)-p.get(old,0)<.08:return None
    scores=evidence.get("risk_scores") or {}
    if scores.get(old,0)>scores.get(duel.later,0)+.5:return None
    if old!=duel.earlier and not duel.supporters:return None
    return duel.later
