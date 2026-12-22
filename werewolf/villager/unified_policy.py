"""Non-chaining vote arbiter. Research-only, all adapters default off."""
from dataclasses import dataclass
from villager import cross_round_bridge, argument_policy, behavior_policy

BRIDGE_REASONS=frozenset(("stable_legal_last_resort_no_evidence","soft_gold_avoidance_no_model",
    "public_evidence_fallback","same_round_soft_focus_emergency"))
SAG_REASONS=frozenset(("stable_legal_last_resort_no_evidence","soft_gold_avoidance_no_model",
    "public_evidence_fallback","contested_role_reciprocal_push_weak_fallback",
    "contested_stale_anchor_reciprocal_fallback"))
BAG_REASONS=BRIDGE_REASONS
STRONG=("self_false_target","seer_coherent_targets","seer_tiebreak_target","duel_self_target",
        "split_report_target","vote_double_standards","wolf_targets")
@dataclass(frozen=True)
class Decision:
    target:str
    reason:str
    proposals:tuple
    outcome:str

def select(old,reason,choices,evidence,me,day,raw_valid,speech_target,finished=False):
    baseline=lambda why,proposals=():Decision(old,reason,tuple(proposals),why)
    if not (cross_round_bridge.enabled() or argument_policy.enabled() or behavior_policy.enabled()):
        return baseline("disabled")
    if finished or old not in choices or me in choices or type(day) is not int or not 1<=day<=4:
        return baseline("state_or_legality")
    if raw_valid or speech_target in choices:
        return baseline("usable_model_or_plan")
    if any(evidence.get(k) for k in STRONG):
        return baseline("strong_anchor")
    proposals=[]
    def append(module,target,label):
        if target is None:return
        if target not in choices:raise ValueError("illegal proposal")
        if target!=old:proposals.append((module,target,label))
    try:
        ledger=evidence.get("cross_round_ledger")
        if (cross_round_bridge.enabled() and day>=2 and reason in BRIDGE_REASONS
                and ledger is not None and ledger.day==day and ledger.me==me
                and set(ledger.alive)==set(choices)|{me}):
            p=cross_round_bridge.improve(ledger,evidence,old)
            if p is not None:append("bridge",p.target,"shared_bridge_"+p.kind)
        if argument_policy.enabled() and day==1 and reason in SAG_REASONS:
            t=argument_policy.choose(evidence.get("argument_duel"),old,choices,evidence,reason,raw_valid,speech_target)
            append("sag",t,"argument_temporal_duel_fallback")
        if behavior_policy.enabled() and reason in BAG_REASONS:
            board=behavior_policy.board_for(me,day,choices,"vote")
            t,why=behavior_policy.decide(board,me,old,choices,evidence,reason,raw_valid,speech_target)
            append("bag",t,"behavior_joint_vote_fallback")
    except Exception:
        return baseline("adapter_error",proposals)
    targets={t for _,t,_ in proposals}
    if len(targets)>1:return baseline("conflict",proposals)
    if not targets:return baseline("no_proposal")
    # On agreement, the first source label is retained only for logging.
    return Decision(proposals[0][1],proposals[0][2],tuple(proposals),"admitted")
