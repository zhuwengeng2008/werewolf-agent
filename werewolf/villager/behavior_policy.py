"""Stage-aware weak-fallback vote / pressure question experiment."""
import os
from contextvars import ContextVar
from shared_behavior_graph import question
from shared_behavior_value import pair_rank,robust_values
from vote_utils import public_vote_intent
READER=ContextVar("behavior_board_reader",default=None)
def enabled():
    return os.getenv("VILLAGER_BEHAVIOR_ACTION","off").strip().lower()=="on"
def board_for(me,day,choices,status):
    if not enabled():return None
    read=READER.get()
    if read is None:return None
    try:
        seat,b=read("villager",status,day)
        if seat!=me or b is None or b.status!="ok" or b.day!=day or set(b.alive)!=(set(choices)|{me}):return None
        return b
    except Exception:return None

def decide(board,me,old,choices,evidence,reason,raw_valid,speech_target):
    if not enabled():return None,"disabled"
    if board is None:return None,"board_unavailable"
    if not board.no_black:return None,"recognized_black"
    if raw_valid or speech_target in choices:return None,"usable_model_or_plan"
    if reason not in ("stable_legal_last_resort_no_evidence","soft_gold_avoidance_no_model","public_evidence_fallback","same_round_soft_focus_emergency"):
        return None,"existing_reason"
    if any(evidence.get(k) for k in ("self_false_target","seer_coherent_targets","seer_tiebreak_target","duel_self_target",
            "split_report_target","vote_double_standards","wolf_targets")):return None,"strong_anchor"
    if old not in choices:return None,"old_illegal"
    protected=set(evidence.get("claimed_witches") or ())|set(evidence.get("gold_targets") or ())|set(evidence.get("provisional_good") or ())|set(evidence.get("claimants") or ())
    rs=evidence.get("risk_scores") or {}
    eligible=[]
    for t in choices:
        if t==old or t in protected:continue
        if rs.get(old,0)>rs.get(t,0)+.5:continue
        # One sourced soft observation may enter comparison; no requirement
        # for three flags or for everyone to have spoken.
        if board.rubric(t)<=board.rubric(old) and board.vector(t)[9]<=board.vector(old)[9] and board.vector(t)[5]<=board.vector(old)[5]:continue
        eligible.append(t)
    if not eligible:return None,"no_distinguishing_observation"
    p=pair_rank(board,me,ongoing=True);h=pair_rank(board,me,ongoing=True,human=True)
    if not p or not h:return None,"no_legal_world"
    # Learned signal alone cannot override an old ballot. Require the human
    # evidence comparison to agree, then compare conditional plurality.
    eligible=[s for s in eligible if p[s]>=p[old] and h[s]>h[old]+.005]
    if not eligible:return None,"source_models_disagree"
    vals=robust_values(board,me)
    if old not in vals:return None,"no_plurality_model"
    gains={s:min(a-b for a,b in zip(vals[s],vals[old])) for s in eligible if s in vals}
    if not gains:return None,"no_value"
    target=max(gains,key=lambda s:(gains[s],-int(s[0])))
    return (target,"admitted") if gains[target]>.005 else (None,"reach_not_robust")

def speech(board,me,choices,old):
    if not enabled() or board is None or not board.no_black or not isinstance(old,str):return old
    if public_vote_intent(old,round_no=board.day) in choices:return old
    if not (set(choices)-set(board.current_heard)):return old
    # A generic paraphrase of a known proposal can amplify the wrong
    # target. Ask only about a distinct, explicitly sourced comparison.
    candidates=[o for o in board.observations if o.actor in choices
        and o.actor not in old and o.kind in ("intent_vote_mismatch","criterion_conflict","public_fact_conflict")]
    order={"public_fact_conflict":0,"criterion_conflict":1,"intent_vote_mismatch":2}
    for o in sorted(candidates,key=lambda x:(order[x.kind],-x.day,-x.event,x.actor)):
        if o.kind=="intent_vote_mismatch" and o.day==board.day-1:
            q=f"{o.actor}上一轮的明确票向与实票不同，请说明哪条新证据改变了判断。"
        elif o.kind=="criterion_conflict" and o.day==board.day and o.target in choices and o.target not in old:
            q=f"{o.actor}对相同的评价标准给出了不同结论，请说明这两次判断的具体差异。"
        elif o.kind=="public_fact_conflict" and o.day==board.day and o.detail=="n1_future_reason":
            q=f"{o.actor}所述首夜查验理由涉及后来白天发言，请核对时间顺序。"
        else:continue
        text=old.rstrip()+" "+q
        if len(text)<=210:return text
    return old
