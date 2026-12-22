"""GCR-S2A research: bounded public evidence and gold-corroborated tie break.

Only seat-local day-one speech and existing authorized private facts.
Public opinions, even from gold, are not official checks. No extra model calls.
"""
from dataclasses import dataclass
import os
import re
import unicodedata
from public_evidence import _is_self_seer, _hide_quoted_reports
from vote_utils import public_vote_intent, public_vote_focus
from shared_strategy import SEATS

# Normalization is isolated; existing parsers retain their negation, quotation,
# uncertainty, prior-day, multiple-target and cancellation handling.
_SHORT_VOTE = re.compile(
    r"(^|[。！!；;，,\n])\s*(?:今天|本轮|这轮)\s*我\s*(?:的)?票\s*(?:给|投给|投)?\s*([1-6])(?:\s*号)?"
    r"(?=\s*(?:$|[。！!；;，,]))")
_SHORT_FOCUS = re.compile(
    r"(^|[。！!；;，,\n])\s*我(?:目前|现在|今天)?(?:最|更|比较|暂时)?怀疑\s*(?=[1-6]号)")
_RETRACTION = re.compile(r"撤回|改口|口误|收回|纠正|更正|说错|不再|取消|放弃")
_UNSAFE = re.compile(
    r"如果|假如|假设|倘若|若|万一|除非|即使|只要|否则|可能|也许|据说|听说|"
    r"例如|比如|昨晚|昨天|前天|上轮|上一轮|此前|转述|引用|原话是|"
    r"并非|不是|不认为|不觉得|不构成|不能据此|不等于|不算|不代表")
_SUBJECT = re.compile(r"^\s*(?:但|不过|而|另外|同时|相比之下|真正犹豫的是)?\s*([1-6]号)\s*[:：,，]?\s*(.+)$")
_REASON = re.compile(
    r"没(?:有)?(?:任何|具体|明确|可核对(?:的)?|可靠(?:的)?|充分(?:的)?|独立(?:的)?|硬)?(?:证据|依据|理由)|"
    r"无(?:明确|具体|可核对的)?(?:证据|依据|理由)|"
    r"不给(?:出)?(?:任何|具体|明确|可核对的|独立的)?(?:投票)?(?:依据|理由)|"
    r"没(?:有)?给(?:出)?(?:具体|明确)?(?:怀疑|投票|归票)(?:编号|对象|目标)|"
    r"逻辑太薄|前后(?:说法|发言)?(?:不一致|矛盾)")
_ACTION = re.compile(r"归票|归[1-6号我]|投票|投[1-6号我]|踩|硬归|逼(?:票|表态)|带节奏|抗推|锁(?:票|号)|点(?:名|人)")
_REPORT = re.compile(r"^(?:说|表示|称|声称|认为|提到|引用|转述|自称)\s*")
# Another seat can occur as the *object* of a directly named voting action,
# but not as a new subject whose criticism would be wrongly attributed.
_OBJECT = re.compile(r"(?:踩|归票|归|投票给|投给|投|打|推|怀疑|锁|点名|凭|拿)\s*([1-6]号)")
_OTHER_SUBJECT = re.compile(r"[1-6]号")
_MAX_TEXT=2400
_DEPENDENT = re.compile(
    r"(?:[1-6]号|他|她|对方)(?:已|已经|刚才|刚刚|先|也)?(?:表示|提出|建议|主张|明确)(?:要|先|集中)?投|"
    r"(?:同意|认同|赞同|跟随|跟票|跟着|照着|按)(?:[1-6]号|他|她|对方)(?:的)?(?:归票|票向|主张|建议|判断)?")
_CURRENT_ORDER = re.compile(r"(^|[。！!；;，,\n])\s*(?:今天|本轮|这轮)\s*我\s*(?=(?:会|要|先|准备|决定|暂先|倾向)?(?:投票给|投给|投|出)[1-6])")
_COLLECT_VOTE = re.compile(r"(^|[。！!；;，,\n])\s*(?:今天|本轮|这轮)\s*集中票给\s*([1-6]号)(?=\s*(?:$|[。！!；;，,]))")

@dataclass(frozen=True)
class Statement:
    speaker: str
    intent: str
    focus: str
    criticism: tuple  # (target, quote-masked sentence, reason-kind)
    dependent: bool = False

def enabled():
    return os.getenv("SEER_GCR_S2","off").strip().lower()=="on"

def parse_statement(speaker,text):
    if speaker not in SEATS or not isinstance(text,str) or len(text)>_MAX_TEXT:
        return Statement(speaker,None,None,())
    clean=unicodedata.normalize("NFKC",text)
    clean=re.sub(r"([一二三四五六])(?=号)",lambda m:str("一二三四五六".index(m.group(1))+1),clean)
    # Do not recover a stronger new intent when the whole text contains a
    # cancellation/withdrawal. Let the pre-existing parser own that case.
    intent=public_vote_intent(clean,round_no=1)
    focus=public_vote_focus(clean,round_no=1)
    if _RETRACTION.search(clean):
        return Statement(speaker,None,None,())
    normalized=_SHORT_VOTE.sub(lambda m:m.group(1)+"我今天投"+m.group(2)+"号",clean)
    normalized=_CURRENT_ORDER.sub(lambda m:m.group(1)+"我今天",normalized)
    normalized=_COLLECT_VOTE.sub(lambda m:m.group(1)+"今天建议投"+m.group(2),normalized)
    revised=public_vote_intent(normalized,round_no=1)
    if intent is None:
        intent=revised
    elif revised!=intent:
        intent=None
    if focus is None:
        focus=public_vote_focus(_SHORT_FOCUS.sub(lambda m:m.group(1)+"我重点怀疑",clean),round_no=1)
    if intent not in SEATS or intent==speaker:intent=None
    if focus not in SEATS or focus==speaker:focus=None
    # Segment full sentences, not commas, so condition/report scope cannot
    # be laundered by a comma. Ignore any interrogative sentence.
    masked=_hide_quoted_reports(clean)
    # Unclosed quote or unrecognized quote syntax: don't promote criticism.
    if re.search(r'[“”「」『』"‘’]',masked):
        return Statement(speaker,None,None,(),True)
    if re.match(r"^\s*"+re.escape(speaker)+r"\s*[:：]",masked):
        masked=re.sub(r"^\s*"+re.escape(speaker)+r"\s*[:：]\s*","",masked,count=1)
    records=[]
    primary={t for t in (intent,focus) if t is not None}
    attached=next(iter(primary)) if len(primary)==1 else None
    for part in re.finditer(r"[^。.!！?？；;\n]+[。.!！?？；;\n]?",masked):
        raw=part.group()
        if raw.endswith(("?","？")) or _UNSAFE.search(raw):
            continue
        m=_SUBJECT.fullmatch(raw.rstrip("。.!！；;\n"))
        if m:
            target,body=m.groups()
        elif attached and re.match(r"^\s*(?:我的理由(?:是|[:：])?|理由(?:是|[:：])?|依据(?:是|[:：])?)",raw):
            target,body=attached,raw.rstrip("。.!！；;\n")
            # A reason that names the focus as its subject is allowed only
            # after the explicit reason prefix. Other named subjects abstain.
            body=re.sub(r"^\s*(?:我的理由|理由|依据)(?:是|[:：])?\s*"+re.escape(target)+r"\s*","",body,count=1)
        else:
            continue
        if target==speaker or len(body)>135 or _REPORT.match(body):
            continue
        reason=_REASON.search(body)
        if not reason or not _ACTION.search(body):
            continue
        # Direct negation of an accusation or a separate named subject is
        # ambiguous; do not treat as a current criticism.
        if re.search(r"别(?:把|说|认为)|不要(?:把|说|认为)|没有(?:乱|强行)?(?:踩|投|归票|带节奏)|"
                     r"有(?:充分|具体|明确|可核对的)?(?:依据|证据|理由)|"
                     r"说得(?:对|合理)|认同|赞同",body):
            # '没有可核对依据' itself contains '有可核对依据'; remove
            # recognized negative reason spans before the positive check.
            scrubbed=_REASON.sub("",body)
            if re.search(r"别(?:把|说|认为)|不要(?:把|说|认为)|没有(?:乱|强行)?(?:踩|投|归票|带节奏)|"
                         r"有(?:充分|具体|明确|可核对的)?(?:依据|证据|理由)|说得(?:对|合理)|认同|赞同",scrubbed):
                continue
        without_objects=_OBJECT.sub("",body)
        if _OTHER_SUBJECT.search(without_objects):
            continue
        records.append((target,raw.strip(),"reasoned_public_criticism"))
    # Contradictory or multi-target reasoned criticisms are not promoted to
    # a unique primary target by this small experiment.
    targets={r[0] for r in records}
    criticism=tuple(records[:1]) if len(targets)==1 else ()
    return Statement(speaker,intent,focus,criticism,bool(_DEPENDENT.search(masked)))

def statements(events,me):
    latest={}
    for e in events:
        if e.status!="discuss" or e.round!=1 or e.name not in SEATS or e.name==me:
            continue
        if _is_self_seer(e.text,e.name,compact=True):
            return None
        latest[e.name]=e.text
    if set(latest)!=set(SEATS)-{me}:
        return None
    if any(not isinstance(t,str) or not t.strip() or len(t)>_MAX_TEXT for t in latest.values()):
        return None
    return tuple(parse_statement(s,latest[s]) for s in sorted(latest))

def decide(council,journal,facts,scores,allowed,day,plan=None):
    if (not enabled() or day!=1 or council is None or journal is None
            or journal.role!="seer" or council.active or plan is not None
            or len(facts)!=1 or facts[0][1]!="好人"
            or set(council.board.alive)!=set(SEATS)
            or not scores or any(v!=0 for v in scores.values())):
        return None,"ineligible",()
    me,gold=council.board.me,facts[0][0]
    if journal.seat!=me or gold==me or gold not in SEATS:
        return None,"invalid_gold",()
    unknown=set(SEATS)-{me,gold}
    if set(scores)!=unknown or not unknown<=set(allowed):
        return None,"choices_mismatch",()
    if set(council.board.heard)!=set(SEATS)-{me}:
        return None,"incomplete_census",()
    st=statements(journal.events,me)
    if st is None:
        return None,"incomplete_or_rival",()
    gold_st=next(s for s in st if s.speaker==gold)
    if gold_st.dependent:
        return None,"echoed_gold",st
    gold_crit={x[0] for x in gold_st.criticism}
    eligible=[]
    for t in sorted(unknown):
        target_st=next(s for s in st if s.speaker==t)
        if t not in gold_crit or target_st.intent not in {me,gold}:
            continue
        other=[s for s in st if s.speaker not in {gold,t} and not s.dependent]
        if any(s.intent==t or any(x[0]==t for x in s.criticism) for s in other):
            eligible.append(t)
    if len(eligible)!=1:
        return None,"no_grounded_independent_corroboration",st
    t=eligible[0]
    reason="grounded_gold_independent"
    if dict(council.board.reach()[0]).get(t)!=0:
        return None,"unreachable",st
    return t,reason,st
