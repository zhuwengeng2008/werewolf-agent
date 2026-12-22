"""Research tactics: scoped public commitment and verified-team protection.

The original S2D module remains untouched. A public vote declaration is
not a ballot or proof of identity. This module never reads role labels.
"""
import os
import re
import unicodedata

from shared_strategy import SEATS
from seer.gcr_s2 import parse_statement, statements
from vote_utils import public_vote_intent

_CANCEL = re.compile(r"撤回|改口|口误|收回|纠正|更正|说错|不再|取消|放弃|不投|改投|改票给")
_CONTEXT = re.compile(r"假设|如果|假如|倘若|除非|只要|否则|前提是|据说|听说|举例|原话是|转述|引用|昨晚我投|昨天我投|上轮我投")
_PERSONAL = re.compile(r"^我(?:今天|本轮|这轮)?(?:暂时|暂先|先|现在|目前)?(?:把(?:我的)?票(?:投给|投向|给)|投给|投)([1-6]号)(?:[,，](?:这是(?:本轮的复核位|暂定票向|暂定意见)|请核对依据))?$")
_SENTENCE = re.compile(r"[^。！？.!?；;\n]+[。！？.!?；;\n]?")

def enabled():
    return os.getenv("SEER_GCR_TACTIC","off").strip().lower() =="a"

def scoped_intent(speaker,text):
    st=parse_statement(speaker,text)
    if speaker not in SEATS or not isinstance(text,str) or len(text)>2400:
        return None
    clean=unicodedata.normalize("NFKC",text)
    clean=re.sub(r"([一二三四五六])(?=号)",lambda m:str("一二三四五六".index(m.group(1))+1),clean)
    if _CANCEL.search(clean):
        return None
    # Full established parse is preferred. Only recover a narrow personal
    # commitment if the rest of the utterance is not a conditional/report.
    direct=st.intent if st.intent in SEATS and st.intent!=speaker else None
    if _CONTEXT.search(clean) or re.search(r'[“”「」『』"‘’]',clean):
        return direct
    recovered=set()
    other=set()
    for m in _SENTENCE.finditer(clean):
        raw=m.group().strip()
        if raw.endswith(("?","？")):
            continue
        sentence=raw.rstrip("。.!！；;").strip()
        x=_PERSONAL.fullmatch(sentence)
        if x:
            recovered.add(x.group(1))
        t=public_vote_intent(raw,round_no=1)
        if t in SEATS:
            other.add(t)
    all_targets=recovered|other|({direct} if direct else set())
    if len(all_targets)!=1 or (direct is None and len(recovered)!=1):
        return None
    target=next(iter(all_targets))
    return target if target!=speaker else None

def protect(council,journal,facts,scores,allowed,day,plan):
    if (not enabled() or day!=1 or council is None or journal is None
            or journal.role!="seer" or council.active or plan is not None
            or len(facts)!=1 or facts[0][1]!="好人"
            or set(council.board.alive)!=set(SEATS)
            or not scores or any(v!=0 for v in scores.values())):
        return None
    me,gold=council.board.me,facts[0][0]
    if me!=journal.seat or gold not in set(SEATS)-{me}:
        return None
    unknown=set(SEATS)-{me,gold}
    if set(scores)!=unknown or not unknown<=set(allowed) or set(council.board.heard)!=set(SEATS)-{me}:
        return None
    st=statements(journal.events,me)
    if st is None:
        return None
    by={s.speaker:s for s in st}
    latest={e.name:(i,e.text) for i,e in enumerate(journal.events)
            if e.status=="discuss" and e.round==1 and e.name in by}
    if set(latest)!=set(by) or by[gold].dependent:
        return None
    target=scoped_intent(gold,latest[gold][1])
    if target not in unknown or by[target].dependent:
        return None
    # An attack must already have been visible when gold stated a response.
    # Reciprocal tension alone, or an attack on the seer alone, is insufficient.
    if latest[target][0]>=latest[gold][0]:
        return None
    if scoped_intent(target,latest[target][1])!=gold:
        return None
    return target

