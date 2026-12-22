"""Shared cross-round public evidence, not a hidden-role classifier.

Inputs are one seat's own delivered public speeches and host notices.
This layer is role-neutral: role adapters choose a faction objective.
A player's death, report, or stated preference is not a role certificate.
"""
from dataclasses import dataclass
from collections import defaultdict
import hashlib,re
from shared_strategy import SEATS,SeatJournal,_settlement,_clean_speech
from public_evidence import (_is_self_seer,_is_seer_retraction,_extract_seer_claims,
                            _hide_quoted_reports,_own_check_context_is_unsafe)
from vote_utils import public_vote_intent
from villager.coordination import minimum_changes

_PAST=r"(?:昨晚|昨夜|首晚|首夜|第一晚|第一夜|第[1-4一二三四](?:晚|夜))"
_SHORT=re.compile(r"(?:(?:我|本人)\s*)?"+_PAST+r"\s*(?:我)?(?:查验|验|查)(?:了|过)?\s*([1-6]号)\s*[,，:]?\s*(?:(?:结果|身份)\s*(?:是|为|:)?\s*)?(?:是|为)?\s*(好人|狼人|查杀|金水)$")
_OWN_RESULT=re.compile(r"(?:我|本人)(?:已)?验过的(狼人|好人)是([1-6]号)$")
_MULTI=re.compile(r"(?:我|本人)?已(?:查验|验)([1-6]号(?:、[1-6]号){1,3})(?:均|都|全部)(?:是|为)(好人|狼人)$")
_UNSAFE=re.compile(r"如果|假如|假设|倘若|设想|例如|比如|可能|也许|大概|推测|猜测|怀疑|打算|计划|准备|明晚|今夜|没有|从未|未验|并非|否认|转述|引用|\[他人引语\]")
_RETRACT=re.compile(r"撤回|改口|口误|收回|更正|纠正|说错|不再|取消|放弃|不投|改投|改票")
_ECHO=re.compile(r"(?:跟票|跟随|跟着|听从|按照|认同|同意|赞同|支持)(?:[1-6]号|他|她|对方)|(?:[1-6]号)(?:刚才|已经|已)?(?:提议|提出|主张|表示|建议)(?:先)?(?:投|出)")
_TENTATIVE=re.compile(r"^(?:(?:我|本人)(?:今天|本轮|这轮|目前|现在)?(?:暂时|暂先|先)?(?:倾向|打算|准备)?(?:今天|本轮|这轮)?(?:先|优先)?(?:投|出)(?:票给|给|掉)?|(?:暂定主票|暂定票向|主票|今天主票)\s*[:：]?\s*(?:投|出)?)\s*([1-6]号)$")
_QUOTE=re.compile(r'[“”「」『』"‘’]')
_ROLE_PREFIX=re.compile(r"^(?:我|本人)(?:是|为)(?:[1-6]号\s*[,，]?\s*)?(?:真)?预言家\s*[,，:]")
def _side(v):return "狼人" if v in ("狼人","查杀") else "好人"
def explicit_checks(speaker,text,day,previous=False):
    if speaker not in SEATS or not _clean_speech(text) or len(text)>2400 or _is_seer_retraction(text):
        return ()
    clean=_hide_quoted_reports(text)
    if _QUOTE.search(clean) or re.search(r"内部分析|不公开|隐藏推理|系统提示|角色分配",clean):
        return ()
    # A hypothetical identity can govern multiple following sentences.
    # Never recover a check in that utterance, even from a prior claimant.
    if re.search(r"(?:假如|假设|如果|倘若|设想)[^。！？.!?\n]{0,24}(?:我|本人)\s*(?:是|为|扮演|作为)",clean):
        return ()
    # Preserve question punctuation. The legacy parser does not promise to
    # distinguish every question; this new ledger declines the entire
    # report-bearing utterance if a check is posed as a question.
    for sent in re.findall(r"[^。.!！?？;；\n]+[。.!！?？;；\n]?",clean):
        if sent.endswith(("?","？")) and re.search(r"查验|验过|验出|验|查杀|金水",sent):
            return ()
    # Explicitly numbered nights cannot be later than the delivered day.
    if type(day) is not int or not 1<=day<=4:
        return ()
    for m in re.finditer(r"第\s*([0-9]+|[一二三四五六七八九十])\s*(?:晚|夜)\s*(?:我|本人)?\s*(?:查验|验|查)",clean):
        token=m[1]
        n=int(token) if token.isascii() else "一二三四五六七八九十".index(token)+1
        if not 1<=n<=day:
            return ()
    current=_is_self_seer(text,speaker,compact=True)
    if not (current or previous):return ()
    rows={(c["target"],c["verdict"]):c["source"] for c in _extract_seer_claims(speaker,text,day,previously_claimed=previous,compact=True)
          if c.get("source") and c.get("confidence")=="explicit"}
    source=hashlib.sha256((str(day)+"|"+speaker+"|"+text).encode()).hexdigest()[:12]
    # New forms must be a complete past-result clause, with a current
    # explicit self declaration. No free role-word matching.
    if current:
        for raw in re.split(r"[。.!！?？;；\n]",clean):
            seg=raw.strip()
            if not seg or _UNSAFE.search(seg):continue
            header=re.match(r"^([1-6]号)(?:发言)?\s*[:：]\s*",seg)
            if header:
                if header[1]!=speaker:continue
                seg=seg[header.end():]
            seg=_ROLE_PREFIX.sub("",seg,count=1).strip()
            # A completed explicit report may be followed by a bounded
            # action request, not another alternative or identity opinion.
            report=seg
            suffix=re.fullmatch(r"(.+?)[,，]\s*(?:先出他|先投他|请(?:好人|大家)?(?:先)?(?:投|出)[1-6]号)",seg)
            if suffix:report=suffix[1]
            m=_SHORT.fullmatch(report)
            more=_OWN_RESULT.fullmatch(report)
            multi=_MULTI.fullmatch(report)
            extra=[]
            if m:extra=[(m[1],_side(m[2]))]
            elif more:extra=[(more[2],more[1])]
            elif multi and len(set(multi[1].split("、")))==len(multi[1].split("、")):
                extra=[(t,multi[2]) for t in multi[1].split("、")]
            for t,v in extra:
                if t!=speaker and t in SEATS:rows.setdefault((t,v),source)
    return tuple((t,v,source) for (t,v),source in sorted(rows.items()))

def preference(speaker,text,day):
    if not _clean_speech(text) or len(text)>2400 or _RETRACT.search(text):
        return None
    clean=_hide_quoted_reports(text)
    if _QUOTE.search(clean) or re.search(r"内部分析|不公开|隐藏推理|系统提示",clean):return None
    if re.search(r"(?:假如|假设|如果|倘若|设想)[^。！？.!?\n]{0,24}(?:我|本人)\s*(?:是|为|扮演|作为)",clean):return None
    old=public_vote_intent(text,round_no=day)
    found={old} if old in SEATS else set()
    # Explicit revisable main preference only. Accept the first clause of
    # a sentence with an explicit "除非...否则" revision caveat only when
    # there is no other candidate preference in that sentence.
    for raw in re.findall(r"[^。.!！?？\n]+[。.!！?？\n]?",clean):
        if raw.endswith(("?","？")):continue
        seg=raw.rstrip("。.!！\n").strip()
        clauses=re.split(r"[,，;；]",seg)
        for i,c in enumerate(clauses):
            c=c.strip()
            if _UNSAFE.search(c) or _own_check_context_is_unsafe(seg,seg.find(c)):continue
            if i and re.search(r"说|表示|声称|假设|如果|举例|引用|转述",",".join(clauses[:i])):continue
            m=_TENTATIVE.fullmatch(c)
            if m:found.add(m[1])
            # Continue only a clearly first-person prior-ballot subject.
            if i and re.fullmatch(r"我(?:昨天|上一轮|上轮)(?:也|实际)?(?:投|投票给)[1-6]号?",clauses[i-1].strip()):
                now=re.fullmatch(r"今天(?:暂时)?(?:倾向|准备)?(?:先|优先)?(?:投|出)[1-6]号",c)
                if now:found.add(c[-2:])
    if len(found)!=1:return None
    t=next(iter(found))
    return t if t!=speaker else None

def independent(text):
    if not _clean_speech(text):return False
    clean=_hide_quoted_reports(text)
    for m in _ECHO.finditer(clean):
        preceding=re.split(r"[。.!！?？;；\n]",clean[:m.start()])[-1]
        # Narrow past own-ballot explanation; never use this as a ballot
        # receipt. All other explicit dependence remains a veto.
        if re.fullmatch(r"\s*我(?:昨天|上轮|上一轮)(?:是|也|曾经|当时)?\s*",preceding):
            continue
        return False
    return True

@dataclass(frozen=True)
class Report:
    speaker:str
    target:str
    side:str
    day:int
    source:str

@dataclass(frozen=True)
class Account:
    speaker:str
    reports:tuple
    problems:tuple

@dataclass(frozen=True)
class Ledger:
    me:str
    day:int
    alive:tuple
    accounts:tuple
    intents:tuple
    independent:tuple
    heard:tuple
    ballots:tuple
    prior_alive:tuple
    prior_exile:tuple
    def support(self,t,independent_only=True):
        return tuple(s for s,v in self.intents if v==t and (not independent_only or s in self.independent))
    def reach(self,t):
        return dict(minimum_changes(self.alive,self.me,self.intents)[0]).get(t,99)

def build(me,day,choices,settlements,speeches,closed):
    if me not in SEATS or type(day) is not int or not 1<=day<=4 or me in choices or len(set(choices))!=len(choices):
        return None
    j=SeatJournal("villager",me,"") # role is immaterial to public census
    for d,st,n,tx in settlements:
        if type(d) is not int or d>day or (d==day and st=="vote_result"):return None
        j.ingest(st,n,tx,d)
    alive=j.alive(day,"vote")
    if alive is None or alive!=set(choices)|{me} or len(alive)<3:return None
    active=set();withdrawn=set();reports=defaultdict(dict);latest={}
    for s in speeches:
        name,d,text=s.get("speaker"),s.get("round"),s.get("text")
        if type(d) is not int or d>day:return None
        if name not in SEATS or not _clean_speech(text):continue
        if d==day and name in alive-{me}:latest[name]=text
        if _is_seer_retraction(text):
            active.discard(name);withdrawn.add(name);continue
        if _is_self_seer(text,name,compact=True):active.add(name)
        if name not in active:continue
        for t,v,src in explicit_checks(name,text,d,previous=True):
            reports[name].setdefault((t,v),Report(name,t,v,d,src))
    accounts=[]
    for name in sorted(active|withdrawn|set(reports)):
        rows=tuple(sorted(reports[name].values(),key=lambda r:(r.day,r.target,r.side)))
        problems=[]
        if name in withdrawn:problems.append("withdrawn")
        if any(len({r.target for r in rows if r.day<=n})>n for n in range(1,day+1)):problems.append("check_capacity")
        if any(len({r.side for r in rows if r.target==t})>1 for t in SEATS):problems.append("contradictory_check")
        accounts.append(Account(name,rows,tuple(problems)))
    votes=[]
    for b in closed:
        d,s,t=b.get("round"),b.get("voter"),b.get("target")
        if type(d) is not int or not 1<=d<day:continue
        past=j.alive(d,"vote")
        if past and s in past and t in past-{s}:votes.append((d,s,t))
    previous=j.alive(day-1,"vote") if day>1 else None
    exiles={_settlement(st,n,tx) for d,st,n,tx in settlements if d==day-1 and st=="vote_result"}
    ex=next(iter(exiles)) if len(exiles)==1 and None not in exiles else None
    intents=tuple((s,t) for s,tx in sorted(latest.items()) if (t:=preference(s,tx,day)) in alive-{s})
    return Ledger(me,day,tuple(sorted(alive)),tuple(accounts),intents,
        tuple(sorted(s for s,t in latest.items() if independent(t))),
        tuple(sorted(latest)),tuple(sorted(set(votes))),tuple(sorted(previous or ())),tuple(sorted(ex or ())))
