"""SAG-R1: chronological public argument observations, not identity facts.

All roles share this public graph. No private receipt, actual role map,
current sealed vote or future event is an input. Only a separate optional
ranker may combine a seat's legal known facts with public soft evidence.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
import json,math,re,unicodedata
from shared_strategy import SEATS,ALL_WORLDS,_settlement,_clean_speech
from public_evidence import _is_self_seer,_is_seer_retraction,_hide_quoted_reports
from shared_report_ledger import explicit_checks,preference
from relationship_evidence import analyze as relations
from types import SimpleNamespace

FEATURES=("seer_claim","withdrawn","check_conflict","reactive_jump","counterblack",
          "earlier_black","false_ballot","unreceived_attribution","circular",
          "asymmetric","intent_ballot_change","night_fact_conflict")
_MAX=128
_UNSAFE=re.compile(r"内部分析|隐藏推理|不公开|系统提示|角色分配|API[_ -]?KEY",re.I)
_HEDGE=re.compile(r"如果|假如|假设|倘若|即使|除非|可能|也许|大概|猜测|我猜|据说|转述|例如|比如|[?？]")
_ATTR=re.compile(r"(?:^|[，,])([1-6]号)(?:刚才|之前|此前|已经|曾经|昨天|上一轮)?(?:明确)?(?:说过|说了|表示过|明确表示|声称过)[：:]?(.{2,160})$")
_CIRCLE=re.compile(r"(?:因为)?([1-6]号)(?:就是|是)(?:一只)?(?:狼|狼人)[，,](?:所以)(?:我(?:认为|判断))?\1(?:就是|是)(?:一只)?(?:狼|狼人)$")
_CIRCLE2=re.compile(r"([1-6]号)(?:就是|是)(?:一只)?(?:狼|狼人)[，,]因为\1(?:就是|是)(?:一只)?(?:狼|狼人)$")
_BALLOT=re.compile(r"(?:第([1-4一二三四])(?:天|轮|日)|昨天|上一轮|上轮)(?:我|本人)(?:实际|确实)?(?:投票给|投了|投给|投)([1-6]号)$")
_NIGHT_FACT=re.compile(r"^(?:昨晚|昨夜|首夜)(?:是|为)?(?:(平安夜|无人出局)|([1-6]号(?:[、，,][1-6]号)*)(?:被刀|被杀|出局|死亡)(?:了)?)(?:$|[，,])")
_EVAL_REFERENCE=re.compile(r"^([1-6]号)(?:刚才|刚刚|之前|前面)?(?:的)?(?:发言|回应|表态)(?:很|比较|相对|较|太|过于|十分)?(?:稳|清晰|保守|空洞|含糊|积极|矛盾|有逻辑|没逻辑|没有逻辑|站边明确)(?:$|[，,:：])")
_ASSESS=re.compile(r"^(?:目前|我觉得|我认为|我注意到|就目前|听下来)?\s*([1-6]号)(?:刚才|刚刚|此前|之前|前面|今天|昨天|上一轮)?(?:的)?(?:发言|回应|表态|遗言|说法|分析|判断)(.{2,150})$")
_ASSESS_VALUE=re.compile(r"稳|保守|空洞|含糊|矛盾|清晰|严谨|逻辑|理由|依据|带节奏|划水|明确|复述|回避|不一致|没信息|信息量|合理|武断|身份")
_REASON3=re.compile(r"^(?:我(?:目前|暂时|个人|现在)?(?:最|比较|更)?(?:怀疑|质疑|倾向投))([1-6]号)[：:](.{4,150})$")
_REASON4=re.compile(r"^([1-6]号)(?:的)?(?:发言|回应|表态)(.{3,100}?)[，,](?:因此|所以|这让我)(?:我)?(?:怀疑|质疑|倾向投)([1-6]号)$")
_ARGUMENT=re.compile(r"^(?:因为|依据|根据)(.{2,100}?)[，,](?:所以|因此)(.{2,100})$")
_ARGUMENT2=re.compile(r"^(.{2,100}?)[，,](?:因为|理由是)(.{2,100})$")
_CONCLUSION=re.compile(r"(?:我(?:认为|判断|倾向))?([1-6]号)(?:更像狼人|像狼|是狼人|是好人|值得怀疑|有狼面|有嫌疑)$|^我(?:怀疑|质疑)([1-6]号)$")
_N1_REASON=re.compile(r"(?:首夜|昨晚|第一晚|第一夜)?(?:验人|查验)?(?:理由|原因)\s*[:：]\s*([1-6]号)(?:今天|本轮|首轮|第一轮|刚才|白天|日间)(?:还|仍然|一直)?(?:没(?:有)?发言|未发言|发言(?:矛盾|空洞|含糊|有问题))[^。.!！?？;；\n]{0,85}(?:先验|所以(?:我)?(?:先)?验|因此(?:我)?(?:先)?验|决定(?:先)?验|先查验)")
_HYP_SELF=re.compile(r"(?:假如|假设|如果|倘若|设想)[^。！？.!?\n]{0,24}(?:我|本人)\s*(?:是|为|扮演|作为)")
_WITHDRAW=re.compile(r"^(?:我|本人)(?:现在|今天|刚才|之前)?(?:已经|决定)?(?:退水|撤回(?:之前|此前|刚才)?(?:的)?(?:预言家身份|预言家声明|报验)|不是(?:真)?预言家|不再声称(?:自己是)?预言家)(?:了)?$")
@dataclass(frozen=True)
class Signal:
    kind:str
    actor:str
    target:str
    day:int
    sources:tuple
@dataclass(frozen=True)
class Account:
    actor:str
    first:int
    day:int
    active:bool
    withdrawn:bool
    reports:tuple  # (target,side,day,event)
    conflicts:tuple
@dataclass(frozen=True)
class Argument:
    actor:str
    target:str
    event:int
    day:int
    premise:str
    conclusion:str
    status:str
@dataclass(frozen=True)
class Graph:
    accounts:tuple
    signals:tuple
    arguments:tuple
    heard:tuple
    status:str
    def vector(self,seat):
        a=next((a for a in self.accounts if a.actor==seat),None)
        return [int(a is not None),int(bool(a and a.withdrawn)),int(bool(a and a.conflicts))]+[
            int(any(x.kind==k and x.actor==seat for x in self.signals)) for k in FEATURES[3:]]
def _text(t):
    if not _clean_speech(t) or len(t)>2400 or _UNSAFE.search(t):return ""
    return unicodedata.normalize("NFKC",t).strip()
def _clauses(t):
    clean=_hide_quoted_reports(t)
    if re.search(r'[“”「」『』"‘’]|\[他人引语\]',clean) or _HYP_SELF.search(clean):return ()
    return tuple(x.strip() for x in re.split(r"[。.!！;；\n]",clean) if x.strip() and not _HEDGE.search(x))
def _withdraw(t):
    # Whole self-scoped explicit withdrawal. Do not count requests for
    # another player to withdraw or a hypothetical declaration.
    return any(_WITHDRAW.fullmatch(x) for x in _clauses(t))
def _past_vote(events,day,seat,at):
    if not 1<=day<=4:return None
    settlements={_settlement(e.status,e.name,e.text) for e in events
                 if e.round==day and e.status=="vote_result" and e.index<at}
    if len(settlements)!=1 or None in settlements:return None
    votes={e.text for e in events if e.round==day and e.status=="vote" and e.name==seat and e.index<at}
    if len(votes)==1:
        v=next(iter(votes))
        if v in SEATS and v!=seat:return v
    return None
def analyze(journal,day,status="vote"):
    if type(day) is not int or not 1<=day<=4 or status not in ("discuss","vote","skill","wolf_speech"):
        return Graph((),(),(),(),"unsupported")
    from shared_public_kernel import prepare
    return _analyze_prepared(journal.seat,day,status,prepare(journal,day,status))

def _analyze_prepared(seat,day,status,prepared):
    ceiling=day-1 if status in ("skill","wolf_speech") else day
    if not prepared.valid:return Graph((),(),(),(),"event_budget")
    events=prepared.events
    accounts={};signals={};arguments=[];heard=defaultdict(list);last={};seen=set()
    def sig(kind,actor,target,d,*ids):
        key=(kind,actor,target)
        signals.setdefault(key,Signal(kind,actor,target,d,tuple(sorted(set(ids)))))
    for e in events:
        if e.status!="discuss" or e.name not in SEATS:continue
        t=_text(e.text);s=e.name
        if not t:continue
        # A delayed old-day event remains part of history but is not used
        # as a new earlier claim after newer-day evidence has been delivered.
        if e.index in prepared.delayed:continue
        if (s,e.round,t) in seen:continue
        seen.add((s,e.round,t))
        clauses=_clauses(t)
        # A matching optional seat header is not part of the proposition.
        clauses=tuple(re.sub(r"^"+re.escape(s)+r"(?:发言)?[:：]\s*","",c,count=1) for c in clauses)
        if clauses:
            for c in clauses:
                # Only exact speaker assertions at the beginning of a clause.
                # "被刀" is ambiguous with rescue, so compare only complete
                # public death reports or explicitly peaceful nights.
                nf=_NIGHT_FACT.match(c)
                if nf and not re.search(r"被刀|被杀",nf.group(0)) and (not c.startswith("首夜") or e.round==1):
                    host=[x for x in prepared.group(e.round,"night_info") if x.index<e.index]
                    vals={_settlement(x.status,x.name,x.text) for x in host}
                    if len(vals)==1 and None not in vals:
                        actual=next(iter(vals))
                        claimed=frozenset() if nf[1] else frozenset(re.findall(r"[1-6]号",nf[2]))
                        if (not claimed and actual) or (claimed and not claimed <= actual):
                            sig("night_fact_conflict",s,"",e.round,host[-1].index,e.index)
                er=_EVAL_REFERENCE.match(c)
                if er and er[1]!=s and not heard.get(er[1]):
                    sig("unreceived_attribution",s,er[1],e.round,e.index)
                ar=_ASSESS.fullmatch(c)
                if ar and ar[1]!=s and _ASSESS_VALUE.search(ar[2]) and len(arguments)<24:
                    # A named evaluation is not an objective defect. Keep
                    # the original sentence and its source status for later
                    # semantic checking in the existing model invocation.
                    arguments.append(Argument(s,ar[1],e.index,e.round,c,"对"+ar[1]+"公开发言的评价",
                        "source_received" if heard.get(ar[1]) else "source_not_received"))
                if _CIRCLE.fullmatch(c) or _CIRCLE2.fullmatch(c):
                    sig("circular",s,re.search(r"[1-6]号",c).group(),e.round,e.index)
                a=_ATTR.search(c)
                if a and a[1]!=s and not heard.get(a[1]):
                    # Not a claim of a fabricated statement: a delivery can
                    # be missing. It is a concrete source-check question.
                    sig("unreceived_attribution",s,a[1],e.round,e.index)
                b=_BALLOT.fullmatch(c)
                if b:
                    d=(int(b[1]) if b[1].isascii() else "一二三四".index(b[1])+1) if b[1] else e.round-1
                    actual=_past_vote(events,d,s,e.index) if d<e.round else None
                    if actual and actual!=b[2]:sig("false_ballot",s,b[2],e.round,e.index)
                m3=_REASON3.fullmatch(c)
                m4=_REASON4.fullmatch(c)
                if m3 and m3[1]!=s and len(arguments)<24:
                    arguments.append(Argument(s,m3[1],e.index,e.round,m3[2],"怀疑"+m3[1],"needs_semantic_check"))
                elif m4 and m4[1]==m4[3] and m4[1]!=s and len(arguments)<24:
                    arguments.append(Argument(s,m4[1],e.index,e.round,m4[1]+"发言"+m4[2],"怀疑"+m4[3],"needs_semantic_check"))
                a=_ARGUMENT.fullmatch(c);b=_ARGUMENT2.fullmatch(c)
                if a or b:
                    premise,conclusion=(a[1],a[2]) if a else (b[2],b[1])
                    cm=_CONCLUSION.fullmatch(conclusion.strip())
                    if cm and (cm[1] or cm[2])!=s and len(arguments)<24:
                        arguments.append(Argument(s,cm[1] or cm[2],e.index,e.round,premise,conclusion,
                            "circular" if _CIRCLE.fullmatch(c) or _CIRCLE2.fullmatch(c) else "needs_semantic_check"))
        # Role identity and checks are sourced to this exact delivered turn.
        declared=bool(clauses and _is_self_seer(t,s,compact=True) and not _HYP_SELF.search(t))
        prev=accounts.get(s)
        if prev and _withdraw(t):
            prev["active"]=False;prev["withdrawn"]=True
            sig("withdrawn",s,"",e.round,prev["first"],e.index)
        elif declared:
            if prev is None:
                prev=dict(first=e.index,day=e.round,active=True,withdrawn=False,reports=[])
                accounts[s]=prev
                # Same-day earlier black report, before this first jump.
                for a,q in accounts.items():
                    if a==s or not q["active"]:continue
                    for target,side,d,i in q["reports"]:
                        if target==s and side=="狼人" and d==e.round and i<e.index:
                            sig("reactive_jump",s,a,e.round,i,e.index)
            else:prev["active"]=True
        if prev and prev["active"] and not _withdraw(t):
            checks=explicit_checks(s,t,e.round,previous=True)
            if e.round==1 and declared and checks:
                # A completed N1 check cannot have been motivated by D1
                # public speech. Use only an unquoted, explicit causal claim.
                clean=_hide_quoted_reports(t)
                if not re.search(r'[“”「」『』"‘’]|\[他人引语\]',clean) and not _HYP_SELF.search(clean):
                    for m in _N1_REASON.finditer(clean):
                        if not _HEDGE.search(m.group()) and any(x[0]==m[1] for x in checks):
                            sig("n1_future_reason",s,m[1],e.round,e.index)
            for target,side,_ in checks:
                if target==s:continue
                if not any(r[:2]==(target,side) for r in prev["reports"]):
                    prev["reports"].append((target,side,e.round,e.index))
                if side=="狼人":
                    for a,q in accounts.items():
                        if a!=s and target==a and q["active"]:
                            for target2,side2,d,i in q["reports"]:
                                if target2==s and side2=="狼人" and d==e.round and i<e.index:
                                    if any(x.kind=="reactive_jump" and x.actor==s and x.target==a for x in signals.values()):
                                        sig("counterblack",s,a,e.round,i,prev["first"],e.index)
                                        sig("earlier_black",a,s,e.round,i,e.index)
        heard[s].append(e.index)
    # Reuse the existing provenance-preserving relationship grammar for
    # independently observed standards / ballot changes, not its role scores.
    rr=relations(SimpleNamespace(seat=seat,events=events),ceiling) if ceiling>=1 else None
    if rr:
        atom={a.id:a for a in rr.atoms}
        for r in rr.relations:
            k={"criterion_asymmetry":"asymmetric","intent_ballot_change":"intent_ballot_change"}.get(r.kind)
            if k and r.actors:
                ids=[atom[a].source for a in r.sources if a in atom]
                if ids:sig(k,r.actors[0],r.target,r.day,*ids)
    rows=[]
    for a,q in sorted(accounts.items()):
        rp=tuple(q["reports"]);conf=[]
        if any(len({r[1] for r in rp if r[0]==target})>1 for target in SEATS):conf.append("opposite_checks")
        if any(len({r[0] for r in rp if r[2]<=d})>d for d in range(1,ceiling+1)):conf.append("check_capacity")
        rows.append(Account(a,q["first"],q["day"],q["active"],q["withdrawn"],rp,tuple(conf)))
    return Graph(tuple(rows),tuple(signals.values()),tuple(arguments),tuple(sorted(heard)),"ok")

_NAMES={"n1_future_reason":"首夜验人理由依赖随后白天发言，需核对时间因果","night_fact_conflict":"对公开夜间结果的明确陈述与主持人公告不符","withdrawn":"自我撤回过预言家声明","reactive_jump":"被前置查杀后首次自称预言家",
 "counterblack":"被先报查杀后首次起跳并反查杀该来源","earlier_black":"先报查杀，后来被该目标反查杀",
 "false_ballot":"自述旧票与已收到结算实票不符","unreceived_attribution":"引用此前未收到正文的玩家说法，需核对",
 "circular":"同一身份结论被当作自己的证明","asymmetric":"同一评价标准下对不同人有相反结论",
 "intent_ballot_change":"旧轮公开票向与最终实票不同"}
_TASK={
 "villager":"从可核对前提出发找狼；有多个报验则比较各自时序和可信度，未报验也能分析。选可合作且证据支持的目标。",
 "seer":"保护本人真实查验；比较外置位说法和反证，选择信息价值高的查验与清楚的归票理由。",
 "witch":"公开逻辑与自己真实刀口、药量分别核对；不要把银水认证为好人或因说话差就毒人。",
 "wolf":"用可公开核对的事实组织连贯立场；比较他人观点和可能响应，避免虚构引用及暴露私有信息。"}
def context(graph,role,max_chars=840):
    if graph.status!="ok" or role not in _TASK or not graph.heard:return ""
    head=["【共享公开论证核对】",
          "身份声明仅是声明；本局唯一真预言家，但退水、反查杀、站错边都不是独立身份铁证。"]
    if graph.accounts:
        parts=[]
        for a in graph.accounts:
            q="已撤回" if not a.active else "仍声称"
            if a.withdrawn and a.active:q="撤回后再声称"
            if a.conflicts:q+="且报验需核对"
            r="、".join(f"R{d}e{i}:{t}={v}" for t,v,d,i in a.reports[:3])
            parts.append(f"{a.actor}(R{a.day}e{a.first},{q})"+(":"+r if r else ""))
        head.append("各报验来源："+"；".join(parts))
    else:head.append("暂无已识别预言家声明，继续检查当前发言的具体前提。")
    priority={"n1_future_reason":0,"night_fact_conflict":0,"false_ballot":0,"counterblack":1,"withdrawn":2,"reactive_jump":3,"circular":4,"asymmetric":5,"unreceived_attribution":6,"intent_ballot_change":7,"earlier_black":8}
    lines=[]
    for x in sorted(graph.signals,key=lambda x:(priority.get(x.kind,99),-x.day,x.actor)):
        if x.kind in _NAMES:
            lines.append(f"{x.actor}：{_NAMES[x.kind]}"+(f"（涉及{x.target}）" if x.target else "")+"；事件"+"/".join("e"+str(i) for i in x.sources))
    # Render only controlled provenance and labels. Premise text is retained
    # offline but never copied as instructions into this new context.
    for a in graph.arguments[:4]:
        detail={"source_received":"评价了该玩家发言，已有其公开正文可核对",
                "source_not_received":"评价该玩家发言，但此前未收到其正文",
                "circular":"出现同结论自证",
                "needs_semantic_check":"给出理由与结论，需核对推导"}.get(a.status,"需核对")
        lines.append(f"{a.actor}/R{a.day}/e{a.event}针对{a.target}：{detail}；此观察不判身份。")
    tail=["逐条看信息来源、推导是否成立、是否存在合理改判或狼方切割等反解释。没有识别到漏洞不等于可信；表达质量不认证阵营。",
          "【角色任务】"+_TASK[role]+" 原有合法动作与输出格式优先。"]
    result=head+tail
    if len("\n".join(result))>max_chars:head=head[:2];result=head+tail
    for line in lines:
        if len("\n".join(head+[line]+tail))<=max_chars:head.append(line)
    result="\n".join(head+tail)
    return result if len(result)<=max_chars else ""
