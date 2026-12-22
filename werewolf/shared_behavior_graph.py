"""BAG: public behavior/argument graph. Pure bounded public observations.

Signals describe text and behavior, never authenticate a player's camp.
No private notices, current ballots, or postgame labels are used.
"""
from dataclasses import dataclass
from itertools import combinations
from collections import defaultdict,Counter
import re,unicodedata
from types import SimpleNamespace
from shared_strategy import SEATS,_settlement,_clean_speech
from shared_argument_graph import analyze as reports
from vote_utils import public_vote_intent

FEATURES=("unsupported_stance","absolute_lock","intent_vote_mismatch","echo_or_defer",
          "source_missing","criterion_conflict","specific_reason","tentative_alternative",
          "private_source_question","public_fact_conflict","named_behavior_reference","public_direction")
PAIR_FEATURES=("mutual_support","same_settled_vote","shared_intent")
_QUOTE=re.compile(r'[“”「」『』"‘’]')
_BLOCK=re.compile(r"内部分析|隐藏推理|系统提示|角色分配|不公开|API[_ -]?KEY",re.I)
_COND=re.compile(r"如果|假如|假设|倘若|若|即使|除非|万一|只要|否则|例如|比如|据说|转述|引用")
_OTHER=re.compile(r"(?:[1-6]号|他|她|对方|别人|有人)(?:刚才|此前|之前|曾经|明确|已经)?(?:说|表示|声称|自称|要求|建议|原话)")
_REVISE=re.compile(r"暂|倾向|可能|也许|大概|不确定|有反证|再决定|再判断|待核对")
_SELF_STANCE=re.compile(r"^(?:我|本人)(?:个人|目前|现在|今天|本轮|这轮|暂时|暂|更|最|比较|相对|明确|先|还是|仍然|仍|倾向){0,4}(怀疑|质疑|不信任|不相信|不认可|踩|支持|相信|认可|认同|站边|保护|保|不投|不出)([1-6]号)(?![0-9])")
_SUBJECT=re.compile(r"^(?:我(?:认为|觉得|判断|看)|目前|听下来)?\s*([1-6]号)(?:刚才|刚刚|之前|前面|今天|昨天|上一轮)?(?:的)?(?:发言|回应|表态|说法|逻辑|观点|分析|遗言)?(?:反而|相对|比较|较|很|太|过于|有点|明显|确实|就是|更|挺|十分|完全)?(不像狼|像好人|是好人|铁好|好人面大|值得信任|可靠|合理|清晰|有逻辑|稳|可信|像狼人|像狼|是狼人|是狼|铁狼|狼面大|有狼面|有嫌疑|值得怀疑|可疑|空洞|空泛|含糊|矛盾|双标|没逻辑|没有逻辑|划水|带节奏|回避|武断|保守)(?![0-9])")
_IDENTITY=re.compile(r"^(?:我(?:认为|觉得|判断|认定))?([1-6]号)(?:就是|一定是|肯定是|必然是|铁定是|绝对是|是)?(铁狼|铁好|狼人|狼|好人)(?:$|[,，])")
_ABS=re.compile(r"铁狼|铁好|一定是|肯定是|必然是|铁定是|绝对是|锁死|坐实")
_VAGUE=re.compile(r"感觉|直觉|状态|阳光|语气|气场|像好人|不像狼|看着|听着|印象|比较稳|很稳")
_REASON=re.compile(r"因为|理由(?:是)?|依据|根据|由于|原因|具体|比如|例如|指出")
_SPEC=re.compile(r"报验|查验|查杀|金水|银水|投票|实票|票型|站边|归票|投了|投给|说过|表示|回应|前后|同样|矛盾|没(?:有)?(?:发言|给出(?:具体)?理由|表态)|平安夜|出局|用药|轮次|首夜|昨晚")
_REVIEW=re.compile(r"([1-6]号)(?:刚才|刚刚|之前|此前|前面|今天|昨天|上一轮|一直|已经|首轮|第[1-4]轮)?(?:的|又|也|先|就|仍|还|直接|反而|只|几乎|都|没有|没|未|不|曾){0,4}(?:发言|回应|表态|说法|遗言|分析|判断|观点|逻辑|理由|说|提|强调|要求|点|保|打|投|票|报验|查验|查杀|跳|站边|归票|复述|跟票|带节奏|出局|救了)")
_CRIT=re.compile(r"^(?:我(?:认为|判断))?([1-6]号)(?:因为)?(站错边|无理由跟票|没有给出理由|发言前后矛盾|没有发言|不表态)(?:,?(?:所以|因此)|,)(?:我(?:认为|判断))?(?:是|像)?(好人|狼人|狼)$")
_INTENT=re.compile(r"^(?:我|本人)(?:今天|本轮|这轮|现在|最终)?(?:暂(?:时|先|定)?|优先|先|倾向|决定|准备|会|要|改)?(?:投票给|票投给|投给|投|出|票)([1-6]号)(?=$|[,，])")
_ECHO=re.compile(r"^(?:我|本人)(?:今天|这轮|本轮|现在|暂时)?(?:先|就|直接|会|准备|决定)?(?:跟票|跟(?:随)?[1-6]号(?:的票|投|出|归票)|听[1-6]号的|按[1-6]号的归票)")
_DEFER=re.compile(r"^(?:我|本人)(?:今天|这轮|本轮|现在|暂时|暂且)?(?:先)?(?:不投票|暂不投票|弃票|暂不定票|先不定票|先不投|不定票)(?=$|[,，])")
_LATE_DEFER=re.compile(r"^(?:我|本人)(?:目前|现在|今天|本轮|这轮|这边|自己|暂时|暂且|还是|仍然|仍|先|更倾向|准备|打算){0,4}(?:不急着定票|不急着投票|不打算投票|不想定票|不定票|不投票|暂不投|弃票|先听完|听完(?:大家|其他人)|等(?:大家|其他人|后面|所有人).{0,18}(?:发言|表态|说完))")
_CLAUSE_STANCE=re.compile(r"^(?:我|本人)")
_PRIV=re.compile(r"^(?:我|本人)(?:明确|确定)?知道(?:昨晚|首夜|昨夜)女巫(?:救了|救的就是)([1-6]号)")
_SAVE=re.compile(r"^(?:我|本人)(?:昨晚|首夜|昨夜)(?:用解药)?救了([1-6]号)")
_POS={"支持","相信","认可","认同","站边","保护","保","不投","不出","不像狼","像好人","是好人","铁好","好人面大","值得信任","可靠","合理","清晰","有逻辑","稳","可信"}
@dataclass(frozen=True)
class Observation:
    actor:str
    target:str
    day:int
    event:int
    kind:str
    detail:str
    source_events:tuple=()
@dataclass(frozen=True)
class Board:
    day:int
    alive:tuple
    heard:tuple
    flags:tuple
    observations:tuple
    pairs:tuple
    no_black:bool
    status:str
    directions:tuple=()
    current_heard:tuple=()
    def vector(self,s):
        return tuple(dict(self.flags).get(s,(0,)*len(FEATURES)))
    def pair_vector(self,a,b):
        return tuple(dict(self.pairs).get(tuple(sorted((a,b))),(0,)*len(PAIR_FEATURES)))
    def rubric(self,s):
        return sum(self.vector(s)[:4])
def _sentences(text,actor):
    if not _clean_speech(text) or len(text)>2400 or _BLOCK.search(text):return ()
    t=unicodedata.normalize("NFKC",text).strip()
    # Do not interpret unbalanced or embedded quotations. Only ignore
    # quote-containing complete sentences if their delimiters close there.
    if t.count('"')%2 or t.count("“")!=t.count("”") or t.count("「")!=t.count("」") or t.count("『")!=t.count("』") or t.count("‘")!=t.count("’"):
        return ()
    # Whole quoted utterance may span sentence boundaries: reject it.
    if _QUOTE.search(t):return ()
    t=re.sub(r"^"+re.escape(actor)+r"(?:发言)?[:：]\s*","",t,count=1)
    if re.match(r"^[1-6]号(?:发言)?[:：]",t):return ()
    # Do not divide at semicolons: conditional scope may span them.
    out=[]
    for raw in re.findall(r"[^。.!！?？\n]+[。.!！?？\n]?",t):
        if raw.endswith(("?","？")) or _COND.search(raw):continue
        c=raw.rstrip("。.!！\n").strip()
        if c:out.append(c)
    return tuple(out)
def _parse_sentence(c):
    # Only first-person or anchored named assessments; a reported opinion
    # is not the speaker's stance. Keep content as observations, not facts.
    if _OTHER.search(c[:30]) and not _SELF_STANCE.match(c):return None
    m=_SELF_STANCE.match(c)
    if m:return m[2],("support" if m[1] in _POS else "attack"),m.end()
    m=_IDENTITY.match(c)
    if m:return m[1],("support" if m[2] in ("铁好","好人") else "attack"),m.end()
    m=_SUBJECT.match(c)
    if m:
        if m[2] in ("不像狼","像好人","是好人","铁好","好人面大","值得信任","像狼人","像狼","是狼人","是狼","铁狼","狼面大","有狼面","有嫌疑","值得怀疑","可疑"):
            return m[1],("support" if m[2] in _POS else "attack"),m.end()
        return m[1],"assessment",m.end()
    return None
def analyze(journal,day,status="vote"):
    empty=lambda why:Board(day,(),(),(),(),(),True,why)
    if type(day) is not int or not 1<=day<=4 or status not in ("discuss","vote","skill","wolf_speech"):return empty("stage")
    ceiling=day-int(status in ("skill","wolf_speech"))
    if ceiling<1:return empty("no_public_day")
    from shared_public_kernel import prepare
    from shared_argument_graph import _analyze_prepared
    prepared=prepare(journal,day,status)
    if not prepared.valid:return empty("budget")
    events=prepared.events
    # Full census from host, not candidate count; stage-correct speech only.
    def settle(d,st):
        es=prepared.group(d,st)
        val={_settlement(e.status,e.name,e.text) for e in es}
        return (next(iter(val)),min(e.index for e in es)) if len(val)==1 and None not in val else (None,None)
    census={};closing={};opening={};living=set(SEATS)
    for d in range(1,ceiling+1):
        dead,op=settle(d,"night_info")
        if dead is None or not dead<=living:return empty("census")
        living-=dead;census[d]=frozenset(living);opening[d]=op
        if d<day:
            dead,cl=settle(d,"vote_result")
            if dead is None or not dead<=living:return empty("settlement")
            closing[d]=cl;living-=dead
    alive=tuple(sorted(living if ceiling<day else census[ceiling]))
    flags={s:set() for s in SEATS};observations=[];edges={};heard=defaultdict(dict);intents={};seen=set();standards=defaultdict(list);current={};saves=set()
    def mark(kind,s,t,d,i,detail,refs=()):
        if len(observations)>=128:return
        row=Observation(s,t,d,i,kind,detail,tuple(sorted(set(refs))))
        if row not in observations:observations.append(row)
        if kind in FEATURES:flags[s].add(kind)
    def pair(a,b,k):
        if a!=b:edges.setdefault(tuple(sorted((a,b))),set()).add(k)
    graph=_analyze_prepared(journal.seat,day,status,prepared)
    black_sources={a.actor for a in graph.accounts if a.active and not a.conflicts and any(r[1]=="狼人" for r in a.reports)}
    for q in graph.signals:
        if q.kind in ("false_ballot","night_fact_conflict","n1_future_reason"):
            mark("public_fact_conflict",q.actor,q.target,q.day,q.sources[-1],q.kind,q.sources)
        if q.kind=="circular":
            mark("unsupported_stance",q.actor,q.target,q.day,q.sources[-1],"同结论自证",q.sources)
    # Only parse a bounded set of actual live turns with delivery order.
    for e in events:
        s=e.name;d=e.round
        if e.status!="discuss" or s not in census[d] or e.index<=opening[d] or e.index>=closing.get(d,10**9):continue
        if e.index in prepared.delayed:continue
        if not _clean_speech(e.text) or (d,s,e.text) in seen:continue
        seen.add((d,s,e.text))
        prior={t:idx for t,idx in heard[d].items()}
        # A qualified or attributed proposition is still worth inspecting.
        # Store only controlled review references, not a hard stance or fact.
        # Quoted spans are removed, unbalanced quotes reject the review.
        raw=unicodedata.normalize("NFKC",e.text)
        if len(raw)<=2400 and not _BLOCK.search(raw) and raw.count('"')%2==0 and raw.count("“")==raw.count("”") and raw.count("「")==raw.count("」") and raw.count("『")==raw.count("』"):
            raw=re.sub(r'“[^”]*”|"[^"]*"|「[^」]*」|『[^』]*』|‘[^’]*’'," ",raw)
            for sentence0 in re.findall(r"[^。.!！?？\n]+",raw):
                for m in _REVIEW.finditer(sentence0):
                    t=m[1]
                    if t==s:continue
                    # Merely mentioning a player to ask for future speech
                    # is not a current behavioral reference.
                    before=sentence0[max(0,m.start()-12):m.start()]
                    if re.search(r"(?:请|希望|等待|等|先听|想听|建议|要求)$",before.strip()):continue
                    refs=tuple(heard[dd][t] for dd in range(1,d+1) if t in heard[dd])
                    if refs:
                        mark("named_behavior_reference",s,t,d,e.index,"提及已有公开发言者的行为；需核对原文",refs[-2:])
                    elif t in census[d]:
                        mark("review_reference",s,t,d,e.index,"提及未收到正文的玩家；不能推定造假")
        latest=[];firm=None;tentative=None;echo=False;defer=False;said_specific=False
        for sentence in _sentences(e.text,s):
            # A first-person vote after a comma is recognized only if the
            # whole sentence has no attribution or conditional scope.
            cs=[sentence]+[x.strip() for x in sentence.split(",")[1:] if x.strip().startswith(("我","本人")) and not _OTHER.search(sentence)]
            for c in cs:
                q=_INTENT.match(c)
                if q and q[1]!=s:
                    tentative=q[1]
                    firm=None if _REVISE.search(c) else q[1]
                if _ECHO.match(c):echo=True
                if _DEFER.match(c) or _LATE_DEFER.match(c):defer=True
                if _DEFER.match(c):firm=tentative=None
            stance_units=[sentence]
            if not _OTHER.search(sentence):
                parts=sentence.split(",")
                for i0,c0 in enumerate(parts[1:],1):
                    if _CLAUSE_STANCE.match(c0.strip()):
                        stance_units.append(",".join(parts[i0:]).strip())
            for stance_text in dict.fromkeys(stance_units):
                q=_parse_sentence(stance_text)
                if q and q[0]!=s:
                    t,k,end=q
                    tail=stance_text[end:]
                    # "X是狼吗" already excluded. Avoid negated/comparative
                    # endings and lists that do not specify one position.
                    if re.match(r"(?:不|未|没|也许|吗|的可能|嫌疑|或者|或是|但不一定)",tail):continue
                    concrete=bool(_SPEC.search(tail) and (_REASON.search(tail) or "," in tail or len(tail)>5))
                    vague=bool(_VAGUE.search(stance_text)) and not concrete
                    if concrete:quality="specific_claim";said_specific=True
                    elif _REASON.search(tail) and not vague:quality="reason_unverified"
                    else:quality="unexplained_or_vague"
                    latest.append((t,k,quality,e.index))
                    mark(k,s,t,d,e.index,quality,(prior[t],) if t in prior else ())
                    if quality=="specific_claim":mark("specific_reason",s,t,d,e.index,"给出具体但未验证的理由",(prior[t],) if t in prior else ())
                    # Missing receipt is a source question only when the actual
                    # text says it assessed that player's already spoken words.
                    if not any(t in heard[dd] for dd in range(1,d+1)) and re.search(re.escape(t)+r"(?:刚才|刚刚|之前|前面)?(?:的)?(?:发言|回应|表态|说法|分析)",stance_text) and t in census[d]:
                        mark("source_missing",s,t,d,e.index,"评价此前未收到的当前公开发言")
                    if k!="assessment" and _ABS.search(stance_text[:end]) and s not in black_sources and quality=="unexplained_or_vague":
                        mark("absolute_lock",s,t,d,e.index,"无具体依据的确定性身份锁定")
            q=_CRIT.fullmatch(sentence)
            if q and q[1]!=s:
                for t,side,i in standards[(s,q[2])]:
                    if t!=q[1] and (side=="好人")!=(q[3]=="好人"):
                        mark("criterion_conflict",s,q[1],d,e.index,q[2],(i,))
                standards[(s,q[2])].append((q[1],q[3],e.index))
            q=_PRIV.match(sentence)
            if q and q[1] not in saves and not re.search(r"我是(?:真)?女巫",e.text):
                mark("private_source_question",s,q[1],d,e.index,"自述夜间来源需解释，不代表泄露")
            q=_SAVE.match(sentence)
            if q:saves.add(q[1])
        if tentative is None and not defer and not _QUOTE.search(e.text) and not _BLOCK.search(e.text):
            p=public_vote_intent(e.text,round_no=d)
            if p in census[d]-{s}:tentative=p
        # Assess unsupported positions per same-target turn, not per keyword:
        # a later specific explanation cancels the vague earlier conclusion.
        for t,k,q,i in latest:
            if k!="assessment" and q=="unexplained_or_vague" and not any(tt==t and qq!="unexplained_or_vague" for tt,kk,qq,ii in latest):
                mark("unsupported_stance",s,t,d,i,"未识别到针对该结论的具体理由")
            if k!="assessment":current[d,s,t]=(k,i)
        if re.search(r"如果|假如|若|有反证",e.text) and re.search(r"重新|改判|改票|核对|另一|双边",e.text):
            mark("tentative_alternative",s,"",d,e.index,"公开可修正或备选解释")
        if echo and not said_specific and tentative:
            mark("echo_or_defer",s,tentative,d,e.index,"明确跟票且本句未给具体依据")
        if defer and not tentative and len(prior)>=max(2,len(census[d])-2):
            mark("echo_or_defer",s,"",d,e.index,"较晚明确不定票/弃票，需结合轮次")
        if tentative:
            mark("public_direction",s,tentative,d,e.index,"公开暂定票向，不是实票")
        intents[d,s]=(firm,tentative,e.index)
        heard[d][s]=e.index
    # Only past ballots after a complete unambiguous host settlement.
    # Explicitly revisable talk is not a firm commitment mismatch.
    for d in sorted(closing):
        votes=defaultdict(set);src={}
        for e in events:
            if e.status=="vote" and e.round==d and e.index<closing[d] and e.name in census[d] and e.text in census[d] and e.name!=e.text:
                votes[e.name].add(e.text);src[e.name]=e.index
        vv={s:next(iter(v)) for s,v in votes.items() if len(v)==1}
        # Pair comparisons need actual received ballots; full coverage is
        # not claimed when some host vote notices are absent.
        for s,t in vv.items():
            f,_,i=intents.get((d,s),(None,None,0))
            if f and f!=t:mark("intent_vote_mismatch",s,t,d,src[s],"明确旧票向与已结算实票不同",(i,))
        for a,b in combinations(sorted(vv),2):
            if vv[a]==vv[b]:pair(a,b,"same_settled_vote")
    for d in range(1,ceiling+1):
        for a,b in combinations(SEATS,2):
            if current.get((d,a,b),("",0))[0]==current.get((d,b,a),("",0))[0]=="support":pair(a,b,"mutual_support")
            aa=intents.get((d,a),(None,None,0))[1];bb=intents.get((d,b),(None,None,0))[1]
            if aa and aa==bb:pair(a,b,"shared_intent")
    return Board(day,alive,tuple(sorted(set().union(*(set(x) for x in heard.values())))),
        tuple((s,tuple(int(k in flags[s]) for k in FEATURES)) for s in SEATS),tuple(observations),
        tuple((p,tuple(int(k in v) for k in PAIR_FEATURES)) for p,v in sorted(edges.items())),
        graph.status=="ok" and not bool(black_sources),"ok" if graph.status=="ok" else "report_unavailable",
        tuple((s,t,i) for (d,s),(f,t,i) in sorted(intents.items()) if d==ceiling and s in alive and t in alive and t!=s),
        tuple(sorted(heard[ceiling])))

_LABELS={"unsupported_stance":"未识别到具体支持/反对依据","absolute_lock":"缺依据的确定性身份结论",
 "intent_vote_mismatch":"明确旧票向与已结算实票不同","echo_or_defer":"明确跟票或较晚不定票",
 "source_missing":"评价此前未收到的正文，需核对来源","criterion_conflict":"同一标准下的相反结论",
 "public_fact_conflict":"与已收到事实或时间因果冲突","private_source_question":"自述夜间信息来源需解释"}
_TASKS={"villager":"比较谁的依据、视角及票力更有问题，提出可修正的共同方向。",
 "seer":"真实查验优先；比较未验候选的发言和关系链，考虑后续查验价值。",
 "witch":"公开说法与本人合法技能事实分开；银水不认证阵营，综合药量、轮次和票型。",
 "wolf":"比较公开立场、潜在合作和票向，保持叙述可核对且不暴露私有事实。"}
def question(board,me,choices):
    if board.status!="ok":return ""
    legal=set(choices)
    candidates=[o for o in board.observations if o.actor in legal and o.actor!=me and o.kind in _LABELS]
    priority={"public_fact_conflict":0,"intent_vote_mismatch":1,"criterion_conflict":2,"source_missing":3,
              "absolute_lock":4,"unsupported_stance":5,"echo_or_defer":6,"private_source_question":7}
    if candidates:
        o=min(candidates,key=lambda x:(priority[x.kind],-x.day,-x.event,x.actor))
        if o.kind=="intent_vote_mismatch":
            return f"{o.actor}的旧轮明确票向与结算实票不同。请后续发言核对是否有新证据解释改票。"
        if o.kind=="source_missing":
            return f"{o.actor}评价了{o.target}的发言，但我此前未收到对应正文。请有信息的玩家核对来源，不先定身份。"
        if o.kind in ("unsupported_stance","absolute_lock") and o.target in SEATS:
            return f"{o.actor}对{o.target}给出了立场。请后续发言具体比较其依据是否成立，不因语气定身份。"
        if o.kind=="criterion_conflict":
            return f"{o.actor}的评价标准需要前后对照。请其他人比较两次判断的实际依据。"
    # A single prior proposal can be questioned even without a certified
    # flaw. It is not called a false statement or a wolf act.
    dirs=[(s,t,i) for s,t,i in board.directions if s in legal and t in legal]
    if dirs:
        s,t,i=max(dirs,key=lambda x:x[2])
        return f"{s}本轮公开票向是{t}。请后续玩家比较支持和反对这张票的具体依据，有新证据再定主票。"
    return ""

def context(board,role,me,max_chars=900):
    if board.status!="ok" or role not in _TASKS or not board.heard:return ""
    lines=["【共享行为与论证核对】",
        "四项狼面只作观察：理由不足、无依据锁定、旧票不一致、明确跟票/晚段躲票；不得因说话差、未发言或暂时观望判狼。"]
    suspects=[f"{s}:{board.rubric(s)}项" for s in board.alive if s!=me and board.rubric(s)>0]
    if suspects:lines.append("已识别提示（非身份分）："+"、".join(suspects))
    if board.no_black:lines.append("尚未识别有效查杀；用当前发言视角、理由、动机和已结算票比较，未知不是反证。")
    if board.directions:lines.append("本轮公开票向（非实票）："+"、".join(s+"→"+t for s,t,i in board.directions))
    rows=[]
    for o in sorted(board.observations,key=lambda x:(x.kind not in _LABELS,-x.day,-x.event)):
        if o.kind in _LABELS:
            rows.append(f"{o.actor}/R{o.day}/e{o.event}：{_LABELS[o.kind]}"+("，涉及"+o.target if o.target else "")+"。")
        elif o.kind=="named_behavior_reference":
            rows.append(f"{o.actor}/e{o.event}评价{o.target}，已有其公开正文可核对；评价尚未验证。")
    for (a,b),v in board.pairs:
        desc=[n for n,yes in zip(("明确互保","旧轮同票","公开同向票意"),v) if yes]
        if desc:rows.append(f"{a}与{b}："+"、".join(desc)+"；不能据此认定同阵营。")
    q=question(board,me,[s for s in board.alive if s!=me])
    tail=["核对具体前提和来源，判断证据是否支持结论；允许好人站错边、合理改票及狼人切割。"]
    if q:tail.append("可核对问题："+q)
    tail.append("【角色任务】"+_TASKS[role]+" 原有合法动作与输出格式优先。")
    for r in rows[:12]:
        if len("\n".join(lines+[r]+tail))<=max_chars:lines.append(r)
    out="\n".join(lines+tail)
    return out if len(out)<=max_chars else ""
