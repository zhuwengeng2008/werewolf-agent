"""Evidence-led first/two-day public coordination, not a popularity score.

All facts are seat-visible. Declarations are not ballots. Minimum changes is
an exact conditional reachability calculation, not a predicted turnout or
identity probability. No extra model calls, no persistent opponent profiles.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import re
from typing import Optional

from shared_strategy import SEATS, SeatJournal, _clean_speech
from vote_utils import public_vote_intent
from public_evidence import _hide_quoted_reports, _own_claim_context_is_unsafe

# Deliberately narrow: only a directly asserted past ballot, not intention,
# question, hypothetical, quotation, paraphrased reason, or future action.
_PAST_BALLOT = re.compile(
    r"^\s*([1-6]号)\s*(?:昨天|上轮|上一轮|第[一1]轮|第[一1]天)"
    r"\s*(?:实际|确实|明明|直接)?\s*投(?:票给|给|了)?\s*([1-6]号)"
    r"(?:了)?\s*(?:[,，](?:因此|所以|这说明|这一票).{0,90})?\s*$")
_UNSAFE = re.compile(r"如果|假如|假设|倘若|若|即使|万一|除非|可能|也许|大概|据说|听说|好像|记得|"
                     r"是否|吗|么|呢|(?:说|表示|声称|转述|引用)[：:]|\[他人引语\]")
# Reject attributed direct-speech frames with no reliable end boundary.
_FRAME = re.compile(r"(?:[1-6]号|他|她|别人|对方|有人|预言家|女巫)\s*(?:说|表示|声称|转述|引用)\s*[:：]")


@lru_cache(maxsize=256)
def minimum_changes(alive, me, intents):
    """For each own legal vote, min changes of *declared* preferences needed
    to uniquely eject its target. Unknown preferences may take any legal vote.
    Also min changes needed to avoid own elimination with some legal vote.
    Exact over at most 5**5 profiles. A tie is not a removal or a win.
    """
    choices=tuple(s for s in alive if s!=me)
    declared=dict(intents)
    result={s:len(intents)+1 for s in choices}
    safe=len(intents)+1
    options=[tuple(t for t in alive if t!=s) for s in choices]
    for profile in product(*options):
        cost=sum(t!=declared[s] for s,t in zip(choices,profile) if s in declared)
        if cost>=safe and all(cost>=v for v in result.values()):continue
        count=Counter(profile)
        for target in choices:
            if cost>=result[target] and cost>=safe:continue
            count[target]+=1
            top=max(count.values())
            leaders=tuple(s for s,n in count.items() if n==top)
            if leaders==(target,):result[target]=min(cost,result[target])
            if leaders!=(me,):safe=min(cost,safe)
            count[target]-=1
        if safe==0 and not any(result.values()):break
    return tuple(sorted(result.items())),safe


@dataclass(frozen=True)
class Board:
    me: str
    day: int
    alive: tuple
    intents: tuple
    heard: tuple
    corrections: tuple  # (speaker, claimed previous vote of me, actual vote)
    own_prior: Optional[str]
    refute: Optional[str]
    common: Optional[str]

    def supporters(self,target):
        return tuple(s for s,t in self.intents if t==target)

    def other_audience(self,target):
        """People neither target nor already declaring this preference.
        Uncommitted/unheard first, then opposing declarations; not a role label.
        """
        known=dict(self.intents)
        return tuple(sorted((s for s in self.alive if s not in (target,self.me)
                             and known.get(s)!=target), key=lambda s:(s in known,s in self.heard,s)))

    def reach(self):
        return minimum_changes(self.alive,self.me,self.intents)

    def context(self):
        groups=sorted({t for _,t in self.intents},key=lambda t:(-len(self.supporters(t)),t))
        text="明确票向（每席最新明确表态，不是实际投票）："+('；'.join('、'.join(self.supporters(t))+'→'+t for t in groups) or '暂无')+'。'
        unknown=[s for s in self.alive if s!=self.me and s not in dict(self.intents)]
        if unknown:text+='未有明确票向：'+'、'.join(unknown)+'。'
        if len(self.intents)>=2:
            minima,safe=self.reach()
            text+='若按正常非自投、最高票并列不出局，其他未定票取任意合法值；我投各目标且要其唯一最高票，至少须改变的现有公开票向数：'+'、'.join(f'{t}:{n}' for t,n in minima)+'。'
            if safe:text+=f'即使未定票有利，单靠我一票仍会被放逐；至少争取{safe}名已表态者改票。'
        for s,claimed,actual in self.corrections[:2]:
            text+=f'{s}称我上轮投{claimed}，已结算实票是{actual}；先纠正事实，不因此确定其身份。'
        if self.refute:
            text+=f'{self.refute}亲口查杀已知为平民的我，且有其他玩家明确主张投该报验者；可核对并争取集中投{self.refute}。'
        if self.common:
            text+=f'若至少一套报验完整属实，双方条件世界共同狼候选{self.common}，且已有明确票向支持；不是确认身份。'
        return text+'优先回答具体指控；若证据足够，给一个主票及改判条件，向尚未同意的人说明同一条证据。不要以多数代替身份依据。'

    def call(self,target):
        """A compact appeal based on actual declared support, not future votes."""
        supporters=self.supporters(target)
        if not supporters:return ''
        changes=dict(self.reach()[0]).get(target)
        msg=f'{"、".join(supporters)}已明确主张投{target}；若这些票向兑现并计我票，至少{len(supporters)+1}票。'
        if changes:msg+=f'要唯一最高票还至少需{changes}人改变现有票向。'
        audience=self.other_audience(target)
        if audience:msg+=f'请{"、".join(audience[:2])}先核对这个依据，再决定是否集中。'
        return msg

    def correction_speech(self):
        # Only directly respond to a player who both misstates our actual
        # prior vote and explicitly seeks our removal NOW.
        for speaker,claimed,actual in self.corrections:
            if speaker in self.supporters(self.me):
                audience=self.other_audience(self.me)
                tail=f'请{"、".join(audience[:2])}先核对这张实票，不要按错误票型决定放逐。' if audience else '请大家先核对实票，再比较怀疑依据。'
                return (f'我是{self.me}平民。{speaker}称我上轮投{claimed}，但第1轮已结算记录中我的票给了{actual}。'
                        f'请{speaker}按正确票型重新解释为什么怀疑我。'+tail+'说错票型不等于狼人，我会按新的具体证据定票。')
        return None

    def pressure_speech(self):
        attackers=self.supporters(self.me)
        # Keep R09's established 3/4-person crisis handling. This aid is for
        # the common first two days at five/six alive.
        if len(self.alive)<5 or len(attackers)<(1 if self.refute else 2):return None
        text=f'我是{self.me}平民。{"、".join(attackers)}已明确主张投我，这不是查验。'
        if self.own_prior:text+=f'上轮我实际投{self.own_prior}，可以核对。'
        if self.refute:
            text+=f'{self.refute}亲口报验我是狼人，与我的真实身份矛盾，但不能仅凭报验错误定阵营。若无更可靠反证，我倾向投{self.refute}。'+self.call(self.refute)
        else:
            audience=self.other_audience(self.me)
            text+=f'请{"、".join(attackers[:2])}说出哪条原话或哪张实票支持指控，不要把普通怀疑当查杀。'
            if audience:text+=f'请{"、".join(audience[:2])}独立比较证据，别因已有多人喊票就跟票。'
            if self.reach()[1]:text+='若现有票向不变，我单靠自己一票无法自救。'
            text+='有可靠反证我会改判，不因被踩就反踩。'
        return text if len(text)<=210 else None


def build(me,day,choices,settlements,speeches,ballots,evidence,claims):
    """Only a complete referee census licenses vote arithmetic.
    Recompute from latest visible speech per seat; never use broad push regex
    or same-round ballot deliveries. Missing/ambiguous intentions are unknown.
    """
    if me not in SEATS or type(day) is not int or day not in (1,2) or me in choices:return None
    if len(choices)!=len(set(choices)) or not set(choices)<=set(SEATS):return None
    journal=SeatJournal('villager',me,'')
    for rnd,status,name,text in settlements:
        journal.ingest(status,name,text,rnd)
    if any(e.round>day or e.round==day and e.status=='vote_result' for e in journal.events):return None
    alive=journal.alive(day,'vote')
    if not alive or not 3<=len(alive)<=6 or alive!=set(choices)|{me}:return None
    latest={s['speaker']:s['text'] for s in speeches if s.get('round')==day and s.get('speaker') in choices}
    intents=[]
    for s,text in sorted(latest.items()):
        t=public_vote_intent(text,round_no=day)
        if t in alive and t!=s:intents.append((s,t))
    intents=tuple(intents)
    # Individual settled votes are facts only when unique and received from
    # the host. Never reconstruct a missing prior vote from another player.
    own_prior=next((t for d,s,t in ballots if d==day-1 and s==me),None)
    if own_prior and day==2:
        prior_alive=journal.alive(day-1,'vote')
        if prior_alive is None or own_prior not in prior_alive-{me}:own_prior=None
    corrections=[]
    if own_prior and day==2:
        for s,text in sorted(latest.items()):
            if (not _clean_speech(text) or _FRAME.search(text)
                    or re.search(r"举例|例如|假设|假如|更正|说错|记错|口误|撤回|改口|改正|纠正|不对",text)):continue
            stated=set()
            for match in re.finditer(r'[^。！!？?\n]+[。！!？?\n]?',_hide_quoted_reports(text)):
                segment=match.group()
                if segment.endswith(('？','?')) or _UNSAFE.search(segment):continue
                segment=segment.rstrip('。！!\n')
                m=_PAST_BALLOT.fullmatch(segment)
                if m and m[1]==me and m[2]!=me:stated.add(m[2])
            if len(stated)==1 and own_prior not in stated:
                corrections.append((s,next(iter(stated)),own_prior))
    contradicted=set(evidence.get('contradictions',()))
    # Self contradiction is the ONLY new hard premise for an emergency
    # coordination vote. A supporter does not certify either person's role.
    false=set(evidence.get('self_false_claimants',())) & set(choices)
    refute=None
    if len(false)==1:
        candidate=next(iter(false))
        supported=[s for s,t in intents if t==candidate and s not in contradicted and s!=candidate]
        stronger=any(v>=2.75 for s,v in evidence.get('risk_scores',{}).items() if s!=candidate)
        explicit=any(c.get('speaker')==candidate and c.get('target')==me and c.get('verdict')=='狼人'
                     and c.get('confidence')=='explicit' and c.get('source') for c in claims)
        if explicit and supported and not stronger and any(t==me for _,t in intents):
            if dict(minimum_changes(tuple(sorted(alive)),me,intents)[0])[candidate]==0:refute=candidate
    common=None
    cmp=evidence.get('split_report')
    if cmp and len(cmp.common_wolves)==1:
        c=cmp.common_wolves[0]
        if c in choices and any(t==c for _,t in intents):common=c
    return Board(me,day,tuple(sorted(alive)),intents,tuple(sorted(s for s,t in latest.items() if _clean_speech(t))),tuple(sorted(set(corrections))),own_prior,refute,common)


def enrich(text,board,target=None):
    """Do not turn a conditional question or multi-target plan into a vote.
    Only augment an already sourced explicit anchor; never add a new premise.
    """
    if not text or not board or len(board.intents)<2:return text
    target=target or public_vote_intent(text,round_no=board.day)
    if target not in board.alive or target==board.me:return text
    call=board.call(target)
    updated=text+call
    if call and len(updated)<=210 and public_vote_intent(updated,round_no=board.day)==public_vote_intent(text,round_no=board.day):return updated
    return text
