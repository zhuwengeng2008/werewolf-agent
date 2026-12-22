"""Compare different-target seer accounts, without promoting testimony to fact.

A truthful account is a conditional hypothesis, not a role certificate. Reuse
our six-seat worlds. Do not infer hidden roles from votes, public role claims,
or the number of feasible worlds. All inputs are the current visible prefix.
"""
from dataclasses import dataclass
from typing import Optional

from shared_strategy import ALL_WORLDS, SEATS


@dataclass(frozen=True)
class Account:
    speaker: str
    reports: tuple  # (target, verdict, day first heard, source)
    worlds: int
    forced_wolves: tuple
    problems: tuple
    gold_vote: Optional[str]

    def describe(self):
        return self.speaker + "报验" + "、".join(t + "为" + v for t,v,_,_ in self.reports)


@dataclass(frozen=True)
class Comparison:
    accounts: tuple
    neither_worlds: int
    common_wolves: tuple
    refute: Optional[str]
    support: tuple
    prior_gold_votes: tuple
    opposed_targets: tuple
    intent_groups: tuple

    def context(self):
        parts=[]
        for a in self.accounts:
            if a.worlds:
                parts.append(a.describe()+"；假设其为真预且报验均真实，身份配置可行" +
                             ("，此条件下必为狼的存活候选："+"、".join(a.forced_wolves) if a.forced_wolves else "，无确定狼候选")+"。")
            else:
                parts.append(a.describe()+"；该套真实报验假设不相容："+"、".join(a.problems)+"。")
            if a.gold_vote:
                parts.append(f"{a.speaker}本轮公开提议投自己报的金水{a.gold_vote}，需解释，非身份铁证。")
        for s,t,d in self.prior_gold_votes:
            parts.append(f"第{d}轮已结算实票：{s}投自己此前报为好人的{t}，需解释。")
        if self.common_wolves:
            parts.append("若至少一位是真预且该套报验完整属实，共同狼候选："+"、".join(self.common_wolves)+"。")
        if self.opposed_targets:
            parts.append("另有同一对象相反报验："+"、".join(self.opposed_targets)+"。")
        parts.append("不同对象的报验本身不互斥；两套报验均不可信的可能性仍需保留。不能用可行配置数、报验先后、查杀或金水类型判真假。")
        if self.refute:
            parts.append(f"{self.refute}报验与本人确定平民身份矛盾；不能由此认证另一方，仍需结合独立证据。")
        return "".join(parts)

    def brief(self, me, preferred=None):
        a,b=self.accounts
        # The two accounts cover at most two checks each in the supported window.
        facts=f"我是{me}平民。{a.describe()}，{b.describe()}，均是未证实声明。"
        if self.refute:
            lead=f"{self.refute}的查杀与我的真实身份矛盾，但不能因此认定另一方是真预。"
            if preferred==self.refute:
                return facts+lead+f"若没有更强反证，我倾向投{preferred}，请好人集中核对这条报验。"
            return facts+lead+f"请{self.refute}解释，其他人按原话和票向判断，不因普通怀疑定狼。"
        impossible=[x for x in self.accounts if not x.worlds]
        if impossible:
            x=impossible[0]
            return facts+f"{x.speaker}的报验需解释：{'、'.join(x.problems)}。不能据此认证另一方。请核对验人时间和原话。"
        discrepancy=next((x for x in self.accounts if x.gold_vote),None)
        if discrepancy:
            return facts+f"{discrepancy.speaker}又提议投自己的金水{discrepancy.gold_vote}，请解释这个变化。另一方也须说明验人时间和依据，不能据此定狼。"
        if self.prior_gold_votes:
            s,t,d=self.prior_gold_votes[0]
            return facts+f"第{d}轮实票{s}投了此前报为好人的{t}，请解释。先核对这个矛盾和两边查验理由，再统一票向。"
        if self.common_wolves:
            return facts+"若至少一位是真预且报验属实，共同狼候选是"+"、".join(self.common_wolves)+"。请核对两套报验及候选人的回应，不能把条件结论当事实。"
        # Both may be lying. Not a contest of fluency or report type.
        lead = ("另有"+"、".join(self.opposed_targets)+"的相反报验需核对。" if self.opposed_targets
                else "验的是不同人，不能只凭金水或查杀判断真假。")
        if len(self.intent_groups)>=2:
            # Only explicit current declarations. No predicted votes, no
            # assertion that speakers in the same group belong to one faction.
            lead += "公开票向："+"；".join("、".join(speakers)+"主张投"+t for t,speakers in self.intent_groups[:2])+"。"
        text=facts+lead+"请两位解释验人时间和理由；查杀对象回应报验，其他人按依据集中票，不盲从。"
        return text if len(text)<=210 else facts+"请核对各自验人时间、理由和票向；不同对象的报验不能直接判真假。"


def compare(me, day, choices, claims, active_claimants, intents, ballots, alive=None):
    if (me not in SEATS or type(day) is not int or day not in (1,2)
            or len(active_claimants)!=2 or not set(active_claimants)<=set(choices)
            or me in choices or not set(choices)<=set(SEATS)):
        return None
    active=set(active_claimants)
    # A single report is counted once, regardless of how many times it was
    # repeated. Contradictory results are not silently replaced by the latest.
    reports={s:{} for s in active}
    for c in claims:
        s,t,v,d,source=(c.get(k) for k in ("speaker","target","verdict","round","source"))
        if (s not in active or t not in SEATS or t==s or v not in ("好人","狼人")
                or type(d) is not int or not 1<=d<=day or c.get("confidence")!="explicit" or not source):
            continue
        key=(t,v)
        old=reports[s].get(key)
        if old is None or d<old[0]:reports[s][key]=(d,source)
    if any(not r or len(r)>4 for r in reports.values()):return None
    # Leave same-target comparisons to R10. Same sets (even on day 2) are not
    # the different-target problem. A mixed case with a direct opposite check
    # is also handled by R10 when that narrower comparison can be made.
    target_sets=[{t for t,_ in reports[s]} for s in sorted(active)]
    if target_sets[0]==target_sets[1]:return None
    worlds=tuple(w for w in ALL_WORLDS if w[me]=="villager"
                 and (alive is None or 2*sum(w[s]=="wolf" for s in alive)<len(alive)))
    if not worlds:return None
    accounts=[];covered=set();false_self=[];prior=[]
    for s in sorted(active):
        rows=tuple((t,v,d,src) for (t,v),(d,src) in sorted(reports[s].items(),key=lambda x:(x[1][0],x[0])))
        problems=[]
        if any(t==me and v=="狼人" for t,v,_,_ in rows):
            problems.append("查杀与本人确定身份矛盾");false_self.append(s)
        if any(len({t for t,v,d,_ in rows if d<=n})>n for n in range(1,day+1)):
            problems.append("报告的不同验人对象超过已过夜数")
        if any(len({v for t2,v,_,_ in rows if t2==t})>1 for t,_,_,_ in rows):
            problems.append("对同一对象报验前后矛盾")
        matched=[] if problems else [(i,w) for i,w in enumerate(worlds) if w[s]=="seer" and all((w[t]=="wolf")== (v=="狼人") for t,v,_,_ in rows)]
        if not matched and not problems:problems.append("与六人角色数量或已确认存活状态不相容")
        covered.update(i for i,_ in matched)
        forced=tuple(t for t in sorted(choices) if matched and all(w[t]=="wolf" for _,w in matched))
        gold={t for t,v,_,_ in rows if v=="好人" and not any(t2==t and v2=="狼人" for t2,v2,_,_ in rows)}
        gold_vote=intents.get(s) if intents.get(s) in gold else None
        for d,voter,t in ballots:
            if voter==s and t in gold and any(t2==t and v=="好人" and heard<=d for t2,v,heard,_ in rows):
                prior.append((s,t,d))
        accounts.append(Account(s,rows,len(matched),forced,tuple(problems),gold_vote))
    # A common candidate requires TWO feasible truthful accounts, not only the
    # surviving one. Neither-true remains explicitly possible, never erased.
    common=tuple(sorted(set(accounts[0].forced_wolves)&set(accounts[1].forced_wolves)))
    refute=false_self[0] if len(false_self)==1 else None
    support=tuple(sorted(s for s,t in intents.items() if refute and t==refute and s in choices and s!=refute
                         and (s not in active or any(a.speaker==s and a.worlds for a in accounts))))
    left,right=accounts
    opposed=tuple(sorted({t for t,v,_,_ in left.reports
                          if any(t2==t and v2!=v for t2,v2,_,_ in right.reports)}))
    focus={a.speaker for a in accounts}|{t for a in accounts for t,v,_,_ in a.reports if v=="狼人"}
    groups={t:tuple(sorted(s for s,v in intents.items() if v==t and s in choices and s!=t))
            for t in focus & (set(choices)|{me})}
    groups=tuple(sorted(((t,ss) for t,ss in groups.items() if ss),key=lambda x:(-len(x[1]),x[0])))
    return Comparison(tuple(accounts),len(worlds)-len(covered),common,refute,support,tuple(sorted(set(prior))),opposed,groups)
