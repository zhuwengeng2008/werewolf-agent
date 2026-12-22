"""Seat-visible comparison of two directly conflicting seer reports.

Neither testimony authenticates a role. This narrow day 1/2 aid deliberately
abstains when claims are ambiguous, withdrawn, or not about the same person.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ReportDuel:
    target: str
    wolf_reporter: str
    good_reporter: str
    sources: tuple

    def brief(self, me, preferred=None):
        a,b,t=self.wolf_reporter,self.good_reporter,self.target
        facts=f"{a}报验{t}为狼人，{b}报验{t}为好人，两条相反的报验均未证实。"
        if t==me:
            return (f"我是{me}平民。"+facts+f"{a}的查杀与我的真实身份矛盾，但这不证明{b}一定是真预言家。"
                    f"请{a}解释这一条查验，请{b}说明验人时间和理由。" +
                    (f"若没有更强反证，我倾向投{a}，请好人集中核对这一条假报验。" if preferred==a else
                     f"请好人优先核对{a}的报验，不因普通站错边互相定狼。"))
        return (f"我是{me}平民。"+facts+f"若相信{a}的报验，{t}是狼；若相信{b}的报验，{t}是好人。"
                f"请两位分别说明验人时间、理由及对方哪条说法有问题，{t}请回应查杀。"
                "好人先比较这组具体矛盾，避免分散票力；有更可靠证据再定共同票向。")


def compare(me, day, choices, claims, active_claimants, contradictions):
    if type(day) is not int or day not in (1,2) or len(active_claimants)!=2 or not me:
        return None
    active=set(active_claimants)
    if not active <= set(choices):
        return None
    explicit={}
    for c in claims:
        if (c.get('speaker') not in active or c.get('confidence')!='explicit'
                or type(c.get('round')) is not int or not 1<=c['round']<=day
                or c.get('verdict') not in ('好人','狼人') or not c.get('source')):
            continue
        explicit.setdefault((c['speaker'],c['target']),{}).setdefault(c['verdict'],set()).add(c['source'])
    # Conflicting declarations from the same source require a correction, not
    # silently picking the version most convenient to our current argument.
    if any(len(sides)!=1 for sides in explicit.values()):
        return None
    found=[]
    for target in sorted(set(choices)|{me}):
        a=[s for s in active if '狼人' in explicit.get((s,target),{})]
        b=[s for s in active if '好人' in explicit.get((s,target),{})]
        if len(a)==len(b)==1 and a[0]!=b[0]:
            if (set(contradictions) & active) - ({a[0]} if target==me else set()):
                continue
            # A self-false claimant with several reported checks can have other
            # contradictions as well. Do not use that case for this narrow aid.
            if target==me and len([k for k in explicit if k[0]==a[0]])!=1:
                continue
            found.append(ReportDuel(target,a[0],b[0],tuple(sorted(explicit[(a[0],target)]['狼人']|explicit[(b[0],target)]['好人']))))
    return found[0] if len(found)==1 else None
