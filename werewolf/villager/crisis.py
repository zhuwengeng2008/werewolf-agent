"""Small, referee-grounded late-game aids. No additional model requests.

Claims/declared votes are never hard facts. Only completed referee notices
establish a census. An optional final-day ballot selector is kept separate
from the deterministic speech/continuity repair.
"""
from collections import Counter
from dataclasses import dataclass
from itertools import product
from math import fsum

from shared_strategy import SEATS, SeatJournal, _settlement, _clean_speech
from vote_utils import public_vote_intent
from terminal_vote_value import unique_eliminations, Rules


@dataclass(frozen=True)
class Situation:
    alive: tuple
    me: str
    day: int
    intents: tuple
    prior_ballots: tuple

    def text(self):
        n = len(self.alive)
        head = f"主持人结算确认当前存活{n}人（{'、'.join(self.alive)}）。"
        if n == 3:
            head += "本局仍在进行，按人数胜负规则只剩一狼；误出任何好人立即狼胜。"
        elif n == 4:
            head += "本局仍在进行，按人数胜负规则只剩一狼；错票会使好人失去轮次优势。"
        elif n == 5:
            head += "场上可能剩一狼或两狼；若仍有两狼，误出好人立即狼胜。"
        if self.day == 4:
            head += "已到第四天，不能靠拖延获胜。"
        return head

    def ballot_text(self):
        if not self.intents:
            return "本轮尚无可解析的明确公开票向。"
        text = "本轮公开票向（不是实际投票）：" + "、".join(f"{s}倾向{t}" for s,t in self.intents) + "。"
        if len(self.alive) <= 4:
            # Exact conditional feasibility, not identity or win probability.
            viable, safe = ballot_leverage(self)
            if len(viable) < len(self.alive)-1:
                target = "、".join(viable) or "无"
                text += f"仅假设已声明票向兑现、其余均正常投票，我投谁能使该人唯一最高票的候选：{target}。"
            if not safe:
                text += "在此假设下单靠我一票不能避免我出局，须争取改票。"
            text += "实际投票可能变化，不能用可归票性代替身份判断。"
        return text


def situation(me, day, choices, settlements, speeches, votes):
    """Refuse incomplete/conflicting settlements and partial candidate lists."""
    if me not in SEATS or type(day) is not int or not 1 <= day <= 4:
        return None
    if len(set(choices)) != len(choices) or me in choices:
        return None
    journal = SeatJournal('villager', me, '')
    for rnd,status,name,text in settlements:
        journal.ingest(status,name,text,rnd)
    # After the current ballot, only last words can legitimately be requested.
    if any(e.round > day or (e.round == day and e.status == 'vote_result')
           for e in journal.events):
        return None
    alive = journal.alive(day, 'vote')
    if alive is None or not 3 <= len(alive) <= 5 or alive != set(choices) | {me}:
        return None
    current = {}
    for s in speeches:
        seat = s.get('speaker')
        if s.get('round') == day and seat in alive and seat != me and _clean_speech(s.get('text')):
            t = public_vote_intent(s['text'], round_no=day)
            current[seat] = t if t in alive and t != seat else None
    intents = tuple(sorted((s,t) for s,t in current.items() if t))
    # Only latest completely settled, consistent prior ballot. Never count
    # current ballot notifications (replay display order != decision order).
    previous = ()
    if day > 1:
        voters = journal.alive(day-1, 'vote')
        if voters:
            recorded = {}
            for v in votes:
                if v.get('round') == day-1 and v.get('voter') in voters:
                    recorded.setdefault(v['voter'],set()).add(v.get('target'))
            if set(recorded) == set(voters) and all(len(ts)==1 and next(iter(ts)) in voters-{s}
                                                    for s,ts in recorded.items()):
                pairs = tuple(sorted((s,next(iter(ts))) for s,ts in recorded.items()))
                outs = {_settlement(e.status,e.name,e.text) for e in journal.events
                        if e.round==day-1 and e.status=='vote_result'}
                result = unique_eliminations([t for _,t in pairs],Rules(False))
                if len(outs)==1 and next(iter(outs)) == frozenset(t for t in result if t):
                    previous = pairs
    return Situation(tuple(sorted(alive)),me,day,intents,previous)


def ballot_leverage(s):
    """Conditional reachability under explicit latest intents and legal votes.

    Returns (targets that could be uniquely eliminated by my matching vote,
    own votes that could avoid my elimination). Unknown voters are enumerated.
    It does NOT predict votes, verify roles, assume a final day, or treat a
    tie as good victory. Invalid/empty declarations are left unknown.
    """
    choices=tuple(x for x in s.alive if x!=s.me)
    declared=dict(s.intents)
    supports=[]
    for voter in choices:
        allowed=tuple(x for x in s.alive if x!=voter)
        t=declared.get(voter)
        supports.append((t,) if t in allowed else allowed)
    viable,safe=set(),set()
    rules=Rules(False)
    for profile in product(*supports):
        for action in choices:
            outcome=unique_eliminations((action,*profile),rules)
            if outcome==(action,):viable.add(action)
            if outcome!=(s.me,):safe.add(action)
    return tuple(sorted(viable)),tuple(sorted(safe))


def conflict(s, claims, claimants, contradictions):
    """A dead claimant's earlier report remains a claim, not verified truth."""
    valid = set(claimants)-set(contradictions)-{s.me}
    pairs = {}
    for c in claims:
        if (c.get('speaker') in valid and c.get('target') in s.alive
                and c.get('target') != s.me and c.get('confidence') == 'explicit'
                and type(c.get('round')) is int and 1 <= c['round'] <= s.day):
            pairs.setdefault(c['target'], {}).setdefault(c['verdict'], set()).add(c['speaker'])
    found = []
    for target,sides in sorted(pairs.items()):
        if len(sides.get('狼人', ())) != 1 or len(sides.get('好人', ())) != 1:
            continue
        w,g = next(iter(sides['狼人'])),next(iter(sides['好人']))
        if w==g or (w in s.alive)==(g in s.alive):
            continue
        found.append((target,w,g))
    return found[0] if len(found)==1 else None


def speech(s, claims, claimants, contradictions, *, current_heard, allow_pressure=False):
    """Use actual threat or a historical dispute; do not fabricate a new vote."""
    if s is None:
        return None
    attackers = tuple(seat for seat,target in s.intents if target==s.me)
    start = f"我是{s.me}平民。"
    # If already under meaningful pressure, answer it rather than counter-accuse.
    if allow_pressure and (len(attackers)>=2 or (len(s.alive)==3 and attackers)):
        own_prior = dict(s.prior_ballots).get(s.me)
        detail = f"上一轮我实际投{own_prior}，可以核对。" if own_prior else ""
        risk = ("三人局错出我就结束。" if len(s.alive)==3 else
                "五人局若仍有两狼，错出好人就直接输。" if len(s.alive)==5 else
                "四人局只剩一狼，不能仅凭票向定身份。")
        if len(s.alive)==3 and len(attackers)==2:
            risk += "两位都投我，我单靠自己一票无法自救。"
        return (start + f"{'、'.join(attackers)}已公开主张投我，但票向不等于查验。"+detail+risk+
                "请说明能核对的具体依据；好人请比较共同候选，不要把彼此怀疑当铁证。")
    # Preserve previous conflicting testimony, specifically at early positions
    # after one claimant has died, rather than pretend history is empty.
    clash = conflict(s,claims,claimants,contradictions)
    if clash and s.day>1 and current_heard<=1:
        target,w,g=clash
        dead = w if w not in s.alive else g
        living = g if dead==w else w
        prior = ""
        if s.prior_ballots:
            count=Counter(t for _,t in s.prior_ballots)
            own=dict(s.prior_ballots).get(s.me)
            top=max(count.values())
            tied=sorted(t for t,n in count.items() if n==top)
            if len(tied)>1:
                prior=f"上轮{'、'.join(tied)}各{top}票平票。"
            if own:
                prior+=f"我上轮实际投{own}。"
        risk=("若仍有两狼，错出好人就直接输。" if len(s.alive)==5 else
              "三人局错出好人即输。" if len(s.alive)==3 else "四人局只剩一狼，不能乱分票。")
        return (start+f"此前{w}报验{target}为狼人，{g}报验{target}为好人；两条都是未证实声明。"
                f"{dead}已出局，不等于{living}自动成为真预言家。"+prior+risk+
                f"请{living}说明报验和上轮票型，{target}回应；听完新信息再统一票向。")
    return None


def final_day_choice(s, baseline, claims, claimants, contradictions):
    """Conditional terminal policy, ONLY for a verified final ballot.

    No posterior claims of calibration. Three levels of claim weighting and
    three levels of declaration fidelity; wolf adversarial AND declared-vote
    stress. Require unanimous improvement. See caller's independent opt-in.
    """
    if s is None or s.day!=4 or len(s.alive) not in (3,4) or baseline not in s.alive or baseline==s.me:
        return None
    choices=tuple(x for x in s.alive if x!=s.me)
    declared=dict(s.intents)
    if len(declared)<len(choices)-1:
        return None
    # Reuse the six-seat prior/cautious/posterior model: claims have strictly
    # positive weights. Never assume the remaining claimant is authenticated.
    # Independent models below deliberately do not treat declarations as ballots.
    from bayesian_belief import SoftEvidence
    import joint_belief
    j=SeatJournal('villager',s.me,'')
    allowed=set(claimants)-set(contradictions)-{s.me}
    soft=[]
    seen=set()
    for c in claims:
        sp,t,v,r=c.get('speaker'),c.get('target'),c.get('verdict'),c.get('round')
        if (sp not in allowed or sp not in SEATS or t not in SEATS or sp==t or v not in ('狼人','好人')
                or c.get('confidence')!='explicit' or type(r) is not int or not 1<=r<=s.day or (sp,t,v) in seen):
            continue
        seen.add((sp,t,v))
        soft.append(SoftEvidence('check_claim',sp,t,v,r,len(soft)+1))
    for sp in sorted({c.speaker for c in soft}):
        soft.append(SoftEvidence('role_claim',sp,'','预言家',s.day,len(soft)+1))
    for sp,t in s.prior_ballots:
        if sp!=s.me:
            soft.append(SoftEvidence('ballot',sp,t,'',s.day-1,len(soft)+1))
    belief=joint_belief.estimate(j,'vote',s.day,extracted=(tuple(soft),()),ballot_evidence=())
    # Collapse only after conditioning on the ongoing one-wolf census.
    weights={col:Counter() for col in ('prior','cautious','posterior')}
    for world in belief.worlds:
        wolves=[x for x,role in zip(SEATS,world.roles) if x in s.alive and role=='wolf']
        if len(wolves)==1:
            for col,w in weights.items(): w[wolves[0]]+=getattr(world,col)
    rules=Rules(True)
    def options(voter,fidelity):
        legal=tuple(x for x in s.alive if x!=voter)
        t=declared.get(voter)
        if t not in legal:return tuple((x,1/len(legal)) for x in legal)
        return tuple((x,fidelity if x==t else (1-fidelity)/(len(legal)-1)) for x in legal)
    # Precompute conditional win values by possible remaining wolf, own vote,
    # and response assumptions. 2-3 opponents => tiny exact enumeration.
    models=[]
    for fidelity in (.6,.8,.95):
        for wolf_mode in ('adversarial','declared'):
            cond={}
            for wolf in choices:
                good=tuple(x for x in choices if x!=wolf)
                for a in choices:
                    win=0.
                    for gp in product(*(options(g,fidelity) for g in good)):
                        profile=tuple(x for x,_ in gp)
                        prob=1.
                        for _,p in gp:prob*=p
                        results=[(unique_eliminations((a,*profile,t),rules)==(wolf,),p)
                                 for t,p in options(wolf,fidelity)]
                        win+=prob*(min(v for v,_ in results) if wolf_mode=='adversarial' else fsum(v*p for v,p in results))
                    cond[wolf,a]=win
            for w in weights.values():
                total=fsum(w.values())
                if not total:return None
                models.append({a:fsum(w[wolf]/total*cond[wolf,a] for wolf in choices) for a in choices})
    # Do not break a tie in an assumption model merely by seat order.
    winners=[tuple(a for a in choices if max(row.values())-row[a]<1e-10) for row in models]
    if any(len(w)!=1 or w!=winners[0] for w in winners):return None
    target=winners[0][0]
    gain=min(row[target]-row[baseline] for row in models)
    if target==baseline or gain<.03:return None
    return target,gain
