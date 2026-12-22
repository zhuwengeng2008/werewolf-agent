"""RD07 wolf-local research policy. No runtime training, hidden opponent roles,
network calls, or external dependencies. Only complete legal seat snapshots.
Public declarations are uncertain behavioral features, not established ballots.
"""
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from shared_strategy import SEATS, _clean_speech
from public_evidence import _is_self_seer, _is_self_witch, _extract_seer_claims, _is_seer_retraction
from vote_utils import public_vote_intent, public_vote_focus

# Replaced by the reproducible offline fitting script; no room/agent identifiers.
WEIGHTS = (-0.627125329918, -2.827653574473, 0.368142229723, -2.439714587038, 0.279567786595, 1.496747670401, 0.769659072915, 0.625440206912, 0.360368978678, 0.092993994201, 1.947375066051, -1.512336821273, 1.29480968589, -0.649344674853, 0.280451527237, 0.275108428155, 0.470481990771, 0.72594252908, 0.184265181698, 0.957901142995, 0.170957001916, -0.187140677182, 0.837515187741, 0.268511216473, 0.396656807634, 1.100090862767)
STATE_VALUES = {'1:1:3': 0.47619047619, '1:1:4': 0.330994152047, '1:2:3': 0.945767195767, '1:2:4': 0.618618618619, '2:1:2': 0.8, '2:1:3': 0.435064935065, '2:1:4': 0.148148148148, '2:2:3': 0.892857142857, '2:2:4': 0.62962962963, '3:1:2': 0.8, '3:1:3': 0.642857142857, '3:2:3': 0.714285714286, '3:2:4': 0.62962962963}
VOTE_MARGIN = 0.06
NIGHT_MARGIN = .06
FEATURES = ('abstain','self','team_target','wolf_avoids_team','wolf_targets_good',
            'own_intent','own_focus','others_support','others_focus','team_support',
            'own_black','own_gold','black_support','gold_support','compatible_black',
            'candidate_claim','candidate_witch','previous_vote','previous_targeted_me',
            'candidate_intent_me','previous_support','same_previous_vote','wolf_attack_seer',
            'wolf_mate_intent','own_intent_wolf','own_intent_good')

def active(mode):
    # Preserve independently enabled historical role modes, including their
    # declined proposals. Unknown switch values also fail closed.
    if os.getenv('WOLF_TEAM_TACTICS','off') != 'off' or os.getenv('WOLF_FAKE_SEER_MODE','off') != 'off':
        return False
    return os.getenv('WOLF_RD07_MODE','off') in (mode, 'combined')

@dataclass
class Snapshot:
    day: int
    me: str
    mate: str
    alive: tuple
    latest: dict
    intents: dict
    focus: dict
    claims: set
    witches: set
    reports: dict
    past: dict
    spoken: set
    @property
    def team(self): return {self.me,self.mate}
    @property
    def live_team(self): return set(self.alive)&self.team


def snapshot(journal,me,mate,day,phase):
    if (journal is None or journal.seat!=me or me not in SEATS or mate not in SEATS or me==mate
        or type(day) is not int or not 1<=day<=4 or phase not in ('discuss','vote','skill')):return None
    if any(type(e.round) is not int or e.round>day or e.status=='result' for e in journal.events):return None
    if any(e.round==day and (e.status in ('vote','vote_result') or phase=='skill' and e.status in ('night_info','discuss')) for e in journal.events):return None
    alive=journal.alive(day,phase)
    if not alive or me not in alive or len(alive)<3:return None
    team={me,mate};w=len(alive&team)
    if w>=len(alive)-w:return None
    latest={};claims=set();witches=set();reports={}
    current=day-1 if phase=='skill' else day
    spoken=set()
    # Ignore last words for live-speaker features, ignore any private events.
    for e in journal.events:
        s=e.name
        if e.status!='discuss' or s not in alive or e.round>current:continue
        if e.round==current:
            spoken.add(s)
            latest[s]=e.text if _clean_speech(e.text) else ''
        if not _clean_speech(e.text):continue
        if _is_seer_retraction(e.text):claims.discard(s);reports.pop(s,None);continue
        if _is_self_seer(e.text,s):claims.add(s)
        if _is_self_witch(e.text,s):witches.add(s)
        rows=_extract_seer_claims(s,e.text,e.round,previously_claimed=s in claims)
        if rows:
            claims.add(s)
            for r in rows:reports.setdefault(s,{}).setdefault(r['target'],set()).add(r['verdict'])
    reports={s:{t:next(iter(v)) for t,v in data.items() if len(v)==1} for s,data in reports.items() if s in claims}
    intents={};focus={}
    for s,text in latest.items():
        t=public_vote_intent(text,round_no=current)
        f=public_vote_focus(text)
        if t in alive and t!=s:intents[s]=t
        if f in alive and f!=s:focus[s]=f
    past={}
    for d,v in journal.completed_votes(day,phase):
        if d==day-1:past.update(v)
    return Snapshot(day,me,mate,tuple(sorted(alive)),latest,intents,focus,claims,witches,reports,past,spoken)


def feature(s,v,t):
    team=s.team;live=set(s.alive);wolf=v in team;tt=t in team
    intent=s.intents.get(v);focus=s.focus.get(v)
    support=[p for p,a in s.intents.items() if p!=v and p in live and a==t]
    soft=[p for p,a in s.focus.items() if p!=v and p in live and a==t and p not in s.intents]
    black=[p for p,r in s.reports.items() if p in live and p!=v and r.get(t)=='狼人']
    gold=[p for p,r in s.reports.items() if p in live and p!=v and r.get(t)=='好人']
    compatible=[p for p in black if p not in team and all((val=='狼人')==(a in team) for a,val in s.reports[p].items())]
    own=s.reports.get(v,{})
    past=s.past.get(v)
    if t is None:return (1.,)+(0.,)*(len(FEATURES)-1)
    return tuple(map(float,(0,t==v,tt,wolf and tt,wolf and not tt,
        intent==t,focus==t,len(support),len(soft),sum(p in team for p in support),
        own.get(t)=='狼人',own.get(t)=='好人',len(black),len(gold),len(compatible),
        t in s.claims,t in s.witches,past==t,s.past.get(t)==v,
        s.intents.get(t)==v,sum(a==t for p,a in s.past.items() if p in live and p!=v),
        past is not None and s.past.get(t)==past,wolf and t in s.claims and not tt,
        wolf and any(p!=v and p in team for p in support),wolf and intent==t,not wolf and intent==t)))


def distribution(s,v,shrink=0.):
    # Actual field archives include self-votes and invalid/absent votes. The
    # arena excludes self-votes; the field model retains them as uncertainty.
    options=list(s.alive)+[None]
    if len(WEIGHTS)!=len(FEATURES):return {t:1/len(options) for t in options}
    scores=[sum(w*x for w,x in zip(WEIGHTS,feature(s,v,t))) for t in options]
    top=max(scores);p=[math.exp(x-top) for x in scores];z=sum(p)
    return {t:(1-shrink)*x/z+shrink/len(options) for t,x in zip(options,p)}


def plurality(counts,alive):
    m=max(counts,default=0)
    if not m or counts.count(m)!=1:return None
    return alive[counts.index(m)]


def outcome_value(day,w,g):
    if w<=0:return 0.
    if w>=g or day>=4:return 1.
    return STATE_VALUES.get('%s:%s:%s'%(day,w,g),w/(g+0.5))


def tally_distribution(s,shrink=0.):
    n=len(s.alive);idx={t:i for i,t in enumerate(s.alive)}
    states={(0,)*n:1.}
    for voter in s.alive:
        if voter==s.me:continue
        p=distribution(s,voter,shrink);new=defaultdict(float)
        for counts,mass in states.items():
            for t,prob in p.items():
                if t is None:next_counts=counts
                else:
                    k=idx[t];next_counts=counts[:k]+(counts[k]+1,)+counts[k+1:]
                new[next_counts]+=mass*prob
        states=new
    return states


def action_values(s,choices,shrink=0.):
    """Exact integration over count vectors under the model's independent
    ballot assumption. Value is historical conditional continuation, NOT a
    counterfactual causal win probability. Bounded by six seats."""
    states=tally_distribution(s,shrink);nw=len(s.live_team);ng=len(s.alive)-nw
    out={}
    for t in choices:
        if t not in s.alive or t in s.team:continue
        k=s.alive.index(t);value=0.
        for counts,mass in states.items():
            result=plurality(counts[:k]+(counts[k]+1,)+counts[k+1:],s.alive)
            w=nw-int(result in s.team);g=ng-int(result is not None and result not in s.team)
            value+=mass*outcome_value(s.day,w,g)
        out[t]=value
    return out


def choose_vote(s,choices,normal,margin=None):
    if s is None or normal not in choices or normal in s.team or len(choices)<2:return normal
    if len(WEIGHTS)!=len(FEATURES) or set(choices)!=set(s.alive)-s.team:return normal
    if len(s.spoken-set(s.team))<2:return normal
    # Only real explicit votes, active reports or independent soft focuses
    # can create support; no change based solely on seat ordering.
    if len(s.intents)+len(s.focus)+len(s.reports)<2:return normal
    a=action_values(s,choices,0.);b=action_values(s,choices,.20)
    if normal not in a or normal not in b:return normal
    rank=sorted(a,key=lambda t:(min(a[t]-a[normal],b[t]-b[normal]),a[t],t),reverse=True)
    best=rank[0];gain=min(a[best]-a[normal],b[best]-b[normal]);threshold=VOTE_MARGIN if margin is None else margin
    if best!=normal and gain>threshold:return best
    return normal


def outcome_probs(s,choices,shrink=0.):
    states=tally_distribution(s,shrink);out={}
    for t in choices:
        if t not in s.alive or t in s.team:continue
        k=s.alive.index(t);row=Counter()
        for counts,mass in states.items():
            r=plurality(counts[:k]+(counts[k]+1,)+counts[k+1:],s.alive)
            row['tie' if r is None else 'wolf' if r in s.team else 'good']+=mass
        out[t]={name:row[name] for name in ('tie','wolf','good')}
    return out


def choose_vote_risk(s,choices,normal,margin=.04):
    """Second research policy: avoid losing a wolf when current legal vote is
    predicted dangerous; require robust risk reduction and no meaningful
    decrease in learned continuation utility. Not a hard-promise rule."""
    if s is None or normal not in choices or normal in s.team or len(choices)<2:return normal
    if len(WEIGHTS)!=len(FEATURES) or set(choices)!=set(s.alive)-s.team:return normal
    if len(s.spoken-set(s.team))<2 or len(s.intents)+len(s.focus)+len(s.reports)<2:return normal
    aa=outcome_probs(s,choices,0.);bb=outcome_probs(s,choices,.20)
    av=action_values(s,choices,0.);bv=action_values(s,choices,.20)
    if aa[normal]['wolf']<.40:return normal
    options=[]
    for t in choices:
        if t==normal:continue
        gain=min(aa[normal]['wolf']-aa[t]['wolf'],bb[normal]['wolf']-bb[t]['wolf'])
        if gain>margin and min(av[t]-av[normal],bv[t]-bv[normal])>=-.015:
            options.append((gain,min(av[t]-av[normal],bv[t]-bv[normal]),t))
    return max(options)[-1] if options else normal

def propose_speech(s):
    """Active alternative voting line. All factual premises are current
    public statements or settled past ballots. No raw opponent text echoed.
    Closed-eye player claims and alternative suspicion are legal bluffing."""
    if s is None or s.me in s.spoken or not (set(s.alive)-s.team-s.spoken):return None
    if s.day>2 or len(s.alive)<3:return None
    others=set(s.alive)-s.team;options=[]
    for t in sorted(others):
        supporters=sorted(p for p,v in s.intents.items() if p in others-{t} and v==t)
        if supporters:
            actor=supporters[0]
            # Do not claim support is final or the target actually guilty.
            text=(f'{actor}已明确提出投{t}，这只是目前的公开立场，不是结算票。'
                  f'请{t}具体回应这条归票理由，也请大家比较双方的依据。'
                  f'我今天倾向投{t}，有明确反证再改。')
            options.append((t,text,2+len(supporters)))
        elif t in s.spoken and s.intents.get(t) in others-{t} and not s.claims:
            u=s.intents[t]
            # Early line: challenge an actual declared accusation before a seer speaks.
            text=(f'{t}已经明确提出投{u}。我认为先比较推动归票的人和被怀疑的人，不能只看谁先点名。'
                  f'请{t}解释为何{u}比其他人更值得出局。'
                  f'我今天倾向投{t}，有明确反证再改。')
            options.append((t,text,1))
        elif len(s.live_team)==1 and s.day>=2 and s.past.get(t) in others-{t}:
            u=s.past[t]
            text=(f'上一轮{t}实际投给{u}，这张票是公开事实，不是身份认证。'
                  f'请{t}解释上一轮的判断与今天的立场能否一致，其他人也比较这两边的理由。'
                  f'我今天倾向投{t}，有明确反证再改。')
            options.append((t,text,1))
    # Lone wolf: exploit a REAL prior disagreement against a current
    # accuser. Do not present yesterday's ballot as today's promise.
    if len(s.live_team)==1 and s.day>=2:
        for t in sorted(others):
            previous=sorted(p for p,v in s.past.items() if p in others-{t} and v==t)
            if not previous:continue
            if s.intents.get(t) not in s.team and s.focus.get(t) not in s.team:continue
            actor=previous[0]
            text=(f'上一轮{actor}实际投给{t}，{t}今天又把怀疑指向我。'
                  f'这两条公开信息值得一起核对，请{actor}说明现在是否改变判断。'
                  f'不能仅靠先归票就排除另一种解释。我今天倾向投{t}，有明确反证再改。')
            options.append((t,text,4+len(previous)))
    if not options:return None
    # Simulate declared preference as an uncertain feature, not a causal claim.
    # Use action value plus public corroboration to choose one coherent line.
    base=action_values(s,sorted(others),.20)
    options.sort(key=lambda z:(base.get(z[0],0.),z[2],z[0]),reverse=True)
    t,text,_=options[0]
    return text if len(text)<=210 and public_vote_intent(text,round_no=s.day)==t else None


def night_values(s,choices):
    if s is None or s.day<2 or len(s.live_team)!=1 or set(choices)!=set(s.alive)-s.team:return {}
    if not 4<=len(s.alive)<=5 or len(choices)<2:return {}
    if len(s.past)<2 and not s.claims:return {}
    # Conditional next-day voting threat; current night may be saved or poisoned.
    # Do not infer remaining medicines or treat public roles as confirmed.
    out={}
    for victim in choices:
        future=tuple(x for x in s.alive if x!=victim)
        if len(future)<=2:
            # If the knife works and no poison intervenes, parity. Prefer
            # a credible living checker only when otherwise comparable.
            v=1.
        else:
            from dataclasses import replace
            # Stale declarations become soft history, not next-day promises.
            f=replace(s,alive=future,intents={},focus={p:t for p,t in s.intents.items() if p in future and t in future},
                      claims=s.claims&set(future),witches=s.witches&set(future))
            vals=action_values(f,[t for t in future if t not in s.team],.20)
            v=max(vals.values(),default=0.)
        # Seer information production is an additional risk proxy, not a
        # verified identity. No claimed witch automatically assumed disarmed.
        rep=s.reports.get(victim,{})
        credible=victim in s.claims and bool(rep) and all((camp=='狼人')==(t in s.team) for t,camp in rep.items())
        out[victim]=v+.10*int(credible)
    return out


def choose_night(s,choices,normal,margin=None):
    values=night_values(s,choices)
    if not values or normal not in values:return normal
    best=max(sorted(values),key=values.get)
    threshold=NIGHT_MARGIN if margin is None else margin
    return best if best!=normal and values[best]-values[normal]>threshold else normal

# Remove only unmistakable self-address or own impossible-mechanism plans.
# Never delete quoted/conditional speech or a whole paragraph for a keyword.
_SELF_ADDRESS=r'(?:请|希望|要求)\s*{me}\s*(?:先|详细|具体|认真)?\s*(?:解释|回应|说明|表水)(?:一下|清楚)?(?:自己的|其)?(?:发言|票型|投票|查验|身份|理由|依据)?'
_BAD_RULE=re.compile(r'^\s*(?:我(?:的)?(?:警徽流|警徽安排)|警徽流)\s*(?:是|为|[:：])?\s*(?:先)?(?:验)?[1-6]号(?:[，,、]?(?:再|后|和)(?:验)?|[、，])[1-6]号\s*$')
def narrative_guard(text,me,day):
    if not isinstance(text,str) or me not in SEATS:return text
    parts=re.split(r'([。！？!?\n])',text);out=[];changed=False
    self_address=re.compile(r'^\s*(?:(?:首先|其次|另外|最后|再者)[，,：:]\s*)?'+_SELF_ADDRESS.format(me=re.escape(me))+r'(?:\s*[:：]\s*(?:若你|如果你|假如你)[^“”「」『』]{0,180})?\s*$')
    for i in range(0,len(parts),2):
        p=parts[i];end=parts[i+1] if i+1<len(parts) else ''
        # An exact, positive impossible rule plan can be dropped separately
        # when it is a semicolon-delimited clause. Preserve other clauses.
        clauses=re.split(r'([；;])',p);kept=[]
        for k in range(0,len(clauses),2):
            c=clauses[k];sep=clauses[k+1] if k+1<len(clauses) else ''
            if _BAD_RULE.fullmatch(c):changed=True;continue
            kept.append(c+sep)
        p=''.join(kept).rstrip('；;') if len(kept)!=len(clauses[::2]) else p
        if self_address.fullmatch(p):changed=True;continue
        if public_vote_intent(p,round_no=day)==me and re.fullmatch(r'\s*我(?:今天|本轮|现在)?(?:决定|倾向|准备|建议|会|要|先)?(?:投|投给|投票给)\s*'+re.escape(me)+r'\s*',p):changed=True;continue
        if p.strip():out.append(p+end)
        elif not p and end and not changed:out.append(end)
    return ''.join(out).strip() if changed else text
