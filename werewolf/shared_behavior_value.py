"""BAG joint pair comparison + robust conditional plurality value.

The fitted model is a small, room-balanced practice-only research model.
Public intent is a prediction, never a settled ballot. No opponent secret
or future behavior enters this function. No network or extra model call.
"""
from itertools import combinations
from collections import defaultdict
import math
from shared_strategy import SEATS
from shared_behavior_graph import FEATURES,PAIR_FEATURES
WEIGHTS=(0.11214198786631349, 0.0, -0.055369688636557314, 0.0, 0.07368236102667478, 0.0, -0.08134673487604452, -0.0464511241673682, 0.0, 0.0, 0.11814480001546906, 0.3925946768262727, 0.0, 0.14060298852562428, 0.137682827210676)

def pair_rank(board,me,*,ongoing=False,human=False):
    if board.status!="ok" or me not in SEATS:return {}
    pairs=list(combinations([s for s in SEATS if s!=me],2))
    if ongoing:
        alive=set(board.alive)
        pairs=[p for p in pairs if 0<len(alive&set(p))*2<len(alive)*1 and len(alive&set(p))>0]
    if not pairs:return {}
    # A second, deliberately mild human assumption model; not independent
    # evidence and not an empirical calibrated posterior.
    ww=(.20,.20,.20,.20,.08,.20,-.05,-.03,.10,.25,0.,0.,.08,.06,.04) if human else WEIGHTS
    assert len(ww)==len(FEATURES)+len(PAIR_FEATURES)
    logs=[]
    for a,b in pairs:
        x=tuple(u+v for u,v in zip(board.vector(a),board.vector(b)))+board.pair_vector(a,b)
        logs.append(sum(w*v for w,v in zip(ww,x)))
    hi=max(logs);q=[math.exp(v-hi) for v in logs];den=sum(q)
    return {s:sum(v for p,v in zip(pairs,q) if s in p)/den for s in SEATS}

def plurality_distribution(board,me,fidelity):
    # Exact distribution of OTHER voters' tallies; bounded 6-seat state.
    # Assumptions: one legal vote each, independent conditional on visible
    # intents, uniform alternatives. Not a calibrated joint opponent model.
    alive=tuple(board.alive)
    if me not in alive or not 3<=len(alive)<=6 or not 0<=fidelity<=1:return {}
    dirs={s:t for s,t,i in board.directions}
    index={s:i for i,s in enumerate(alive)}
    dp={(0,)*len(alive):1.}
    for s in alive:
        if s==me:continue
        choices=[t for t in alive if t!=s]
        preferred=dirs.get(s)
        f=fidelity if preferred in choices else 0.
        probs={t:(1-f)/len(choices)+f*int(t==preferred) for t in choices}
        nxt=defaultdict(float)
        for counts,p in dp.items():
            for t,prob in probs.items():
                cc=list(counts);cc[index[t]]+=1
                nxt[tuple(cc)]+=p*prob
        dp=dict(nxt)
    return dp

def outcomes(board,me,distribution):
    if not distribution:return {}
    alive=tuple(board.alive);out={}
    for j,target in enumerate(alive):
        if target==me:continue
        e=defaultdict(float)
        for counts,p in distribution.items():
            cc=list(counts);cc[j]+=1;hi=max(cc)
            t=alive[cc.index(hi)] if cc.count(hi)==1 else None
            e[t]+=p
        out[target]=dict(e)
    return out

def robust_values(board,me):
    p=pair_rank(board,me,ongoing=True);h=pair_rank(board,me,ongoing=True,human=True)
    if not p or not h:return {}
    results={}
    # Both source assumptions, both intent-response assumptions, same legal
    # plurality/tie rules. A tie is not incorrectly treated as wolf removal.
    for fidelity in (.45,.75):
        out=outcomes(board,me,plurality_distribution(board,me,fidelity))
        for t,v in out.items():
            rows=results.setdefault(t,[])
            for book in (p,h):
                wolf=sum(prob*book[s] for s,prob in v.items() if s is not None)
                good=sum(prob*(1-book[s]) for s,prob in v.items() if s is not None)
                rows.append(wolf-.5*good)
    return {s:tuple(v) for s,v in results.items()}
