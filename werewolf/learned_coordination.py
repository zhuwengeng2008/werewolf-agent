"""Frozen learned public coordination policy. No network, training or labels."""
from collections import Counter,defaultdict
from pathlib import Path
from functools import lru_cache
from contextvars import ContextVar
from math import log,exp,sqrt,isfinite,fsum
import hashlib,json,os,re,logging
from public_coordination_model import (analyze,known_worlds,plausible_claimants,
                                       risk_features,ballot_features,SEATS)
READER=ContextVar("learned_coordination_reader",default=None)
logger=logging.getLogger(__name__)
MODEL_SHA256="e948083abcdda15278d609d6387c5e09cb9f2443b48ed5d4d634c5c047731744"
MODEL_PATH=Path(__file__).resolve().parent/"public_coordination_weights.json"

def mode():
    return os.getenv("WEREWOLF_LEARNED_COORDINATION","off").strip().lower()

def _dot(a,b):
    if len(a)!=len(b):raise ValueError("feature dimension mismatch")
    return fsum(x*y for x,y in zip(a,b))

def _softmax(z):
    m=max(z)
    w=[exp(x-m) for x in z];total=fsum(w)
    return [x/total for x in w]

@lru_cache(maxsize=1)
def load():
    raw=MODEL_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=MODEL_SHA256:
        # Frozen digest remains authoritative after CRLF normalization.
        raw=raw.replace(b"\r\n",b"\n")
        if hashlib.sha256(raw).hexdigest()!=MODEL_SHA256:
            raise ValueError("weights hash mismatch")
    m=json.loads(raw)
    if m.get("format")!="public_coordination_v1":raise ValueError("weights format")
    t=m["text"]
    if not len(t["vocab"])==len(t["idf"])==len(t["weights"]):raise ValueError("text dimensions")
    m["text_lookup"]={key:(idf,w) for key,idf,w in zip(t["vocab"],t["idf"],t["weights"])}
    return m

def text_logit(a,seat,m):
    text="。".join(a["texts"].get(seat,[]))[-900:]
    text=re.sub(r"[1-6]号",lambda x:"【自】" if x[0]==seat else "【他】",text)
    text=re.sub(r"\d+","数",text) or "无发言"
    text=re.sub(r"\s\s+"," ",text.lower())
    lookup=m["text_lookup"]
    counts=Counter(text[i:i+n] for n in (2,3,4) for i in range(len(text)-n+1)
                   if text[i:i+n] in lookup)
    vals={t:(1+log(c))*lookup[t][0] for t,c in counts.items()}
    norm=sqrt(fsum(x*x for x in vals.values()))
    return m["text"]["intercept"]+(fsum(x*lookup[t][1] for t,x in vals.items())/norm if norm else 0.0)

def probabilities(a,own,role,m):
    legal=sorted(a["alive"]-{own})
    worlds=known_worlds(a,own,role)
    if not worlds:return None
    counts=Counter(tuple(p for p in legal if w[p]=="wolf") for w in worlds)
    pr=plausible_claimants(a,own,role)
    logits={p:_dot(risk_features(a,own,role,p,pr),m["risk_weights"])
            +m["beta"]*text_logit(a,p,m) for p in legal}
    keys=sorted(counts)
    prob=_softmax([fsum(logits[p] for p in k)+log(counts[k]) for k in keys])
    return {p:fsum(q for k,q in zip(keys,prob) if p in k) for p in legal}

def forecast(a,voter,m):
    options=sorted(a["alive"]-{voter})
    z=[_dot(ballot_features(a,voter,t)+[0.0],m["ballot_weights"]) for t in options]
    abst=[0.0]*len(m["ballot_weights"])
    abst[0]=a["day"];abst[1]=len(a["alive"]);abst[-1]=1.0
    z.append(_dot(abst,m["ballot_weights"]))
    return dict(zip(options+[None],_softmax(z)))

def expected_expulsion(a,own,p,m):
    # Enumerate a distribution over ballot count vectors, not independent
    # role assignments. Other voters' forecasts are approximate and do
    # not guarantee independence in real games.
    alive=[own]+sorted(a["alive"]-{own});n=len(alive)
    ix={s:i for i,s in enumerate(alive)}
    mass={(0,)*n:1.0}
    for voter in alive[1:]:
        q=forecast(a,voter,m);out=defaultdict(float)
        for counts,w in mass.items():
            for t,v in q.items():
                if t is None:next_counts=counts
                else:
                    i=ix[t];next_counts=counts[:i]+(counts[i]+1,)+counts[i+1:]
                out[next_counts]+=w*v
        mass=out
    utility={}
    for t in alive[1:]:
        i=ix[t];s=0.0
        for c,w in mass.items():
            v=c[:i]+(c[i]+1,)+c[i+1:]
            mx=max(v)
            if v.count(mx)!=1:continue
            winner=alive[v.index(mx)]
            s+=w*(-1.0 if winner==own else 2*p[winner]-1.0)
        utility[t]=s
    return utility

def recommend(rows,day,own,role,legal,old):
    if role not in ("villager","witch") or old not in legal or own in legal:
        return None
    a=analyze(rows,day)
    if a is None or own not in a["alive"] or set(legal)!=a["alive"]-{own}:
        return None
    m=load()
    p=probabilities(a,own,role,m)
    if not p:return None
    u=expected_expulsion(a,own,p,m)
    if not all(isfinite(v) for v in list(p.values())+list(u.values())):
        return None
    allowed=[t for t in p if p[t]-p[old]>=m["min_risk_delta"]-1e-10]
    if old not in allowed:allowed.append(old)
    scores={t:u[t]+m["alpha"]*p[t] for t in allowed}
    best=max(scores.values())
    tied=sorted(t for t in allowed if best-scores[t]<=1e-12)
    target=old if old in tied else tied[0]
    if scores[target]-scores[old]<m["threshold"]:target=old
    return {"target":target,"p_wolf":p,"expected_expel_net":u,
            "gain":scores[target]-scores[old]}

def decide(role,day,own,legal,old,reason):
    """Call just before the existing canonical role vote commit.
    Off is exactly old policy; shadow never changes it; on is research.
    """
    setting=mode()
    if setting not in ("shadow","on") or role not in ("villager","witch"):
        return old,reason
    reader=READER.get()
    if reader is None:return old,reason
    try:
        snapshot=reader(role,day,own)
        if snapshot is None or snapshot.role!=role or snapshot.seat!=own:return old,reason
        rows=tuple((e.status,e.name,e.text,e.round) for e in snapshot.events
                   if e.status in ("night_info","vote_result","discuss","vote","result"))
        result=recommend(rows,day,own,role,legal,old)
        if result is None:return old,reason
        target=result["target"]
        if target not in legal or target==own:return old,reason
        logger.warning("[LEARNED-COORDINATION] mode=%s role=%s day=%s old=%s proposed=%s p=%s utility=%s",
                       setting,role,day,old,target,
                       {k:round(v,4) for k,v in result["p_wolf"].items()},
                       {k:round(v,4) for k,v in result["expected_expel_net"].items()})
        if setting=="on" and target!=old:
            return target,"learned_public_coordination"
    except Exception as exc:
        logger.warning("[LEARNED-COORDINATION-SKIP] type=%s",type(exc).__name__)
    return old,reason
