"""Public-only good-team coordination features, no truth/agent IDs/model calls."""
from collections import defaultdict,Counter
from math import log
import re
from shared_strategy import SEATS,ALL_WORLDS,SeatJournal,_settlement
from public_evidence import _is_self_seer,_is_self_witch,_is_seer_retraction,_extract_seer_claims
from vote_utils import public_vote_read,public_vote_focus

ORDER=tuple(sorted(SEATS))

def analyze(rows,day):
    """Only successfully delivered public events strictly before voting.
    Return None when the official settlement chronology is incomplete.
    Rows are (status,speaker,text,round), never postgame role labels.
    """
    if type(day) is not int or not 1<=day<=4:return None
    expected=[(r,k) for r in range(1,day+1) for k in ("night_info","vote_result")
              if r<day or k=="night_info"]
    settled={};order=[];seen=set();speeches=[];ballots=defaultdict(set)
    for status,name,text,d in rows:
        if type(d) is not int or not 1<=d<=day or status=="result":return None
        text=str(text or "")
        if len(text)>4000:return None
        row=(status,name,text,d)
        if row in seen:continue
        seen.add(row)
        if status in ("night_info","vote_result"):
            if status=="vote_result" and d==day:return None
            key=(d,status);dead=_settlement(status,name,text)
            if dead is None or len(dead)>(2 if status=="night_info" else 1):return None
            if key in settled:
                if settled[key]!=dead:return None
                continue
            settled[key]=dead;order.append(key)
        elif status=="discuss" and name in SEATS:
            speeches.append((d,name,text))
        elif status=="vote":
            if d==day:return None
            if name in SEATS and text.strip() in SEATS and name!=text.strip():
                ballots[d,name].add(text.strip())
    if order!=expected:return None
    live=frozenset(SEATS);stages=[];dawn={}
    for d,k in expected:
        dead=settled[d,k]
        if not dead<=live:return None
        live=live-dead;stages.append(live)
        if k=="night_info":dawn[d]=live
    if len(live)<3:return None
    worlds=[w for w in ALL_WORLDS if all(0<sum(w[s]=="wolf" for s in a)<len(a)-sum(w[s]=="wolf" for s in a) for a in stages)]
    if not worlds:return None
    declared=set();witches=set();withdrawn=set();claims=defaultdict(set)
    prefs={};focus={};latest={};texts=defaultdict(list);n_speeches=Counter()
    for d,p,t in speeches:
        texts[p].append(t)
        if _is_seer_retraction(t):
            withdrawn.add(p);declared.discard(p);claims.pop(p,None)
        if p not in withdrawn:
            if _is_self_seer(t,p):declared.add(p)
            for c in _extract_seer_claims(p,t,d,previously_claimed=p in declared,compact=True):
                claims[p].add((c["target"],c["verdict"],c["confidence"]))
        if _is_self_witch(t,p):witches.add(p)
        r=public_vote_read(t,round_no=d)
        if r.target in SEATS and r.target!=p:prefs[d,p]=(r.target,r.kind)
        else:prefs.pop((d,p),None)
        f=public_vote_focus(t,round_no=d)
        if f in SEATS and f!=p:focus[d,p]=f
        else:focus.pop((d,p),None)
        latest[d,p]=t;n_speeches[d,p]+=1
    closed={(d,p):next(iter(v)) for (d,p),v in ballots.items() if d<day and len(v)==1 and p in dawn.get(d,()) and next(iter(v)) in dawn.get(d,())}
    return {"day":day,"alive":live,"worlds":worlds,"declared":declared,"witches":witches,
            "withdrawn":withdrawn,"claims":dict(claims),"prefs":prefs,"focus":focus,
            "latest":latest,"texts":texts,"closed":closed,"dawn":dawn,"n_speeches":n_speeches}

def known_worlds(a,own,role):
    if own not in a["alive"] or role not in ("villager","witch","seer"):return []
    return [w for w in a["worlds"] if w[own]==role]

def plausible_claimants(a,own,role):
    worlds=known_worlds(a,own,role)
    plausible={}
    for p,rows in a["claims"].items():
        if p in a["withdrawn"]:continue
        if p==own and role!="seer":continue
        compatible=[w for w in worlds if w[p]=="seer" and all(
             (w[t]=="wolf")== (v=="狼人") for t,v,_ in rows if t in SEATS)]
        plausible[p]=len(compatible)
    return plausible

def risk_features(a,own,role,target,plausible=None):
    d=a["day"];live=a["alive"];p=target
    claims=a["claims"];declared=a["declared"];witches=a["witches"];closed=a["closed"]
    pr=plausible if plausible is not None else plausible_claimants(a,own,role)
    texts=a["texts"].get(p,[])
    t=a["latest"].get((d,p),"");alltext="。".join(texts)
    current={s:q for (r,s),q in a["prefs"].items() if r==d and s in live and s!=own}
    soft={s:q for (r,s),q in a["focus"].items() if r==d and s in live and s!=own}
    incoming=[s for s,rows in claims.items() if s!=p for q,v,c in rows if q==p and v=="狼人"]
    gold=[s for s,rows in claims.items() if s!=p for q,v,c in rows if q==p and v=="好人"]
    black_own=sum(q==own and v=="狼人" for q,v,_ in claims.get(p,()))
    gold_own=sum(q==own and v=="好人" for q,v,_ in claims.get(p,()))
    ownchecks=claims.get(p,())
    pref=current.get(p,("", ""))[0]
    vals=[
      d,len(live),int(role=="witch"),int(role=="seer"),
      int(p in declared),int(p in witches),len(declared),len(witches),int(p in a["withdrawn"]),
      int(p in claims),int(p in pr and pr[p]==0),int(pr.get(p,0)>0),min(5,len(ownchecks)),
      black_own,gold_own,
      len(set(incoming)),len(set(gold)),len({s for s in incoming if pr.get(s,0)>0}),
      len({s for s in gold if pr.get(s,0)>0}),len({s for s in incoming if s in pr and pr[s]==0}),
      len({s for s in gold if s in pr and pr[s]==0}),
      len({s for s in incoming if s in live}),len({s for s in gold if s in live}),
      int(any(s in declared for s in incoming) and len(declared)==1),
      int(any(s in declared for s in gold) and len(declared)==1),
      sum(q==p for q,k in current.values()),sum(q==p and k=="personal" for q,k in current.values()),
      sum(q==p for q in soft.values()),int(pref==own),int(pref in declared),int(pref in witches),
      int(pref in pr and pr[pref]==0),int(pref in pr and pr[pref]>0),
      int(bool(pref) and any(q==pref and v=="狼人" for q,v,_ in ownchecks)),
      int(bool(pref) and any(q==pref and v=="好人" for q,v,_ in ownchecks)),
      int(p in current),int(p in soft),int(bool(t)),min(3,a["n_speeches"].get((d,p),0)),
      min(len(t),240)/120,min(len(alltext),800)/400,
      sum(s!=p and q==p for (r,s),q in closed.items()),
      sum(s==p and q==own for (r,s),q in closed.items()),
      sum(s==p and q in declared for (r,s),q in closed.items()),
      sum(s==p and q in witches for (r,s),q in closed.items()),
      sum(s==p and q in pr and pr[q]>0 for (r,s),q in closed.items()),
      sum(s==p and q in pr and pr[q]==0 for (r,s),q in closed.items()),
      sum(s==p and (r,p) in a["prefs"] and a["prefs"][r,p][0]!=q for (r,s),q in closed.items()),
      sum(s==p and (r,p) in a["prefs"] and a["prefs"][r,p][0]==q for (r,s),q in closed.items()),
      int(any(s==p and q==pref for (r,s),q in closed.items())),
      int(any(s!=p and q==p and a["prefs"].get((r,s),("", ""))[0]!=q for (r,s),q in closed.items())),
    ]
    for pattern in (r"我是(?:[1-6]号)?(?:普通)?(?:村民|平民)",r"我是(?:[1-6]号)?狼人",
                    r"先听|再观察|暂不|暂时不|不急",r"不分票|统一|集中|归票",
                    r"查杀|金水|验人|查验",r"矛盾|不一致|前后",r"带节奏|跟风|抱团",
                    r"自刀|倒钩|悍跳",r"退水",r"没有硬信息|信息有限|信息不多"):
        vals.append(min(3,len(re.findall(pattern,t))))
    return [float(x) for x in vals]

def ballot_features(a,voter,target):
    d=a["day"];declared=a["declared"];claims=a["claims"];p=a["prefs"];f=a["focus"];closed=a["closed"]
    own_pref=p.get((d,voter),("", ""));target_pref=p.get((d,target),("", ""))
    incoming=[s for s,rows in claims.items() if s!=target for q,v,c in rows if q==target and v=="狼人"]
    gold=[s for s,rows in claims.items() if s!=target for q,v,c in rows if q==target and v=="好人"]
    ownrows=claims.get(voter,())
    t=a["latest"].get((d,voter),"")
    vals=[
      d,len(a["alive"]),int(own_pref[0]==target),int(own_pref[0]==target and own_pref[1]=="personal"),
      int(own_pref[0]==target and own_pref[1]=="recommendation"),int(f.get((d,voter))==target),
      int(bool(own_pref[0])),int(target_pref[0]==voter),
      int(voter in declared),int(target in declared),int(voter in a["witches"]),int(target in a["witches"]),
      int(any(q==target and v=="狼人" for q,v,_ in ownrows)),int(any(q==target and v=="好人" for q,v,_ in ownrows)),
      len(set(incoming)),len(set(gold)),len(declared),
      int(any(s==voter for s in incoming)),int(any(s==voter for s in gold)),
      int(any(q==voter and v=="狼人" for q,v,_ in claims.get(target,()))),
      sum(q==target and s!=voter and r==d and s in a["alive"] for (r,s),(q,k) in p.items()),
      sum(q==target and s!=voter and r==d and s in a["alive"] for (r,s),q in f.items()),
      sum(q==target and s==voter for (r,s),q in closed.items()),
      sum(q==target and s!=voter for (r,s),q in closed.items()),
      sum(q==voter and s==target for (r,s),q in closed.items()),
      int(closed.get((d-1,voter))==target),
      int(target in t),min(3,t.count(target)),
      int(bool(re.search(re.escape(target)+r".{0,6}(?:嫌疑|狼面|矛盾)",t))),
      int(bool(re.search(re.escape(target)+r".{0,6}(?:好人|可信|金水)",t))),
      int(voter in p and target in p),
    ]
    return [float(x) for x in vals]
