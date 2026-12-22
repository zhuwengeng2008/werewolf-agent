"""Practice-fitted soft source comparison, research-only.

Model trained on 1059 opponent rows in 167 frozen training rooms.
No live fitting; no public declaration can make a legal world impossible.
Factors are tempered and bounded; not calibrated identity probabilities.
"""
import math
from shared_strategy import SEATS
from shared_argument_graph import FEATURES
CLASSES=('wolf', 'seer', 'other_good')
WEIGHTS=((0.3710237955361087, -0.41280502817823045, 0.0, 0.2520962405597164, 0.4534101021292295, 0.15438234282101596, 0.06198052678225161, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1061833844226841), (-1.29645530160578, 2.2789252566728777, 0.0, -0.21465115799416326, -0.3425833953816911, -0.09008039690088977, 0.005267429020429268, 0.0, 0.0, 0.0, 0.0, 0.0, -0.023828686561036188), (0.9254315060696379, -1.86612022849465, 0.0, -0.03744508256555311, -0.11082670674753826, -0.06430194592012611, -0.06724795580268082, 0.0, 0.0, 0.0, 0.0, 0.0, -0.08235469786164788))
PRIORS=(0.3286118980169972, 0.1501416430594901, 0.5212464589235127)

def compare(graph,worlds,observer):
    if graph.status!="ok" or not worlds:return {}
    factors={}
    for seat in graph.heard:
        if seat==observer:continue
        x=(1,*graph.vector(seat))
        if len(x)!=len(FEATURES)+1:return {}
        logits=[sum(a*b for a,b in zip(w,x)) for w in WEIGHTS]
        top=max(logits);p=[math.exp(v-top) for v in logits];z=sum(p)
        factors[seat]=tuple(.5*max(-2.,min(2.,math.log(v/z/prior))) for v,prior in zip(p,PRIORS))
    accounts=[a for a in graph.accounts if a.active and not a.conflicts and a.actor!=observer and a.reports]
    values=[]
    for world in worlds:
        v=0.
        for seat,f in factors.items():
            role=world[seat]
            v+=f[CLASSES.index(role if role in CLASSES else "other_good")]
        for a in accounts:
            if world[a.actor]!="seer":continue
            v+=.5 if all((world[t]=="wolf")==(side=="狼人") for t,side,d,i in a.reports) else -.5
        values.append(v)
    top=max(values);weights=[math.exp(v-top) for v in values];den=sum(weights)
    return {s:{r:sum(q for w,q in zip(worlds,weights) if w[s]==r)/den for r in ("wolf","seer","witch","villager")} for s in SEATS}
def context(graph,journal,day,status,trusted_checks=None,max_chars=150):
    # Do not use missing/unrecognized evidence as a rank. A public wolf
    # speech never gets private-world ranking from this module.
    if journal.role=="wolf" and status=="discuss":return ""
    if not graph.accounts and not any(s.kind in ("false_ballot","night_fact_conflict","circular") for s in graph.signals):return ""
    alive=journal.alive(day,status)
    if alive is None:return ""
    if journal.role=="seer" and not isinstance(trusted_checks,dict):trusted_checks={}
    worlds,_,conflicts=journal.possibilities(day-int(status in ("skill","wolf_speech")),trusted_checks)
    if conflicts:return ""
    book=compare(graph,worlds,journal.seat)
    if not book:return ""
    candidates=sorted(alive-{journal.seat})
    if journal.role=="wolf":
        candidates=[s for s in candidates if s!=journal.teammate]
        field="seer";label="神职线索（偏预言家）"
    else:
        field="wolf";label="疑狼软排序"
    ranked=sorted(candidates,key=lambda s:(-book[s][field],s))
    # No hard identity from soft evidence. Near ties abstain.
    if not ranked or (len(ranked)>1 and book[ranked[0]][field]-book[ranked[1]][field]<.08):return ""
    text="【练习数据软比较】"+label+"："+ "、".join(ranked[:3])+"。非认证身份；与其他报验分析共享来源，不重复计权，不覆盖真实技能或合法动作。"
    return text if len(text)<=max_chars else ""
