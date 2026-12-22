"""Wolf source-network strategy: bounded, optional fallback only."""
import os
from dataclasses import dataclass
from shared_strategy import SEATS,_clean_speech
from shared_argument_graph import analyze
from vote_utils import public_vote_intent
from public_evidence import _is_self_witch

def night_enabled():return os.getenv("WOLF_SOURCE_NIGHT","off")=="on"
def day_enabled():return os.getenv("WOLF_SOURCE_DAY","off")=="on"

@dataclass(frozen=True)
class Proposal:
    target:str
    gold:str
    kind:str
    speech:str=""

def _table(journal,me,mate,day,status):
    if journal is None or journal.seat!=me or me not in SEATS or mate not in SEATS or mate==me:
        return None
    if type(day) is not int or not 1<=day<=4:return None
    if any(e.status=="result" or type(e.round) is not int or e.round>day for e in journal.events):
        return None
    if status=="discuss" and any(e.round==day and e.status in ("vote","vote_result") for e in journal.events):
        return None
    if status=="skill" and any(e.round==day and e.status in ("night_info","discuss","vote","vote_result") for e in journal.events):
        return None
    alive=journal.alive(day,status)
    if alive is None or me not in alive or len(alive)<3:return None
    team={me,mate};nw=len(alive&team)
    if nw>=len(alive)-nw:return None
    graph=analyze(journal,day,status)
    if graph.status!="ok":return None
    faults={s.actor for s in graph.signals if s.kind in ("n1_future_reason","night_fact_conflict","false_ballot")}
    # Public "clean" means internally consistent, never a certified role.
    accounts=[a for a in graph.accounts if a.active and a.actor in alive]
    if not accounts:return None
    return alive,team,accounts,faults

def night_proposal(journal,me,mate,day,choices):
    if not night_enabled() or type(day) is not int or day<2:return None
    t=_table(journal,me,mate,day,"skill")
    if t is None:return None
    alive,team,accounts,faults=t
    # Six-seat 2W/4G only. Five living with both wolves is already a
    # one-knife parity opportunity; a lone wolf needs a different endgame
    # value model. Never displace the original fallback in those states.
    if len(alive)!=6 or alive & team != team:return None
    allowed=set(choices)
    if len(allowed)!=len(choices) or allowed!=alive-team:return None
    others=[a for a in accounts if a.actor not in team]
    if len(others)!=1:return None
    a=others[0]
    if a.withdrawn or a.conflicts or a.actor in faults or a.actor not in allowed:return None
    if any((side=="狼人")!=(target in team) for target,side,d,i in a.reports):return None
    gold=sorted({target for target,side,d,i in a.reports if side=="好人" and target in allowed-{a.actor}})
    if not gold:return None
    # A unique living nonteam reporter with a compatible live gold can
    # generate another check. Do not infer witch resources from claims.
    # A publicly declared witch competing for the knife is an abstention
    # rather than a fabricated expected-win comparison.
    if any(e.status=="discuss" and e.name in allowed-{a.actor} and _is_self_witch(e.text,e.name)
           for e in journal.events if e.round<day):return None
    return Proposal(a.actor,gold[0],"source_night")

def day_proposal(journal,me,mate,day):
    if not day_enabled():return None
    t=_table(journal,me,mate,day,"discuss")
    if t is None:return None
    alive,team,accounts,faults=t
    latest={}
    for e in sorted(journal.events,key=lambda e:e.index):
        if e.status=="discuss" and e.round==day and e.name in alive and _clean_speech(e.text):
            latest[e.name]=e.text
    if me in latest:return None
    if not (alive-{me}-set(latest)):return None
    # An independent *public* voter already challenging the source is
    # required. The proposed text is based solely on public facts; hidden
    # teammate information is used only for legal target exclusion.
    options=[]
    for a in accounts:
        if a.actor in team or a.withdrawn or a.actor not in latest:continue
        gold=sorted({target for target,side,d,i in a.reports if side=="好人" and target in alive-{me,a.actor}})
        if not gold:continue
        supporters=sorted(s for s,text in latest.items() if s not in team|{a.actor}
                          and public_vote_intent(text,round_no=day)==a.actor)
        if not supporters:continue
        if any(e.status=="discuss" and e.name==a.actor and _is_self_witch(e.text,e.name) for e in journal.events):continue
        options.append((a.actor,gold[0],supporters[0]))
    if len(options)!=1:return None
    a,g,s=options[0]
    # Conditional source dispute: no fabricated check, no private role
    # disclosure, no claim that a gold report proves its target is a wolf.
    text=(f"{a}此前给{g}报过金水，但报验并不是官方身份。"
          f"假如{a}是悍跳，{g}也不能仅凭这条报验认好。"
          f"{s}已明确提出投{a}，请{a}说明查验顺序和依据。"
          f"我今天倾向投{a}，有可靠反证再改。")
    if len(text)>210 or public_vote_intent(text,round_no=day)!=a:return None
    return Proposal(a,g,"source_day",text)
