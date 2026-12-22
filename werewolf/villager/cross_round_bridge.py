"""Villager adapter: conditional report inheritance and defensive coordination."""
import os
from dataclasses import dataclass
from shared_report_ledger import build

def enabled():return os.getenv("VILLAGER_SHARED_BRIDGE","off").strip().lower()=="on"

@dataclass(frozen=True)
class Proposal:
    target:str
    source:str
    checked:str
    day:int
    kind:str
    supporter:str
    def speech(self):
        if self.kind=="live_black":
            return (f"{self.source}第{self.day}天自述验{self.checked}为狼人，尚未证实。"
                    f"上一轮我和{self.supporter}的已结算实票都指向{self.checked}，"
                    f"{self.supporter}这轮仍提议投{self.target}。我今天倾向投{self.target}，有可靠反证再改。")
        return (f"{self.source}第{self.day}天自述验{self.checked}为狼人，尚未证实。"
                f"上一轮{self.checked}已出局，我和{self.supporter}的实票均投他，"
                f"{self.target}投向另一人，本轮又主张投我。{self.supporter}提议投{self.target}。"
                f"我今天倾向投{self.target}，这不是已确认查杀，有可靠反证再改。")

def proposal(ledger,evidence):
    if not enabled() or ledger is None or ledger.day<2 or not ledger.prior_alive:
        return None
    me,day=ledger.me,ledger.day
    alive=set(ledger.alive)
    if set(ledger.heard)!=alive-{me}:return None
    if any(evidence.get(k) for k in ("self_false_target","seer_coherent_targets","seer_tiebreak_target","duel_self_target","split_report_target","vote_double_standards","wolf_targets")):
        return None
    if max(evidence.get("risk_scores",{}).values(),default=0)>=.7:return None
    if evidence.get("crisis_finished"):return None
    votes={s:t for d,s,t in ledger.ballots if d==day-1}
    if len(votes)!=sum(d==day-1 for d,s,t in ledger.ballots):return None
    protected=set(evidence.get("claimed_witches",()))|set(evidence.get("gold_targets",()))
    accounts=[a for a in ledger.accounts if not a.problems and a.reports and
              not any(r.target==me and r.side=="狼人" for r in a.reports)]
    found=[]
    for account in accounts:
        if account.speaker in alive:continue
        for r in account.reports:
            if r.day>=day or r.side!="狼人" or votes.get(me)!=r.target:continue
            # If the reporter was exiled in this same prior vote, its last
            # words could be later than those ballots; never link the two.
            if account.speaker in ledger.prior_exile and r.day==day-1:continue
            if r.target in alive-{me} and r.target not in protected:
                support=[s for s in ledger.support(r.target) if s not in (account.speaker,r.target)
                         and votes.get(s)==r.target]
                if support:
                    found.append(Proposal(r.target,account.speaker,r.target,r.day,"live_black",support[0]))
            if (len(alive) in (3,4) and len(ledger.accounts)==1 and tuple(ledger.prior_exile)==(r.target,)):
                for t in sorted(alive-{me}-protected):
                    if votes.get(t) in (None,r.target) or dict(ledger.intents).get(t)!=me:continue
                    support=[s for s in ledger.support(t) if s!=t and votes.get(s)==r.target]
                    if support:found.append(Proposal(t,account.speaker,r.target,r.day,"divergence",support[0]))
    if len({p.target for p in found})!=1:return None
    return found[0]

def improve(ledger,evidence,old):
    p=proposal(ledger,evidence)
    if p is None or p.target==old:return None
    # Under the actual public declarations, not actual sealed ballots.
    if (ledger.reach(p.target)<ledger.reach(old) or
            (ledger.reach(p.target)==ledger.reach(old) and len(ledger.support(p.target))>len(ledger.support(old)))):
        return p
    return None
