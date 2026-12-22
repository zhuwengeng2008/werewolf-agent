"""Pure stage-bounded public evidence preparation.
No hidden roles, private receipts, model calls or process-global cache.
Original event ordinals are retained for the existing SAG/BAG contracts.
"""
from dataclasses import dataclass
from collections import defaultdict

@dataclass(frozen=True)
class PublicSlice:
    events:tuple
    delayed:frozenset
    groups:tuple
    valid:bool
    def group(self,day,status):
        return next((items for d,s,items in self.groups if d==day and s==status),())

def prepare(journal,day,status):
    ceiling=day-int(status in ("skill","wolf_speech"))
    events=tuple(sorted((e for e in journal.events if type(e.round) is int
        and 1<=e.round<=ceiling and (e.status in ("discuss","night_info")
        or e.status in ("vote","vote_result") and e.round<day)),key=lambda e:e.index))
    if len(events)>128 or len({e.index for e in events})!=len(events):
        return PublicSlice((),frozenset(),(),False)
    max_day=0;delayed=set();groups=defaultdict(list)
    for e in events:
        if e.round<max_day:delayed.add(e.index)
        max_day=max(max_day,e.round)
        groups[e.round,e.status].append(e)
    return PublicSlice(events,frozenset(delayed),tuple((d,s,tuple(v)) for (d,s),v in sorted(groups.items())),True)
