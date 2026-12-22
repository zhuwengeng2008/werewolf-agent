"""R18.1: public, seat-local relational observations, not identity scores.

Only completed ballots can support ballot counterfactuals. Speech grammar is
intentionally narrow: unsupported prose is not silently interpreted. Derived
edges reference atomic sources; they are not independent likelihood updates.
No private checks, role memory, model calls or action-selection dependencies.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
import re
import unicodedata

from shared_strategy import SEATS, _settlement
from canonical_evidence import collect
from vote_utils import public_vote_intent
from types import SimpleNamespace

# Full clause matches, not substring keyword mining. Conditional, quoted,
# multi-target, negated and hedged statements are not asserted relations.
_SEAT = r'([1-6]号)'
_PATTERNS = (
    ('support', re.compile(r'我(?:今天|本轮|现在)?(?:明确)?(?:支持|相信|站边|认可)'+_SEAT)),
    ('attack', re.compile(r'我(?:今天|本轮|现在)?(?:明确)?(?:怀疑|不相信|质疑|反对)'+_SEAT)),
    ('support', re.compile(r'我(?:认为|判断)'+_SEAT+r'是好人')),
    ('attack', re.compile(r'我(?:认为|判断)'+_SEAT+r'是狼人')),
    ('protect', re.compile(r'我(?:今天|本轮|现在)?(?:明确)?(?:不投|不出|保护)'+_SEAT)),
    ('intent', re.compile(r'我(?:今天|本轮|这轮|现在)?(?:先|决定|准备|会|要|改)?(?:投票给|投给|投|出)'+_SEAT)),
)
_CRITERIA = re.compile(_SEAT+r'(?:因为)?(站错边|发言前后矛盾|无理由跟票|没有给出理由)(?:[,，]?(?:所以)|[,，])(?:我认为|我判断|我认定|是)?(好人|狼人)')
# An explicit claimed source, not actual hidden knowledge.
_SAVED = re.compile(r'我(?:明确)?知道昨晚女巫(?:救了|救的就是)'+_SEAT)
_SAVING_CLAIM = re.compile(r'我是女巫[,，]昨晚我救了'+_SEAT)
_UNSAFE = re.compile(r'如果|假如|假设|倘若|即使|只要|除非|可能|也许|不确定|据说|例如|比如|引用|[“”「」『』\"‘’]|[?？]')
_ROLE = re.compile(r'我是(?:普通)?平民')
_CANCEL = re.compile(r'我(?:撤回|取消|收回)(?:刚才|之前|此前)?(?:的)?(?:投票|站边|判断|意见|表态)')
# Bound work even if someone supplies a synthetic journal bypassing ingest.
_MAX_ROUND = 4
_MAX_EVENTS = 400
_MAX_PUBLIC_EVENTS = 128
_MAX_CHARS = 4000


@dataclass(frozen=True)
class Atom:
    id: str
    kind: str
    day: int
    actor: str
    target: str
    detail: str
    source: int
    last_source: int


@dataclass(frozen=True)
class Relation:
    kind: str
    actors: tuple
    target: str
    day: int
    sources: tuple
    strength: str  # observed_behavior / weak / conditional; never hard identity
    alternatives: tuple
    counterfactual: tuple = ()  # original target, alternative target, actual exile, alternative exile


@dataclass(frozen=True)
class Report:
    atoms: tuple
    relations: tuple
    complete_ballot_days: tuple
    incomplete_ballot_days: tuple
    status: str


def _clauses(text):
    # Refuse the entire statement when attribution, hypotheticals or quotes
    # are present: splitting across punctuation could promote quoted content.
    if not isinstance(text, str) or len(text) > _MAX_CHARS or _UNSAFE.search(text) or re.search(r"(?:[1-6]号|他|她|对方|别人)(?:刚才|昨天|之前)?(?:说|表示|声称|原话|建议)[：:]",text):
        return ()
    text = unicodedata.normalize('NFKC', text)
    if _UNSAFE.search(text) or re.search(r'(?:[1-6]号|他|她|对方|别人)(?:刚才|昨天|之前)?(?:说|表示|声称|原话|建议)\s*[：:]?', text):
        return ()
    return tuple(s.strip() for s in re.split(r'[。.!！;；\n]', text) if s.strip())


def _winner(votes):
    counts = Counter(votes.values())
    ordered = counts.most_common(2)
    return (ordered[0][0] if ordered and (len(ordered) == 1 or ordered[0][1] > ordered[1][1]) else '')


def analyze(journal, day):
    if type(day) is not int or not 1 <= day <= _MAX_ROUND or journal.seat not in SEATS:
        return Report((), (), (), (), 'unsupported_view')
    # No role/teammate or skill_result used. Current/future ballots and private
    # notices are not even copied into the evidence set.
    events = [e for e in journal.events[-_MAX_EVENTS:]
              if type(e.round) is int and 1 <= e.round <= day and
              (e.status in ('discuss', 'night_info') or
               e.round < day and e.status in ('vote', 'vote_result'))]
    # R17.1 freeze_vote has unique monotonic indexes; reject malformed inputs.
    if len(events) > _MAX_PUBLIC_EVENTS:
        return Report((), (), (), (), 'public_event_budget')
    if len({e.index for e in events}) != len(events):
        return Report((), (), (), (), 'ambiguous_event_ids')
    atoms, relations, seen = [], [], {}
    notices = defaultdict(set)
    for e in events:
        if e.status in ('night_info', 'vote_result'):
            notices[e.round,e.status].add(_settlement(e.status,e.name,e.text))
    def settlement(d, kind):
        values = notices[d,kind]
        return next(iter(values)) if len(values)==1 and None not in values else None
    alive = {}
    living = set(SEATS)
    for d in range(1,day+1):
        dead=settlement(d,'night_info')
        if dead is None or not dead <= living:
            break
        living -= dead
        alive[d]=frozenset(living)
        if d < day:
            exiled=settlement(d,'vote_result')
            if exiled is None or not exiled <= living:
                break
            living -= exiled
    def atomic(kind,e,target='',detail=''):
        key=(kind,e.round,e.name,target,detail)
        if key in seen:
            pos=seen[key]
            a=atoms[pos]
            if a.last_source < e.index:atoms[pos]=replace(a,last_source=e.index)
            return atoms[pos]
        seen[key]=len(atoms)
        a=Atom(f'{e.index}:{kind}:{target}:{detail}',kind,e.round,e.name,target,detail,e.index,e.index)
        atoms.append(a);return a
    def edge(kind, actors, target, d, rows, strength, alternatives, counterfactual=()):
        src=tuple(sorted({a.id for a in rows if a is not None}))
        if src:
            r=Relation(kind,tuple(actors),target,d,src,strength,tuple(alternatives),tuple(counterfactual))
            if r not in relations:relations.append(r)
    # Exclude post-settlement final words, and all speakers not known alive.
    # A late delivered prior-day speech is not reclassified as pre-vote speech.
    closing={d:min(e.index for e in events if e.round==d and e.status=='vote_result')
             for d in range(1,day) if any(e.round==d and e.status=='vote_result' for e in events)}
    opening={d:min(e.index for e in events if e.round==d and e.status=='night_info') for d in alive}
    intents={}; focuses={}; stances=defaultdict(dict); standards=defaultdict(list)
    declared_role={}; publicly_saved=set()
    eligible=[]
    for e in sorted(events,key=lambda e:e.index):
        if e.status!='discuss' or e.name not in alive.get(e.round,()) or e.index<=opening[e.round] or e.index>=closing.get(e.round,float('inf')):
            continue
        # Once a newer day was delivered, late old speeches are omitted from
        # conversational chronology, even though they may be legitimate text.
        if any(p.round>e.round and p.index<e.index and p.status in ('night_info','vote_result') for p in events):continue
        if isinstance(e.text,str) and len(e.text)<=_MAX_CHARS:eligible.append(e)
        clauses=_clauses(e.text)
        # Latest delivery may retract or qualify an earlier vote intention.
        # Do not keep a positive intent if a new speech has no clear intent.
        ik=(e.round,e.name)
        intents.pop(ik,None)
        focuses.pop(ik,None)
        candidates=[]; event_stances=defaultdict(dict)
        if not clauses:stances[ik].clear()
        for clause in clauses:
            if _CANCEL.fullmatch(clause):
                candidates=[];event_stances.clear();stances[ik].clear();continue
            if _ROLE.fullmatch(clause):declared_role[e.name]=atomic('role_claim',e,detail='平民')
            role_match=re.fullmatch(r'我是(女巫|预言家|狼人)',clause)
            m=_SAVING_CLAIM.fullmatch(clause)
            if role_match or m:declared_role[e.name]=atomic('role_claim',e,detail=role_match[1] if role_match else '女巫')
            if re.fullmatch(r'我(?:不是|撤回)(?:平民|女巫|预言家|狼人)(?:身份)?',clause):declared_role.pop(e.name,None)
            if m:publicly_saved.add((e.round,m[1]))
            claimed_role=declared_role.get(e.name)
            save=re.fullmatch(r'(?:我昨晚|昨晚我)救了'+_SEAT,clause)
            if save and claimed_role and claimed_role.detail=='女巫':publicly_saved.add((e.round,save[1]))
            m=_SAVED.fullmatch(clause)
            if m and m[1]!=e.name and claimed_role and claimed_role.detail=='平民' and (e.round,m[1]) not in publicly_saved:
                a=atomic('claimed_saved_knowledge',e,m[1]);edge('source_question',(e.name,),m[1],e.round,[claimed_role,a],'weak',('hidden_witch','guess','missing_public_notice','expression_error','wolf_information'))
            m=_CRITERIA.fullmatch(clause)
            if m and m[1]!=e.name:
                a=atomic('criterion',e,m[1],m[2]+':'+m[3])
                if not any(x.id==a.id for x in standards[e.round,e.name,m[2]]):standards[e.round,e.name,m[2]].append(a)
            for kind,pat in _PATTERNS:
                m=pat.fullmatch(clause)
                if not m or m[1]==e.name or m[1] not in alive[e.round]:continue
                a=atomic(kind,e,m[1])
                if kind=='intent':
                    # Repeated atomic statement can be a restatement, not new evidence.
                    candidates.append(a)
                else:
                    event_stances[m[1]][kind]=a
        for target,observed in event_stances.items():
            if 'attack' in observed and len(observed)>1:stances[ik].pop(target,None)
            else:stances[ik][target]=list(observed.values())[-1]
        if len({a.target for a in candidates})==1:intents[ik]=candidates[-1]
        # Existing R12/R17 bounded preference grammar handles ordinary prose.
        # A recommendation/conditional-free preference is a public focus,
        # NOT a committed ballot or a claim that the proposed seat is a wolf.
        # Preserve strict intent as the same atomic source when both agree.
        if isinstance(e.text,str) and len(e.text)<=_MAX_CHARS:
            focus=public_vote_intent(e.text,round_no=e.round)
            if focus in alive[e.round] and focus!=e.name:
                strict=intents.get(ik)
                if strict and strict.target!=focus:
                    intents.pop(ik,None)
                else:
                    focuses[ik]=strict or atomic('public_focus',e,focus)
            else:
                # Do not retain an apparent commitment when the existing
                # preference parser detects a cancellation or ambiguity.
                intents.pop(ik,None)
    # Reuse canonical report extraction, never reinterpret claims as receipts.
    # Canonical aggregation suppresses withdrawn/multi-role and contradictory
    # check claims. Do not add another probability factor for the same claim.
    # Include even the observer's publicly delivered report as a public claim;
    # actual private confirmed checks remain outside this layer.
    parsed=collect(SimpleNamespace(events=tuple(eligible), seat=None))
    origins={e.index:e for e in eligible}
    claimed=[]
    for claim in parsed.claims:
        if claim.kind!='check_claim' or claim.event_id not in origins:continue
        a=atomic('reported_check',origins[claim.event_id],claim.target,claim.value)
        claimed.append(a)
        edge('claimed_alignment',(claim.speaker,),claim.target,claim.round_number,[a],'weak',('true_check','fake_report','mistaken_claim'))
    # Use only active, non-retracted canonical reports and same-day public
    # preferences. A matching proposal can be good coordination, a wolf rush,
    # a bus or coincidence. It is not an independent likelihood factor.
    for (d,actor),focus in sorted(focuses.items()):
        for (other_day,other),other_focus in sorted(focuses.items()):
            if d==other_day and actor<other and focus.target==other_focus.target:
                edge('shared_public_focus',(actor,other),focus.target,d,[focus,other_focus],'weak',('good_agreement','wolf_rush','wolf_bus','mixed_alignment'))
        for claim in claimed:
            if claim.day>d or claim.actor==actor:continue
            if claim.target==focus.target:
                kind='focus_matches_black_claim' if claim.detail=='狼人' else 'focus_against_gold_claim'
                edge(kind,(actor,claim.actor),focus.target,d,[focus,claim],'weak',('true_report','fake_report','independent_judgment','tactical_alignment'))
            elif claim.actor==focus.target:
                edge('focus_against_reporter',(actor,claim.actor),focus.target,d,[focus,claim],'weak',('genuine_challenge','wolf_attack','wolf_distancing','mistake'))
        previous=focuses.get((d-1,actor))
        if previous and previous.target!=focus.target:
            edge('public_focus_change',(actor,),focus.target,d,[previous,focus],'observed_behavior',('new_information','correction','tactical_shift'))
    for a,b in combinations(claimed,2):
        if a.actor==b.target and b.actor==a.target and a.detail==b.detail=='狼人':
            edge('mutual_black_claim',(a.actor,b.actor),'',max(a.day,b.day),[a,b],'weak',('true_vs_fake','two_false_claims','withdrawal_or_mistake'))
    # Derived views share source IDs, not independent additive evidence.
    for (d,actor),by_target in sorted(stances.items()):
        for target,a in sorted(by_target.items()):
            other=stances.get((d,target),{}).get(actor)
            if actor<target and other:
                if a.kind in ('support','protect') and other.kind in ('support','protect'):
                    edge('mutual_support',(actor,target),'',d,[a,other],'weak',('wolf_cooperation','good_agreement','wolf_protects_good'))
                if a.kind==other.kind=='attack':
                    edge('mutual_attack',(actor,target),'',d,[a,other],'weak',('good_misjudgment','good_vs_wolf','wolf_distancing','wolf_bus'))
            previous=stances.get((d-1,actor),{}).get(target)
            if previous and previous.kind!=a.kind:
                edge('stance_change',(actor,),target,d,[previous,a],'observed_behavior',('new_information','correction','tactical_shift'))
            if previous and previous.kind in ('support','protect') and a.kind in ('support','protect'):
                edge('repeated_support',(actor,),target,d,[previous,a],'weak',('wolf_protection','good_consistency','different_information'))
    for (d,actor,criterion),rows in sorted(standards.items()):
        for a,b in combinations(rows,2):
            if a.target!=b.target and a.detail!=b.detail:
                edge('criterion_asymmetry',(actor,a.target,b.target),'',d,[a,b],'weak',('different_context','unstated_reason','double_standard'))
    complete,incomplete=[],[]
    for d in range(1,day):
        census=alive.get(d); settlement_value=settlement(d,'vote_result')
        if not census or settlement_value is None:
            incomplete.append(d);continue
        rows=defaultdict(dict); invalid=False
        for e in events:
            if e.round!=d or e.status!='vote':continue
            if any(p.round>d and p.index<e.index and p.status in ('night_info','vote_result') for p in events):invalid=True;continue
            if e.index<=opening[d] or e.name not in census or e.text not in census or e.name==e.text:
                invalid=True;continue
            rows[e.name].setdefault(e.text,e)
        # Strong ballot-cost conclusions require ALL living voters and unique
        # targets plus exact agreement with the host's announced settlement.
        if invalid or set(rows)!=set(census) or any(len(v)!=1 for v in rows.values()):
            incomplete.append(d);continue
        votes={s:next(iter(v)) for s,v in rows.items()}
        winner=_winner(votes)
        if settlement_value != (frozenset((winner,)) if winner else frozenset()):
            incomplete.append(d);continue
        complete.append(d)
        ballot={s:atomic('ballot',rows[s][t],t) for s,t in sorted(votes.items())}
        for a,b in combinations(sorted(votes),2):
            if votes[a]==b and votes[b]==a:
                edge('mutual_vote',(a,b),'',d,[ballot[a],ballot[b]],'observed_behavior',('good_misjudgment','wolf_distancing','good_vs_wolf'))
            if votes[a]==votes[b]:
                edge('co_vote',(a,b),votes[a],d,[ballot[a],ballot[b]],'observed_behavior',('good_agreement','wolf_cooperation','mixed_alignment','coincidence'))
        for s,t in sorted(votes.items()):
            intent=intents.get((d,s))
            for target,stance in stances.get((d,s),{}).items():
                if stance.kind not in ('support','protect'):continue
                if target==t:
                    edge('support_then_vote_against',(s,),t,d,[stance,ballot[s]],'observed_behavior',('new_information','correction','tactical_shift'))
                elif target in votes and votes[target]==t:
                    edge('support_and_co_vote',(s,target),t,d,[stance,ballot[s],ballot[target]],'weak',('good_agreement','wolf_cooperation','mixed_alignment'))
            if intent and intent.target!=t:
                edge('intent_ballot_change',(s,),t,d,[intent,ballot[s]],'observed_behavior',('new_information','tactical_shift','mistake'))
            elif not intent and (d,s) in focuses and focuses[d,s].target!=t:
                edge('focus_ballot_difference',(s,),t,d,[focuses[d,s],ballot[s]],'weak',('recommendation_not_commitment','new_information','tactical_shift'))
            if t==winner:
                for alt in sorted(census-{s,t}):
                    changed=dict(votes);changed[s]=alt
                    if _winner(changed)!=winner:
                        edge('pivotal_vote',(s,),t,d,list(ballot.values()),'conditional',('if_target_wolf_cost_to_wolf','if_target_good_cost_to_good','fixed_other_ballots_not_prediction'),(t,alt,winner,_winner(changed)))
                        break
            # If switching to another living player changes the actual
            # plurality result, record the exact counterfactual, not a motive.
            for alt in sorted(census-{s,t}):
                changed=dict(votes);changed[s]=alt
                outcome=_winner(changed)
                if outcome!=winner and t!=winner:
                    edge('alternative_ballot_changes_result',(s,),alt,d,list(ballot.values()),'conditional',('fixed_other_ballots_not_prediction','camp_benefit_depends_on_identity'),(t,alt,winner,outcome))
    return Report(tuple(atoms),tuple(relations),tuple(complete),tuple(incomplete),'ok' if day in alive else 'incomplete_census')
