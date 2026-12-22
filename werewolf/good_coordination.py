"""Seat-local first-two-day coordination for seer and witch.

Reuse the villager's exact conditional ballot arithmetic. Testimony is not
truth. No other role's memory, future ballots, or private medicine records.
"""
from dataclasses import dataclass
import os

from public_evidence import (_extract_seer_claims, _is_self_seer,
                             _is_seer_retraction, closed_ballots)
from shared_strategy import SeatJournal, SEATS, ALL_WORLDS
from villager.coordination import build, enrich
from vote_utils import public_vote_intent


def enabled():
    return os.getenv('GOOD_TEAM_COORDINATION', 'on').strip().lower() == 'on'


@dataclass(frozen=True)
class Account:
    speaker: str
    checks: tuple
    problems: tuple
    forced: tuple

    def describe(self):
        return self.speaker + '报验' + '、'.join(t+'为'+v for t,v in self.checks)


@dataclass(frozen=True)
class Council:
    board: object
    accounts: tuple
    active: tuple
    me: str

    def context(self):
        # Board.context is role neutral when refute/common are not populated.
        text = self.board.context()
        for a in self.accounts:
            text += a.describe()+'（玩家声明）。'
            if a.problems:
                text += '该套报验存在：'+'、'.join(a.problems)+'。'
        return text+'报验与真实身份冲突不等于该玩家必是狼；银水不是阵营查验。'

    def rank(self, candidates, plan=None, known_good=()):
        """Only rank candidates already admitted by the role's evidence tier."""
        candidates = tuple(sorted(set(candidates) & (set(self.board.alive)-{self.me})))
        if not candidates:
            return None
        reach = dict(self.board.reach()[0])
        def key(t):
            support = set(self.board.supporters(t))
            return (-reach[t], len(support & set(known_good)), len(support))
        top = max(key(t) for t in candidates)
        winners = [t for t in candidates if key(t) == top]
        # No new support => preserve existing tie break rather than forcing a seat.
        if len(winners) != 1 or not self.board.supporters(winners[0]):
            return plan if plan in candidates else None
        return winners[0]

    def appeal(self, speech, target):
        # The local fallback and final role path may both request an appeal.
        # Never append the same public request twice.
        call = self.board.call(target) if target in self.board.alive and target != self.me else ''
        return speech if call and call in speech else enrich(speech, self.board, target)

    def witch_lead(self, baseline, scores, reasons):
        """Narrow shared-evidence upgrade; never a majority-only switch.

        A false black on our known-good self is a direct refutation of a
        report, not a confirmed wolf. Two feasible truthful accounts can
        have a common *conditional* wolf. Require a non-claimant supporter,
        current reachability and no stronger independent rival evidence.
        """
        possible = [a for a in self.accounts if not a.problems]
        false = [a for a in self.accounts if '与本人确定身份冲突' in a.problems]
        reach = dict(self.board.reach()[0])
        def support(t):
            return reach.get(t) == 0 and any(s not in self.active for s in self.board.supporters(t))
        # Keep old strong evidence, especially private identity contradictions
        # and historical ballot evidence. Plan/suspicions alone are not proof.
        def strong(t):
            return any(not (r.startswith('own_') or r.startswith('public_suspicion_')
                            or r.startswith('conditional_own_') or 'protection' in r)
                       for r in reasons.get(t, ()))
        if len(false) == 1 and support(false[0].speaker):
            target = false[0].speaker
            # A different unverified black report plus our own old speech
            # does not outrank direct self refutation and a better coalition.
            # Preserve independent stronger evidence (other counterclaims,
            # closed ballots, corroborated history); do not break an equally
            # well-supported rival black merely because it is unverified.
            rival = [r for r in reasons.get(baseline, ()) if not
                     (r.startswith(('own_', 'public_suspicion_', 'conditional_own_',
                                    'seer_claim_wolf_by_', 'seer_claim_good_by_', 'implicit_check:'))
                      or 'protection' in r)]
            better_support = len(self.board.supporters(target)) > len(self.board.supporters(baseline))
            if (target == baseline or
                (not rival and (not strong(baseline) or better_support))):
                return target, 'refuted_report'
        # Both accounts must be complete feasible hypotheses. They could both
        # be false; never describe this intersection as a certified identity.
        if len(self.active) == len(possible) == 2:
            common = set(possible[0].forced) & set(possible[1].forced)
            if len(common) == 1:
                target = next(iter(common))
                if support(target) and target in scores and scores[target] > 0:
                    supported_plan = ('own_public_vote_commitment_not_proof' in reasons.get(baseline, ())
                                      and bool(self.board.supporters(baseline)))
                    # Correlated reports (including two wolves coordinating)
                    # are NOT independent confirmation. Do not use a shared
                    # claim alone to overturn an existing supported plan.
                    if target == baseline or (not supported_plan and not strong(baseline) and
                            not any(strong(t) and scores[t] > scores[target] for t in scores if t != target)):
                        return target, 'conditional_common'
        return None, None

    def witch_speech(self, baseline, scores, reasons):
        target, kind = self.witch_lead(baseline, scores, reasons)
        if kind == 'refuted_report':
            text = (f'{target}亲口报验我是狼人，这与我的真实阵营矛盾。'
                    f'报验错误不等于其必是狼，但请先核对这条原话。今天建议投{target}，有可靠反证再改。')
            return self.appeal(text, target)
        if kind == 'conditional_common':
            a,b = self.accounts
            text = (a.describe()+'，'+b.describe()+f'，都只是声明。若至少一套完整报验属实，{target}是共同狼候选。'
                    f'两边也可能都不可信。我今天倾向投{target}，请核对依据，有反证再改。')
            return self.appeal(text, target)
        if len(self.accounts) == 2 and len(self.active) == 2:
            if any(r in ('self_identity_contradiction','counterclaim_witch',
                         'prior_stalemate_corroborated_by_ballots','seer_push_corroborated_by_prior_ballot')
                   for r in reasons.get(baseline, ())):
                return None
            a,b = self.accounts
            text = a.describe()+'，'+b.describe()+'，均未经证实。'
            issue = next((x for x in (a,b) if x.problems), None)
            if issue:
                text += issue.speaker+'的报验存在'+'、'.join(issue.problems)+'，请解释。不能据此认证另一方。'
            else:
                text += '请两位解释验人时间和依据；不能凭先跳、金水或查杀认定真假。'
            text += '好人先围绕同一组具体证据讨论，不盲目分票。'
            return text if len(text)<=210 else None
        return None


class PublicCouncil:
    """One role instance, no global/shared private state. Reset on start."""
    def __init__(self, role):
        self.role = role
        self.journal = None

    def ingest(self, req):
        if req.status == 'start':
            self.journal = SeatJournal(self.role, req.name, '')
        elif self.journal is not None and req.status in ('discuss','vote','vote_result','night_info','result'):
            self.journal.ingest(req.status,req.name,req.message,req.round)

    def recover_identity(self, seat, events=()):
        if seat not in SEATS:
            return False
        old = self.journal
        if old is not None and old.seat not in (None, seat):
            return False
        if old is not None and old.seat == seat:
            return True
        journal = SeatJournal(self.role, seat, "")
        rows = ((e.status,e.name,e.text,e.round) for e in old.events) if old is not None else events
        for status, name, text, day in rows:
            if status in ('discuss','vote','vote_result','night_info','result'):
                journal.ingest(status,name,text,day)
        self.journal = journal
        return True

    def snapshot(self, day, choices=None):
        j = self.journal
        if not enabled() or j is None or type(day) is not int or day not in (1,2):
            return None
        if any(e.status == 'result' or e.round > day or
               (e.status == 'vote_result' and e.round == day) for e in j.events):
            return None
        alive = j.alive(day,'vote')
        if alive is None or j.seat not in alive or len(alive)<3:
            return None
        allowed = sorted(alive-{j.seat})
        if choices is not None and (len(set(choices)) != len(choices) or set(choices)!=set(allowed)):
            return None
        settlements = [(e.round,e.status,e.name,e.text) for e in j.events if e.status in ('night_info','vote_result')]
        speeches = [dict(round=e.round,speaker=e.name,text=e.text) for e in j.events if e.status=='discuss' and e.name in SEATS]
        rounds = {e.round for e in j.events if e.status=='vote_result'}
        ballots = closed_ballots(((e.round,e.name,e.text) for e in j.events if e.status=='vote'),rounds,day)
        board = build(j.seat,day,allowed,settlements,speeches,ballots,{},[])
        if board is None:
            return None
        active = set(); reports = {}
        for e in j.events:
            s = e.name
            if e.status!='discuss' or s not in allowed:
                continue
            if _is_seer_retraction(e.text):
                active.discard(s); reports.pop(s,None); continue
            if _is_self_seer(e.text,s):
                active.add(s)
            for c in _extract_seer_claims(s,e.text,e.round,previously_claimed=s in active):
                if s in active and c['confidence']=='explicit' and c['source']:
                    reports.setdefault(s,{ }).setdefault((c['target'],c['verdict']),e.round)
        worlds = [w for w in ALL_WORLDS if w[j.seat]==self.role and
                  2*sum(w[s]=='wolf' for s in alive)<len(alive)]
        accounts = []
        for s in sorted(active):
            entries = reports.get(s,{})
            if not entries: continue
            checks = tuple(sorted(entries))
            problems = []
            if (j.seat,'狼人') in entries: problems.append('与本人确定身份冲突')
            if any(len({t for (t,v),d in entries.items() if d<=n})>n for n in range(1,day+1)):
                problems.append('报验对象超出已过夜数')
            if any((t,'好人') in entries and (t,'狼人') in entries for t,v in entries):
                problems.append('同一对象前后报验相反')
            matched = [] if problems else [w for w in worlds if w[s]=='seer' and all((w[t]=='wolf')==(v=='狼人') for t,v in checks)]
            if not matched and not problems:problems.append('与自身身份或角色数量不相容')
            forced = tuple(t for t in allowed if matched and all(w[t]=='wolf' for w in matched))
            accounts.append(Account(s,checks,tuple(problems),forced))
        return Council(board,tuple(accounts),tuple(sorted(active)),j.seat)
