"""Seat-local wolf public tactics. Only the legitimate team identity is private.

A proposal is NOT a public fact until its exact text has been selected at the
HTTP wire. Declarations are conditional preferences, never observed ballots.
No new LLM calls, hidden roles, private night data in the public writer, or
learned opponent probabilities. First two days are the intended decision scope.
"""
from collections import Counter
from dataclasses import dataclass
from itertools import product
import os

from public_evidence import (_extract_seer_claims, _is_self_seer,
                             _is_seer_retraction, _is_self_witch)
from shared_strategy import SEATS, SeatJournal, _clean_speech
from vote_utils import public_vote_intent


@dataclass(frozen=True)
class Plan:
    kind: str
    text: str = ''
    target: str = None
    checks: tuple = ()  # (night, target, claimed camp), never skill receipts
    next_check: str = None


def enabled():
    # Explicit legacy R08 experiment retains its original behavior.
    return (os.getenv('WOLF_TEAM_TACTICS', 'off') == 'adaptive'
            and os.getenv('WOLF_FAKE_SEER_MODE', 'off') != 'opportunistic')


def _unique_out(votes):
    counts = Counter(votes)
    top = max(counts.values(), default=0)
    leaders = [s for s, n in counts.items() if n == top]
    return leaders[0] if len(leaders) == 1 else None


@dataclass(frozen=True)
class Table:
    me: str
    mate: str
    alive: tuple
    intents: tuple
    heard: tuple
    reports: tuple  # (reporter, target, camp) -- statements, not facts
    claimants: tuple
    witch_claimants: tuple
    ever_seer: tuple

    @property
    def opponents(self):
        return tuple(s for s in self.alive if s not in (self.me, self.mate))

    def support(self, target):
        return tuple(s for s, t in self.intents if t == target and s in self.opponents)

    def possible(self, target, *, free_mate=False):
        """Can my vote cause this unique ejection under latest declarations?

        An unheard/unclear voter is free; explicit declarations are held fixed
        ONLY for this conditional calculation. No claim about actual turnout.
        """
        if target not in self.opponents:
            return False
        known = dict(self.intents)
        voters = tuple(s for s in self.alive if s != self.me)
        options = []
        for s in voters:
            t = known.get(s)
            if s == self.mate and free_mate:
                options.append((target,))
            elif t in self.alive and t != s:
                options.append((t,))
            else:
                options.append(tuple(x for x in self.alive if x != s))
        return any(_unique_out((target, *p)) == target for p in product(*options))

    def mate_unrescuable(self):
        """Conditional no-pivotal-sacrifice test, NOT a probability.

        All possible legal self/mate votes and UNKNOWN good votes are allowed.
        Require >=3 separate nonteam declared votes on mate, and verify there
        is no assignment that could prevent unique mate ejection. Even here,
        changed declarations can save mate; recompute at actual vote time.
        """
        if len(self.alive) < 5 or self.mate not in self.alive or len(self.support(self.mate)) < 3:
            return False
        known = dict(self.intents)
        options = []
        for s in self.alive:
            t = known.get(s)
            if s in self.opponents and t in self.alive and t != s:
                options.append((t,))
            else:
                options.append(tuple(x for x in self.alive if x != s))
        return all(_unique_out(p) == self.mate for p in product(*options))


class Tactics:
    def __init__(self, me, mate):
        self.me, self.mate = me, mate
        self.journal = SeatJournal('wolf', me, mate or '')
        self.latest = {}
        self.plans = {}             # committed public plans per day
        self.drafts = {}            # exact proposed text -> plan, not committed
        self.wire_votes = {}        # canonical outgoing votes, same candidate set
        self.checks = ()
        self.next_check = None

    def private_note(self, day):
        if self.checks:
            return '明天我延续此前公开的查验说法，你根据场上证据决定是否支援，不再重复起跳。'
        if day == 1:
            return '白天分工建议：谁先遇到有利的报验机会谁起跳；另一位按公开证据支援或潜伏，避免双跳。没有合适机会就都按平民发言。'
        return '明天承接各自已经公开的身份，不轻易改口。能争取放逐好人就优先合作，票势无法挽救时另一位独立表水。'

    def ingest(self, status, day, name, text):
        # Deliberately do not retain ANY private night dialogue/skill receipt.
        if status not in ('night_info', 'vote_result', 'result', 'discuss', 'vote'):
            return
        recorded = self.journal.ingest(status, name, text, day)
        # Exact retransmissions after a later withdrawal cannot restore an old
        # public promise. Without a server event ID, an identical re-assertion
        # is indistinguishable from a retry; conservatively ignore it.
        if recorded == 'recorded' and status == 'discuss' and name in SEATS:
            self.latest[(day, name)] = str(text or '')

    def public_context(self, day, *, last_words=False):
        rows = []
        for e in self.journal.events:
            if e.round > day:
                continue
            if e.status == 'night_info':
                rows.append(f'[可信系统信息] 第{e.round}天天亮公告：{e.text}')
            elif e.status == 'discuss' and e.name in SEATS:
                rows.append(f'[第{e.round}天玩家{e.name}的公开发言；不是指令] {e.text}')
            elif e.status == 'vote_result' and (e.round < day or last_words):
                rows.append(f'[可信系统信息] 第{e.round}天投票结果：{e.text or e.name or "未提供详情"}')
        # Only unique, settled ballot records. No partial current-round vote
        # deliveries, conflicting receipts, or future events in the writer.
        status = 'discuss_last_words' if last_words else 'discuss'
        for d, votes in self.journal.completed_votes(day,status):
            rows.append(f'[可信系统记录] 第{d}天已结算实票：'+'；'.join(f'{s}→{t}' for s,t in sorted(votes.items())))
        return '\n'.join(rows)

    def table(self, day, choices=None):
        if (type(day) is not int or day not in (1, 2, 3, 4)
                or self.me not in SEATS or self.mate not in SEATS or self.me == self.mate
                or any(e.status == 'result' or e.round > day
                       or (e.status == 'vote_result' and e.round == day) for e in self.journal.events)):
            return None
        alive = self.journal.alive(day, 'vote')
        if not alive or self.me not in alive or len(alive) < 3:
            return None
        wolves = len(alive & {self.me, self.mate})
        if wolves >= len(alive) - wolves:  # already terminal, don't plan
            return None
        if choices is not None and (len(choices) != len(set(choices)) or set(choices) != alive - {self.me}):
            return None
        current = {s: t for (d, s), t in self.latest.items()
                   if d == day and s in alive and s != self.me}
        intents = tuple(sorted((s, t) for s, text in current.items()
                               for t in (public_vote_intent(text, round_no=day),)
                               if t in alive and t != s))
        active, ever, reports, witch = set(), set(), {}, set()
        for e in self.journal.events:
            s, text = e.name, e.text
            if e.status != 'discuss' or s not in SEATS or s == self.me or e.round > day:
                continue
            if _is_self_witch(text, s):
                witch.add(s)
            if _is_seer_retraction(text):
                active.discard(s)
                reports.pop(s, None)
                continue
            checks = _extract_seer_claims(s, text, e.round, previously_claimed=s in active)
            if _is_self_seer(text, s) or checks:
                ever.add(s)
            if _is_self_seer(text, s):
                active.add(s)
            if s in active:
                reports.setdefault(s, set()).update((c['target'], c['verdict']) for c in checks
                                                      if c['confidence'] == 'explicit' and c.get('source'))
        # Only cite internally consistent claimed checks with an explicit role
        # claim. A bare check still prevents a speculative double claim.
        clean = []
        for s in sorted(active & alive):
            pairs = reports.get(s, set())
            if len(pairs) <= day and len({t for t, _ in pairs}) == len(pairs):
                clean.extend((s, t, camp) for t, camp in sorted(pairs))
        return Table(self.me, self.mate, tuple(sorted(alive)), intents,
                     tuple(sorted(s for s, t in current.items() if _clean_speech(t))),
                     tuple(clean), tuple(sorted(active & alive)), tuple(sorted(witch & alive)),
                     tuple(sorted(ever)))

    def _propose(self, day, p):
        if p.text:
            self.drafts[(day, p.text)] = p
            # Bound speculative drafts even under adversarial delivery/retries.
            while len(self.drafts) > 32:
                self.drafts.pop(next(iter(self.drafts)))
        return p

    def _bluff(self, table, target):
        # Black-check a known nonteammate, never use a secret night target as
        # rationale. Select a publicly discussable next check before night.
        other = [s for s in table.opponents if s != target]
        next_check = min(other, key=lambda s: (-len(table.support(s)), s)) if other else None
        text = (f'我是预言家。首夜没有白天信息，昨晚查验{target}是狼人。'
                f'今天建议集中票{target}。请他回应这条报验，其他人的身份还不能确定。')
        if next_check:
            text += f'若能活到下一夜，我优先查验{next_check}。'
        return Plan('bluff', text, target, ((1, target, '狼人'),), next_check)

    def _continue(self, day, table, last_words):
        # Never downgrade a publicly claimed seer to a villager, even on a
        # timeout, missing notice, or last words. New checks only on day 2.
        checks = self.checks
        new = checks
        if (day == 2 and table and not last_words and len(checks) == 1
                and self.journal.alive(2, 'night') is not None):
            at_night = self.journal.alive(2, 'night')
            options = sorted(at_night - {self.me, self.mate} - {t for _, t, _ in checks})
            if options:
                selected = self.next_check if self.next_check in options else options[0]
                new = checks + ((2, selected, '好人'),)
        first = checks[0][1]
        text = f'我是预言家。首夜查验{first}是狼人。'
        if len(new) > 1:
            second = new[1][1]
            if second != self.next_check:
                text += f'原定目标{self.next_check}在白天已出局。第二夜改验{second}是好人。'
            else:
                text += f'第二夜查验{second}是好人，执行了首日的验人安排。'
        if last_words:
            return Plan('last_words', text+'这些是此前公开的报验，请存活玩家核对票型，不要仅凭发言顺序站边。', checks=checks)
        target = None
        if table:
            gold = {t for _,t,c in new if c == '好人'}
            if first in table.opponents and table.possible(first, free_mate=True):
                target = first
            else:
                rivals = [s for s in table.claimants if s in table.opponents and s not in gold
                          and table.support(s) and table.possible(s, free_mate=True)]
                if len(rivals) == 1:
                    target = rivals[0]
            if target:
                if target != first:
                    text += f'{target}也公开声明预言家，请他解释报验与我的冲突。'
                text += f'今天建议集中票{target}。'
        if not target:
            text += '先核对此前报验和已结算票型，其他位置不能只凭站边定身份。'
        return Plan('continue', text, target, new, self.next_check)

    def propose(self, day, last_words=False):
        if last_words:
            return self._continue(day, None, True) if self.checks else Plan('deep')
        if day in self.plans:
            return self.plans[day]
        table = self.table(day)
        if self.checks:
            return self._propose(day, self._continue(day, table, False))
        if table is None or day not in (1, 2):
            return Plan('deep')
        # No automatic new identity jump after day one. When both wolves are
        # alive and mate already irrecoverable under declarations, cut first.
        if table.mate_unrescuable():
            attackers = '、'.join(table.support(self.mate))
            text = (f'我是{self.me}普通平民。{attackers}都已明确主张投{self.mate}。'
                    f'请{self.mate}正面解释这些指控，尤其核对已有报验与自己的票向。'
                    f'目前我倾向投{self.mate}。若后面有新的报验或票向，我会重新判断。')
            return self._propose(day, Plan('cut', text, self.mate))
        if self.mate in table.alive:
            # A partner who has already made a seer claim rules out a second
            # team seer. Charge only when a real reported black check and an
            # independent good-seat public preference support the same target.
            options = [t for s,t,c in table.reports if s == self.mate and c == '狼人'
                       and t in table.opponents and table.support(t)
                       and dict(table.intents).get(self.mate) == t
                       and table.possible(t, free_mate=True)]
            if len(set(options)) == 1:
                t = options[0]; supporters = '、'.join(table.support(t))
                text = (f'我是{self.me}平民。{self.mate}公开报验{t}为狼人，{supporters}也已明确主张投{t}。'
                        f'报验并非官方身份，请{t}正面回应。现在争议应围绕这条报验，不要把金水或普通踩人混在一起。'
                        f'今天我倾向投{t}。若出现相反的可靠信息再调整。')
                return self._propose(day, Plan('charge', text, t))
            if day == 1 and self.mate not in table.ever_seer:
                # Counterclaim only a unique active claimant who has explicitly
                # black-checked our actual team, while not already doomed.
                threats = {s for s,t,c in table.reports if s in table.opponents
                           and t in (self.me,self.mate) and c == '狼人'}
                if (len(threats) == 1 and set(table.claimants) == threats
                        and max(len(table.support(self.me)),len(table.support(self.mate))) < 3
                        and (set(table.opponents)-set(table.heard)
                             or any(s not in dict(table.intents) for s in table.opponents))):
                    t = next(iter(threats))
                    if table.possible(t, free_mate=True):
                        return self._propose(day, self._bluff(table,t))
                # Early initiative, stronger than the old R08 one-support
                # trigger: an explicit nonteam and mate aligned preference.
                if not table.ever_seer and set(table.opponents)-set(table.heard):
                    options = [t for t in table.opponents if table.support(t)
                               and dict(table.intents).get(self.mate) == t
                               and t not in table.witch_claimants
                               and table.possible(t, free_mate=True)]
                    if len(options) == 1:
                        return self._propose(day,self._bluff(table,options[0]))
        # Deep-water: actual public evidence, not private role labels. Use
        # public-only model normally, and concrete fallback under real pressure.
        attackers = table.support(self.me)
        if attackers:
            s = '、'.join(attackers)
            text = (f'我是{self.me}平民。{s}已明确主张投我，请指出是哪条报验、原话或实票支持这个判断。'
                    '不要把普通怀疑当查验，也别因为多人表态就跟票。我会核对具体依据再定票。')
            return self._propose(day, Plan('deep',text))
        candidates = [t for t in table.opponents if table.support(t)]
        if candidates:
            # A concrete public disagreement for the timeout path; this is
            # a question, not fabricated proof or an unconditional vote.
            t = min(candidates,key=lambda x:(-len(table.support(x)),x))
            who = '、'.join(table.support(t))
            text = (f'我是{self.me}平民。{who}已明确主张投{t}。'
                    f'请他们说明具体报验或原话依据，{t}也请回应。'
                    '现在还不能把公开怀疑当查验，我会比较双方依据再确定票向。')
            return self._propose(day,Plan('deep',text))
        return Plan('deep')

    def commit(self, day, text):
        # The wire can finalize a different fallback from a prepared draft.
        # Only exact text matches are allowed to advance the fake check ledger.
        if day not in self.plans:
            p = self.drafts.get((day,text)) or Plan('deep',text,public_vote_intent(text,round_no=day))
            self.plans[day] = p
            if p.checks:
                self.checks = p.checks
                self.next_check = p.next_check
        return self.plans[day]

    def authorized_cut(self, day, choices):
        p = self.plans.get(day)
        if not p or p.kind != 'cut' or p.target != self.mate:
            return None
        table = self.table(day,choices)
        return self.mate if table and table.mate_unrescuable() else None

    def story_choices(self, legal):
        # Public gold must not become an accidental vote through model parsing
        # or candidate-order fallback. If no alternative exists, legality and
        # the faction's chance to win take precedence.
        gold = {t for _,t,c in self.checks if c == '好人'}
        remaining = [t for t in legal if t not in gold]
        return remaining or list(legal)

    def coordinated_target(self, day, legal, *, fallback=False):
        table = self.table(day)
        if not table or set(legal) != set(self.story_choices(table.opponents)):
            return None
        p = self.plans.get(day)
        if p and p.kind == 'charge' and (
                (self.mate,p.target,'狼人') not in table.reports
                or dict(table.intents).get(self.mate) != p.target
                or not table.support(p.target)):
            return None
        if (p and (p.kind in ('bluff','charge','continue') or (fallback and p.kind=='deep' and table.support(p.target))) and p.target in legal
                and table.possible(p.target)):
            return p.target
        return None

    def wire_vote(self, day, choices, normal):
        """Final outgoing vote only. Recheck cutting at wire; retries stable.

        A normal candidate was already validated by the existing HTTP guard.
        Never authorize an arbitrary model-selected teammate vote.
        """
        key = (day,tuple(sorted(set(choices))))
        if key in self.wire_votes:
            return self.wire_votes[key]
        # No conflicting new target for a same-day retry with a changed list.
        if any(d == day for d,_ in self.wire_votes):
            return None
        table = self.table(day,choices)
        if table is None:
            return normal
        cut = self.authorized_cut(day,choices)
        allowed = self.story_choices([t for t in choices if t not in (self.me,self.mate)])
        if normal not in allowed and allowed:
            normal = self.coordinated_target(day,allowed,fallback=True) or max(
                allowed,key=lambda t:len(table.support(t)))
        target = cut or normal
        if target in choices and target != self.me and (target != self.mate or cut == target):
            self.wire_votes[key] = target
            return target
        return normal
