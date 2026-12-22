"""Villager v5.2: report-safe checks, coherent seer voting and public-vote audit.

Only public messages and own trusted role are used. Seer statements remain UNVERIFIED.
No opponent hidden roles / replay outcomes are consulted in decisions.
"""
import hashlib
import round_guard as r4
from decision_audit import record_decision
from learned_coordination import decide as learned_vote
import os
import re
import threading
import unicodedata
from collections import Counter, defaultdict

from agent_build_sdk.model.roles import ROLE_VILLAGER
from agent_build_sdk.model.werewolf_model import (
    AgentResp, AgentReq, STATUS_START, STATUS_VOTE_RESULT, STATUS_NIGHT_INFO,
    STATUS_DISCUSS, STATUS_VOTE, STATUS_RESULT, STATUS_NIGHT,
)
from agent_build_sdk.utils.logger import logger
from agent_build_sdk.sdk.role_agent import BasicRoleAgent
from role_memory import isolate_memory
from prompt_runtime import format_prompt
from villager.prompt import DESC_PROMPT, VOTE_PROMPT, GAME_RULE_PROMPT, CLEAN_USER_PROMPT
from vote_utils import (
    parse_vote_choices, extract_vote_target, public_vote_intent, public_vote_focus, is_tied_vote_result, _OTHER_SUBJECT,
)
from public_evidence import (
    _extract_seer_claims, _hide_quoted_reports, _is_self_seer, _is_self_witch,
    _is_seer_retraction, _own_claim_context_is_unsafe, ballot_signals, closed_ballots,
)
from speech_utils import complete_speech
from villager import crisis, report_duel, split_report, coordination, ballot_integrity
from villager import behavior_policy
from villager import cross_round_bridge, argument_policy, unified_policy

_PLAYER = re.compile(r"[1-6]号")
_PUSH = re.compile(
    r"(?:必须(?:先)?投|建议(?:今晚|今天)?(?:先|优先)?(?:投|出)|"
    r"(?:今天|今晚)(?:请)?(?:大家)?(?:全票|统一|集中)?(?:先|优先)?(?:投|出)|"
    r"我(?:更)?倾向(?:先)?(?:投|出)|"
    r"我(?:先|暂先|优先|准备|决定|会|要|更倾向先)?(?:投票给|投给|投|票给)|我(?:要)?出票(?:给)?|"
    r"优先投|先出|直接投|投给)\s*([1-6]号)"
)
_ROLE_REASON_CUE = re.compile(r"(?:最像|像个|像是|像)\s*(?:个)?\s*(?:神职|女巫|预言家).{0,12}(?:先出|出掉|投|票)|(?:先出|出掉|投)\s*.{0,14}(?:最像|像个)\s*(?:神职|女巫|预言家)")
_POSTMORTEM_CUE = re.compile(r"(?:若|如果|即使|就算).{0,9}(?:真|真的)?女巫.{0,28}(?:后面|之后|后续|以后).{0,14}(?:毒|用药)")
_ELIMINATION = re.compile(r"((?:[1-6]号\s*[、，,和及]?\s*){1,6})(?:被|均|都|已|被投票)?\s*(?:出局|死亡|被刀|被杀|被击杀)")
_BLAME_CUE = re.compile(r"(?:不跟查杀|无视查杀|不信查杀|反而|攻击|带节奏|"
                       r"像狼|狼面|像是狼|倒钩|背刺|借机出|投预言家像狼)")
_REPORT_PREFIX = re.compile(r"(?:[1-6]号|他|她|别人|有人)\s*(?:说|表示|认为|声称|告诉)\s*[:：]?")


def _norm(text):
    return unicodedata.normalize("NFKC", str(text or ""))


def _log(message):
    # Works with the installed SDK logger as well as ordinary stdlib logging.
    logger.warning(message)


def _visible_speech_risks(choices, pushes, witch_claims, me, speeches, round_no=None, out_players=()):
    """Small publicly justified *suspicion* signals; no hidden-role oracle.

    A witch declaration is not proof. The costly risk is repeatedly asking to
    execute someone specifically *because* they may be a power role, or claiming
    that an executed witch can later use poison to prove the claim.
    """
    scores = {name: 0.0 for name in choices}
    reasons = {name: [] for name in choices}
    claimants = {c['speaker'] for c in witch_claims if c.get('speaker') not in out_players}
    # One vote push per speaker, target and round; repeated host deliveries do
    # not multiply the evidence.
    grouped = {}
    for push in pushes:
        if push.get('speaker') == me or push.get('speaker') in out_players:
            continue
        if round_no is not None and push.get('round') != round_no:
            continue
        grouped[(push.get('speaker'), push.get('target'), push.get('round'))] = push
    by_target = defaultdict(set)
    for sp, target, _ in grouped:
        by_target[target].add(sp)
    latest_speeches = {}
    for item in speeches:
        latest_speeches[(item.get('speaker'), item.get('round'))] = str(item.get('text') or '')
    for speaker, target, round_no in grouped:
        if speaker not in scores:
            continue
        text = latest_speeches.get((speaker, round_no), '')
        if target == me:
            # Being accused is evidence to examine, not proof that the accuser
            # is a wolf. Tentative suspicions receive a smaller weight.
            delta = 0.4 if re.search(r"(?:推断而非查杀|非查杀|暂建议|并非查杀)", text) else 0.85
            scores[speaker] += delta
            reasons[speaker].append('主张投已知为平民的自己（仅弱证据）')
        if target in claimants and speaker != target:
            scores[speaker] += 0.65
            reasons[speaker].append('要求处决公开自称女巫者（身份尚未核实）')
            if len(by_target[target]) >= 2:
                scores[speaker] += 0.55
                reasons[speaker].append('至少两名玩家共同针对同一自称女巫者（不能据此定狼）')
            if _ROLE_REASON_CUE.search(text):
                scores[speaker] += 2.3
                reasons[speaker].append('将「可能是神职」本身作为处决理由')
            if (_POSTMORTEM_CUE.search(text)
                    and not re.search(r"(?:不能|无法|不可能|不会|没法).{0,5}(?:毒|用药|发言)", text)):
                scores[speaker] += 1.8
                reasons[speaker].append('暗示被放逐的女巫之后还能用药（遗言不等于能用药）')
            # Explicitly taking another attacker's lead is weak supporting
            # evidence only; independent agreement among villagers is possible.
            if re.search(r"[1-6]号.{0,10}(?:质疑|说法|分析).{0,13}(?:接受|认同|同意|赞成)", text):
                scores[speaker] += 0.2
                reasons[speaker].append('附和他人的投票理由')
    return scores, reasons


def _extract_pushes(speaker, message, round_no):
    if not _PLAYER.fullmatch(str(speaker or "")):
        return []
    text = _hide_quoted_reports(message)
    found = []
    for match in _PUSH.finditer(text):
        before = text[max(0, match.start() - 20):match.start()]
        if _own_claim_context_is_unsafe(text, match.start()):
            continue
        # "如果他是真预言家，今天就投1号" is not an unconditional vote plan.
        clause = re.split(r"[。.!！?？;；\n]", text[:match.start()])[-1]
        if re.search(r"(?:如果|假如|假设|倘若|倘使|万一|若)\s*.{0,55}$", clause):
            continue
        if re.search(r"(?:不|别|不要|不能|勿|禁止|反对)\s*$", before):
            continue
        subject = re.split(r"[,，;；:]", clause)[-1]
        if not match.group(0).startswith("我") and _OTHER_SUBJECT.search(subject):
            continue
        candidate = match.group(1)
        record = {"speaker": speaker, "target": candidate, "round": round_no}
        if record not in found:
            found.append(record)
    return found[:8]


def _public_vote_double_standards(choices, speeches, observed_votes, round_no,
                                  me, seer_roles=(), seer_checks=(), out_players=()):
    """Flag criticizing a *verified prior vote* that the accuser also cast.

    Both sides' vote targets must come from host-delivered public vote events,
    not player descriptions. Mere co-voting is NOT wolf evidence: the signal
    requires the accuser to use that shared action against another player.
    A false/conditional quotation and missing host votes produce no signal.
    """
    scores = {seat: 0.0 for seat in choices}
    reasons = {seat: [] for seat in choices}
    examples = {}
    if type(round_no) is not int:
        return scores, reasons, examples
    # Criticizing a shared vote only has extra force when the target had
    # already publicly claimed a concrete seer check. That claim remains
    # UNVERIFIED: it is an evidentiary premise, not a secret-role lookup.
    eligible_seer_votes = {
        (role.get('speaker'), role.get('round'), check.get('round'))
        for role in seer_roles for check in seer_checks
        if (role.get('speaker') == check.get('speaker')
            and type(role.get('round')) is int and type(check.get('round')) is int)
    }
    latest = {}
    for speech in speeches:
        if speech.get('round') == round_no:
            latest[speech.get('speaker')] = _hide_quoted_reports(speech.get('text'))
    by_vote = defaultdict(set)
    for vote in observed_votes:
        rnd, voter, target = vote.get('round'), vote.get('voter'), vote.get('target')
        if type(rnd) is int and 0 < rnd < round_no and _PLAYER.fullmatch(str(voter or '')):
            if _PLAYER.fullmatch(str(target or '')):
                by_vote[(rnd, target)].add(voter)
    for speaker, text in latest.items():
        if speaker not in scores or speaker == me or speaker in out_players:
            continue
        for accused in choices:
            if accused == speaker:
                continue
            for (previous_round, past_target), voters in by_vote.items():
                if speaker not in voters or accused not in voters:
                    continue
                if not any(seat == past_target and role_round <= previous_round
                           and check_round <= previous_round
                           for seat, role_round, check_round in eligible_seer_votes):
                    continue
                # Require an actual accusation about the same *specific* vote.
                # Constrain to one clause to avoid borrowing anger from an
                # unrelated player's quoted or hypothetical behavior.
                for clause in re.split(r'[。.!！?？;；\n]', text):
                    if not _BLAME_CUE.search(clause):
                        continue
                    if _REPORT_PREFIX.match(clause.lstrip()):
                        continue
                    if re.search(r'(?:不能|不要|不应|不该|不足以|无法|别).{0,20}'
                                 r'(?:仅凭|因为|因|据此|用|凭).{0,15}'
                                 r'(?:投票|投|定狼|怀疑)', clause):
                        continue
                    if re.search(r'(?:如果|假如|假设|倘若|可能会).{0,28}'
                                 + re.escape(past_target), clause):
                        continue
                    link = (re.escape(accused) + r'.{0,85}'
                            + r'(?:投(?:票给|给)?|票(?:投给)?|出)' + r'\s*'
                            + re.escape(past_target))
                    if not re.search(link, clause):
                        continue
                    scores[speaker] = 3.0
                    reasons[speaker] = [f'批评{accused}第{previous_round}轮投{past_target}，'
                                        f'但自己当轮实际也投{past_target}（质疑双重标准，不是身份定论）']
                    examples[speaker] = (accused, previous_round, past_target)
                    break
                if speaker in examples:
                    break
            if speaker in examples:
                break
    return scores, reasons, examples


def _parse_eliminated(message, name=None):
    text = _norm(message)
    if "平票" in text or "无人出局" in text or "平安夜" in text:
        return []
    players = []
    for match in _ELIMINATION.finditer(text):
        for n in _PLAYER.findall(match.group(1)):
            if n not in players:
                players.append(n)
    if _PLAYER.fullmatch(str(name or "")) and "出局" in text and name not in players:
        players.append(name)
    return players


# Weak, chronological clue for ambiguous day-one emergency voting only.
# A guessed knife victim later repeated by an unverified witch is not proof:
# anyone can guess, and two wolves can coordinate. Never authenticate either.
_EARLY_SAVED = re.compile(
    r"(?:平安夜(?:说明|意味着)|(?:昨晚|首夜)(?:应该|可能|大概率|很可能|看起来)?)"
    r"\s*(?:是)?([1-6]号)\s*(?:大概率|很可能|可能|应该|确实)?(?:是)?被女巫(?:救|保)")
_WITCH_SAVED = re.compile(r"(?:昨晚|昨夜|首夜|第一晚|第一夜)\s*(?:我|本人)\s*(?:用解药)?救(?:了|的(?:人)?是|的是|下了)?\s*([1-6]号)")


def _early_save_clue(speeches, me, choices, peace):
    if not peace:
        return None
    rows = [r for r in speeches if r.get('round') == 1 and str(r.get('text') or '').strip()]
    if not rows:
        return None
    first = rows[0]; speaker = first['speaker']
    if speaker == me or speaker not in choices or _is_self_witch(first['text'],speaker):
        return None
    text = _hide_quoted_reports(first['text'])
    guessed = {m[1] for m in _EARLY_SAVED.finditer(text)
               if not _own_claim_context_is_unsafe(text,m.start())}
    if len(guessed) != 1:
        return None
    saved = next(iter(guessed))
    witches = {r['speaker'] for r in rows if _is_self_witch(r['text'],r['speaker'])}
    if len(witches) != 1 or speaker in witches:
        return None
    witch = next(iter(witches))
    claims = set()
    for row in rows[1:]:
        if row['speaker'] == witch and _is_self_witch(row['text'],witch):
            text = _hide_quoted_reports(row['text'])
            claims.update(m[1] for m in _WITCH_SAVED.finditer(text)
                          if not _own_claim_context_is_unsafe(text,m.start()))
    return (speaker, saved, witch) if claims == {saved} else None


def _seer_evidence(claims, roles, my_name, choices, out_players, retractions=()):
    """Compute only public/provisional claim status; no role is verified from chat."""
    # Do not erase a claimant's *historical public testimony* merely because
    # the claimant died. Death is not a verification of that testimony.
    names = [r["speaker"] for r in roles]
    speakers = sorted(set(names))
    contradictions = {r["speaker"] for r in retractions}
    by_sp = defaultdict(dict)
    for c in claims:
        sp, target, side = c["speaker"], c["target"], c["verdict"]
        old = by_sp[sp].get(target)
        if old is not None and old != side:
            contradictions.add(sp)
        by_sp[sp][target] = side
        if target == my_name and side == "狼人":
            contradictions.add(sp)  # Own trusted role is good; impossible as a true check.
    # A seer has at most one check per elapsed night. Duplicate/repeated
    # historical reports do not consume another check. Do not count implicit
    # remarks, future plans, or quoted speech (filtered by the parser).
    for sp in speakers:
        explicit = [c for c in claims if c["speaker"] == sp
                    and c.get("confidence") == "explicit"
                    and type(c.get("round")) is int and c["round"] >= 1]
        for day in sorted({c["round"] for c in explicit}):
            if len({c["target"] for c in explicit if c["round"] <= day}) > day:
                contradictions.add(sp)
                break
    eligible = [sp for sp in speakers if sp not in contradictions]
    lone = eligible[0] if len(speakers) == 1 and len(eligible) == 1 else None
    if lone and not any(c["speaker"] == lone for c in claims):
        lone = None  # Role-only, no check -> not privileged.
    wolf_targets = []
    gold_targets = []
    if lone:
        for c in claims:
            if (c["speaker"] == lone and c["verdict"] == "狼人"
                    and c["target"] in choices and c["target"] != my_name
                    and c["target"] not in wolf_targets):
                wolf_targets.append(c["target"])
            if (c["speaker"] == lone and c["verdict"] == "好人"
                    and c["target"] in choices and c["target"] != my_name
                    and c["target"] not in gold_targets):
                gold_targets.append(c["target"])
    return {"claimants": speakers, "contradictions": sorted(contradictions),
            "lone_plausible_seer": lone, "wolf_targets": wolf_targets,
            "gold_targets": gold_targets}


def _seer_tiebreak_target(round_no, me, choices, seer, claims, pushes, votes):
    """A fresh report about ourselves can anchor a repeated, observable vote split."""
    if (type(round_no) is not int or round_no < 2 or seer not in choices
            or not any(c["speaker"] == seer and c["round"] == round_no
                       and c["target"] == me and c["verdict"] == "好人" for c in claims)):
        return None
    gold = {c["target"] for c in claims if c["speaker"] == seer and c["verdict"] == "好人"}
    recommendations = {p["target"] for p in pushes if p["speaker"] == seer and p["round"] == round_no}
    if len(recommendations) != 1:
        return None
    target = next(iter(recommendations))
    if target not in choices or target == seer or target in gold:
        return None
    prior = {v["voter"]: v["target"] for v in votes if v["round"] == round_no - 1}
    if prior.get(seer) != target or prior.get(target) != seer:
        return None
    tally = Counter(prior.values())
    if tally[seer] != tally[target] or tally[target] != max(tally.values()):
        return None
    current = {p["speaker"]: p["target"] for p in pushes if p["round"] == round_no}
    backed = any(speaker not in (me, seer, target) and speaker in choices
                 and previous == target and current.get(speaker) == target
                 for speaker, previous in prior.items())
    return target if backed else None


def _day_one_claim_view(me, round_no, choices, claims, roles, retractions,
                        speeches, outs, opening_seen, finished):
    """One local, read-only first-day claim view. Opt-in grammar is confined
    to explicit first-person complete reports in the same public delivery.
    No promotion to trusted roles or persistent/shared claims. Keep old view
    outside a two-live-claimant, single-distinct-check comparison.
    """
    if (round_no != 1 or not opening_seen or finished or not _PLAYER.fullmatch(me or "")
            or me in outs or me in choices or retractions):
        return claims, roles, False
    roles_out = list(roles)
    reports = list(claims)
    active = {r["speaker"] for r in roles}
    seen = {(c["speaker"], c["target"], c["verdict"], c.get("confidence")) for c in claims}
    added = False
    for row in speeches:
        speaker, text = row["speaker"], row.get("text") or ""
        if (row.get("round") != 1 or speaker == me or speaker in outs
                or len(text) >= 500 or not _PLAYER.fullmatch(speaker or "")
                or not _is_self_seer(text, speaker, compact=True)):
            continue
        fresh = _extract_seer_claims(speaker, text, 1, compact=True)
        if not fresh or any(c.get("confidence") != "explicit" for c in fresh):
            continue
        if speaker not in active:
            active.add(speaker)
            roles_out.append({"speaker": speaker, "round": 1})
            added = True
        for c in fresh:
            key = (speaker, c["target"], c["verdict"], c.get("confidence"))
            if key not in seen:
                reports.append(c)
                seen.add(key)
                added = True
    if (not added or len(active) != 2 or not active <= set(choices)
            or any(c["speaker"] not in active for c in reports)):
        return claims, roles, False
    for speaker in active:
        checks = {(c["target"], c["verdict"]) for c in reports
                  if c["speaker"] == speaker and c.get("confidence") == "explicit"}
        if len(checks) != 1:
            return claims, roles, False
    return reports, roles_out, True


class VillagerAgent(BasicRoleAgent):
    def __init__(self, model_name):
        super().__init__(ROLE_VILLAGER, model_name=model_name)
        self.memory = isolate_memory(self.memory)
        self._lock = threading.RLock()
        self.game_epoch = 0
        self._ensure_memory()

    def reset_game(self):
        with self._lock:
            self.game_epoch += 1
            self.memory.clear()
            self._ensure_memory()

    def review_speech(self, day, text, epoch):
        with self._lock:
            if self.game_epoch != epoch or type(day) is not int:
                return text
            me = self._name()
            out = set(self.memory.load_variable("known_out_players") or ())
            if me in out or me not in r4.SEATS:
                return text
            events = self.memory.load_variable("public_speeches") or []
            if re.search(r"归票|强推|带节奏", text):
                fix = r4.correction(events, me, day, out, text)
                if fix:
                    speech = fix.speech
                    if fix.proposal:
                        # This is a proposed correction of a false premise,
                        # not a vote commitment. Reuse the actual role policy
                        # and let stronger evidence veto the proposed vote.
                        allowed = sorted(r4.SEATS - out - {me})
                        try:
                            _, evidence, pushes = self._state(day, allowed)
                            baseline, reason = self._decide_vote(
                                None, allowed, evidence, pushes, me, None,
                                decision_round=day)
                            chosen = baseline
                            # Only propose a different target in the old
                            # weak/no-evidence fallback regimes. An existing
                            # strong target, claim or independent policy
                            # decision must never be displaced by this repair.
                            weak = {"stable_legal_last_resort_no_evidence",
                                    "soft_gold_avoidance_no_model",
                                    "public_evidence_fallback"}
                            scores = evidence.get("risk_scores") or {}
                            protected = (set(evidence.get("gold_targets") or ())
                                         | set(evidence.get("provisional_good") or ())
                                         | set(evidence.get("claimants") or ())
                                         | set(evidence.get("claimed_witches") or ()))
                            anchors = ("self_false_target", "seer_coherent_targets",
                                       "seer_tiebreak_target", "duel_self_target",
                                       "split_report_target", "vote_double_standards",
                                       "wolf_targets", "stale_public_plan",
                                       "contested_anchor_alternative")
                            if (baseline != fix.proposal and reason in weak
                                    and baseline in allowed and fix.proposal not in protected
                                    and not any(evidence.get(k) for k in anchors)
                                    and max(scores.values(), default=0.0) < 1.5
                                    and scores.get(baseline, 0.0) - scores.get(fix.proposal, 0.0) < 0.7):
                                chosen, reason = self._decide_vote(
                                    None, allowed, evidence, pushes, me, fix.proposal,
                                    decision_round=day)
                            if chosen == fix.proposal and chosen in allowed:
                                speech += f"我先投{chosen}。"
                                _log(f"[R4-ATTRIBUTION-PLAN] target={chosen} source={reason}")
                        except Exception as exc:
                            _log(f"[R4-ATTRIBUTION-PLAN-SKIP] type={type(exc).__name__}")
                    _log("[R4-ORIGINAL] personal vote distinguished from group call")
                    text = speech
            if r4.self_error(text, me):
                return f"我是{me}。我先回应自己的争议，请把玩家的报验和实际投票分开核对。"
            text = r4.roster(text, me, out)
            if r4.trial() and not public_vote_intent(text, round_no=day):
                focus = public_vote_focus(text, round_no=day)
                # A real prior ballot is stronger than an unverified account
                # of that ballot. Ask for the missing explanation by name.
                votes = self.memory.load_variable("observed_votes") or []
                if day > 1 and focus and "改判条件" in text and "票型" in text:
                    _, ev, _ = self._state(day, sorted(r4.SEATS - out - {me}))
                    scores = ev.get("risk_scores") or {}
                    leaders = [p for p,v in scores.items() if v > 0 and v == max(scores.values())]
                    if len(leaders) == 1 and leaders[0] != focus and leaders[0] not in out:
                        lead = leaders[0]
                        rows = [r for r in votes if r.get("round")==day-1 and r.get("voter")==lead]
                        if len(rows)==1 and rows[0].get("target") in out:
                            other = rows[0]["target"]
                            return (f"我是{me}。按已收到的出局公告，场上还有{'、'.join(sorted(r4.SEATS-out))}。"
                                    f"{lead}上轮投了{other}，现在{other}已出局。请{lead}说清当时的理由还成立吗？"
                                    f"对{focus}的质疑也要结合他的回应来听。我先投{lead}，听完解释再复核。")
            return text

    def _ensure_memory(self):
        defaults = {
            "name": "", "public_seer_claims": [], "seer_role_claims": [], "seer_retractions": [],
            "settled_vote_rounds": [], "witch_role_claims": [], "public_speeches": [], "vote_cache": {},
            "public_vote_pushes": [], "observed_votes": [], "known_out_players": [],
            "vote_round": None, "speech_plan": None, "speech_seer_basis": None, "tied_vote_rounds": [],
            "opening_night_seen": False, "opening_peace": False,
            "crisis_settlements": [], "crisis_finished": False,
        }
        for key, value in defaults.items():
            if not self.memory.has_variable(key):
                self.memory.set_variable(key, value.copy() if isinstance(value, (list, dict)) else value)

    def _name(self):
        self._ensure_memory()
        return self.memory.load_variable("name") or ""

    def _append_unique(self, field, entries, maximum):
        if not entries:
            return
        old = list(self.memory.load_variable(field) or [])
        for item in entries:
            if item not in old:
                old.append(item)
        self.memory.set_variable(field, old[-maximum:])

    def _on_player_speech(self, speaker, message, round_no):
        # A checked role statement may be followed by a separate check report.
        # A later retraction invalidates the role privilege rather than silently
        # continuing to treat that speaker as the lone plausible seer.
        prior = self.memory.load_variable("seer_role_claims") or []
        retractions = self.memory.load_variable("seer_retractions") or []
        role = _is_self_seer(message, speaker)
        retracted = _is_seer_retraction(message)
        if role:
            self._append_unique("seer_role_claims", [{"speaker": speaker, "round": round_no}], 20)
            _log(f"[VILLAGER-SEER-ROLE] round={round_no!r} speaker={speaker!r} unverified=True")
        if retracted:
            self._append_unique("seer_retractions", [{"speaker": speaker, "round": round_no}], 16)
            _log(f"[VILLAGER-SEER-RETRACTION] round={round_no!r} speaker={speaker!r}")
        prior_self_claim = any(entry.get("speaker") == speaker for entry in prior)
        known_retraction = retracted or any(entry.get("speaker") == speaker for entry in retractions)
        if _is_self_witch(message, speaker):
            self._append_unique("witch_role_claims", [{"speaker": speaker, "round": round_no}], 16)
            _log(f"[VILLAGER-WITCH-CLAIM] round={round_no!r} speaker={speaker!r} verified=False")
        self._append_unique("public_speeches", [{"speaker": speaker, "round": round_no,
                                                    "text": str(message or '')[:500]}], 36)
        claims = _extract_seer_claims(speaker, message, round_no,
                                       previously_claimed=(role or prior_self_claim) and not known_retraction)
        self._append_unique("public_seer_claims", claims, 24)
        for c in claims:
            _log(f"[VILLAGER-SEER-CLAIM] round={round_no!r} speaker={speaker!r} "
                 f"target={c['target']!r} verdict={c['verdict']!r} verified_by_system=False")
        pushes = _extract_pushes(speaker, message, round_no)
        intent = public_vote_intent(message, round_no=round_no)
        if intent and intent != speaker:
            pushes = [{"speaker": speaker, "target": intent, "round": round_no}]
        # A new speech from the same seat supersedes its earlier declaration
        # for this round. Do not count both sides of a change or withdrawal.
        previous = self.memory.load_variable("public_vote_pushes") or []
        self.memory.set_variable("public_vote_pushes", [p for p in previous
                                 if (p["speaker"], p["round"]) != (speaker, round_no)])
        self._append_unique("public_vote_pushes", pushes, 36)

    def _seer_plan_status(self, round_no, choices, me, claims, roles, retractions,
                          outs, current_explicit):
        """Invalidate only the old sole-claim premise, not authenticate its rival.

        This is deliberately separate from the general vote weights. A weak
        emergency alternative requires two live competing claimants, a specific
        self-consistent report, and reciprocal current explicit preferences.
        """
        basis = self.memory.load_variable("speech_seer_basis")
        if (not basis or type(round_no) is not int or basis[0] != round_no
                or basis[2] not in choices):
            return None, None
        _, origin, target = basis
        def visible(rows):
            return [row for row in rows if type(row.get("round")) is int
                    and row["round"] <= round_no]
        claims, roles, retractions = map(visible, (claims, roles, retractions))
        state = _seer_evidence(claims, roles, me, choices, set(outs), retractions)
        contradictions = set(state["contradictions"])
        live = set(state["claimants"]) - set(outs)
        rivals = live - contradictions - {origin}
        if not rivals and origin not in contradictions:
            return None, None
        alternative = None
        if (len(live) == 2 and len(rivals) == 1 and origin in live - contradictions
                and origin in choices and target not in live):
            rival = next(iter(rivals))
            if (any(c["speaker"] == rival and c["target"] == me
                    and c["verdict"] == "好人" for c in claims)
                    and any(c["speaker"] == origin and c["target"] == target
                            and c["verdict"] == "狼人" for c in claims)
                    and current_explicit.get(origin) == target
                    and current_explicit.get(rival) == origin
                    and current_explicit.get(target) == origin):
                alternative = origin
        return target, alternative

    def _settled_records(self, before):
        return ballot_integrity.settled_records(
            self.memory.load_variable("observed_votes") or (),
            self.memory.load_variable("crisis_settlements") or (), before)

    def audit_final_ballot_speech(self, speech, round_no, game_epoch):
        # Verify against actual received facts under the same role/game lock.
        # No guard for last words or stale/cross-game responses.
        with self._lock:
            if game_epoch != self.game_epoch or type(round_no) is not int:
                return
            self._ensure_memory()
            me = self._name()
            if me in (self.memory.load_variable("known_out_players") or ()):
                return
            if round_no in (self.memory.load_variable("settled_vote_rounds") or ()):
                return
            days = ballot_integrity.contradictory_days(speech, me, round_no, self._settled_records(round_no))
            if days:
                _log(f"[VILLAGER-BALLOT-FACT-MISMATCH] round={round_no} prior_rounds={days!r} shadow=True")

    def _state(self, round_no, choices=()):
        self._ensure_memory()
        me = self._name()
        claims = list(self.memory.load_variable("public_seer_claims") or [])
        roles = list(self.memory.load_variable("seer_role_claims") or [])
        retractions = list(self.memory.load_variable("seer_retractions") or [])
        pushes = list(self.memory.load_variable("public_vote_pushes") or [])
        witches = list(self.memory.load_variable("witch_role_claims") or [])
        speeches = list(self.memory.load_variable("public_speeches") or [])
        outs = list(self.memory.load_variable("known_out_players") or [])
        def visible(rows):
            if type(round_no) is not int:
                return rows
            return [row for row in rows if type(row.get("round")) is int and row["round"] <= round_no]
        claims, roles, retractions, pushes, witches, speeches = map(
            visible, (claims, roles, retractions, pushes, witches, speeches))
        claims, roles, expanded_claim_view = _day_one_claim_view(
            me, round_no, choices, claims, roles, retractions, speeches, set(outs),
            self.memory.load_variable("opening_night_seen"), self.memory.load_variable("crisis_finished"))
        evidence = _seer_evidence(claims, roles, me, choices, set(outs), retractions)
        evidence["expanded_claim_view"] = expanded_claim_view
        active_claimants = set(evidence["claimants"]) - {row["speaker"] for row in retractions} - set(outs)
        evidence["self_false_claimants"] = sorted({c["speaker"] for c in claims
            if c["speaker"] in active_claimants and c["speaker"] in choices
            and c.get("confidence") == "explicit" and c["target"] == me and c["verdict"] == "狼人"})
        heard = {row["speaker"] for row in speeches if row.get("round") == round_no
                 and row["speaker"] != me and str(row.get("text") or "").strip()}
        evidence["missing_speech_candidates"] = sorted(set(choices) - heard)
        evidence["incomplete_first_day_claim"] = bool(
            round_no == 1 and self.memory.load_variable("opening_night_seen")
            and evidence["lone_plausible_seer"] and evidence["missing_speech_candidates"])

        lone = evidence['lone_plausible_seer']
        # A single, not-contradicted claimant both reported a wolf check AND
        # explicitly called for that same vote in this round. This is stronger
        # than a free-standing role claim or an unrelated vote recommendation.
        focused = sorted({c['target'] for c in claims
                          if c.get('speaker') == lone and c.get('verdict') == '狼人'
                          and c.get('target') in choices
                          and any(p.get('speaker') == lone
                                  and p.get('target') == c.get('target')
                                  and p.get('round') == round_no
                                  for p in pushes)})
        evidence['seer_coherent_targets'] = focused if len(focused) == 1 else []
        evidence['seer_public_support'] = bool(len(focused) == 1 and any(
            p['target'] == focused[0] and p['speaker'] not in (me,lone,focused[0])
            and p['speaker'] in choices and p['round'] == round_no for p in pushes))
        evidence["claimed_witches"] = sorted({r["speaker"] for r in witches
                                               if r.get("speaker") not in outs})
        risk_scores, risk_reasons = _visible_speech_risks(choices, pushes, witches, me, speeches, round_no, set(outs))
        votes = self._settled_records(round_no)
        settled = self.memory.load_variable("settled_vote_rounds")
        ballots = closed_ballots(((v["round"], v["voter"], v["target"]) for v in votes),
                                 settled, round_no)
        implicit = {c["speaker"] for c in claims if c.get("confidence") == "implicit"}
        reporter = lone if not implicit - {lone} else None
        if (not evidence["claimants"] and len(implicit) == 1
                and not implicit.intersection(evidence["contradictions"])):
            reporter = next(iter(implicit))
        report = [c for c in claims if c["speaker"] == reporter]
        reported_good = {c["target"] for c in report if c["verdict"] == "好人"}
        reported_wolves = {c["target"] for c in report if c["verdict"] == "狼人"}
        if me in reported_wolves or reported_good & reported_wolves:
            reporter = None
        confidence = "explicit" if reporter and reporter == lone else "implicit"
        evidential_ballots = ballot_signals(ballots, choices, reporter, reported_good,
                                           confidence, round_no)
        evidence["ballot_signals"] = evidential_ballots
        evidence["provisional_reporter"] = reporter
        evidence["provisional_good"] = reported_good if reporter else set()
        # Count one current declaration per living speaker. Claimants' preferences
        # are still public strategy signals, never successful checks or actual votes.
        current = {p["speaker"]: p["target"] for p in pushes
                   if p["round"] == round_no and p["speaker"] != me and p["speaker"] not in outs}
        declared_witches = set(evidence["claimed_witches"])
        for player in choices:
            supporters = {speaker for speaker, target in current.items() if target == player}
            if not reporter or player in reported_good | {reporter} or not supporters:
                continue
            if declared_witches & supporters or reporter in supporters or len(supporters) >= 2:
                risk_scores[player] += 1.0 if declared_witches & supporters else 0.8
                risk_reasons[player].append("public_vote_intent:" + ",".join(sorted(supporters)))
        # When two live claimants report opposite checks on the same declared
        # power role, a reciprocal, current vote preference is weak conflict
        # evidence, not independent confirmation of either role. Use it only
        # for no-model fallback (never override a valid model/own plan).
        conflict_targets = set()
        claimants = set(evidence["claimants"]) - set(evidence["contradictions"]) - set(outs)
        current_explicit = {}
        for speech in speeches:
            if speech.get("round") == round_no and speech.get("speaker") not in outs:
                current_explicit[speech["speaker"]] = public_vote_intent(
                    speech["text"], round_no=round_no)
        if (type(round_no) is int and len(claimants) == 2
                and len(evidence["claimants"]) == 2):
            visible_witches = {r["speaker"] for r in witches
                               if type(r.get("round")) is int and r["round"] <= round_no
                               and r["speaker"] not in outs}
            for accused in visible_witches - claimants:
                if accused not in choices:
                    continue
                negatives = {c["speaker"] for c in claims if c["target"] == accused
                             and c["verdict"] == "狼人" and c["speaker"] in claimants
                             and type(c.get("round")) is int and c["round"] <= round_no}
                positives = {c["speaker"] for c in claims if c["target"] == accused
                             and c["verdict"] == "好人" and c["speaker"] in claimants
                             and type(c.get("round")) is int and c["round"] <= round_no}
                if len(negatives) == len(positives) == 1 and negatives != positives:
                    attacker = next(iter(negatives))
                    if (attacker in choices and current_explicit.get(attacker) == accused
                            and current_explicit.get(accused) == attacker):
                        conflict_targets.add(attacker)
        evidence["contested_role_reciprocal_push"] = conflict_targets
        stale, alternative = self._seer_plan_status(
            round_no, choices, me, claims, roles, retractions, outs, current_explicit)
        evidence["stale_public_plan"] = stale
        evidence["contested_anchor_alternative"] = alternative
        doubled, doubled_reasons, examples = _public_vote_double_standards(
            choices, speeches, [{"round":d,"voter":v,"target":t} for d,v,t in ballots],
            round_no, me, roles, claims, set(outs))
        if os.getenv('VILLAGER_PUBLIC_VOTE_AUDIT', '1') == '1':
            for player in choices:
                if doubled.get(player, 0.0):
                    risk_scores[player] += doubled[player]
                    risk_reasons[player].extend(doubled_reasons[player])
        else:
            examples = {}
        audited_ballots = {example[1:] for example in examples.values()}
        for player, signal in evidential_ballots.items():
            if (signal.round, signal.target) not in audited_ballots:
                risk_scores[player] += signal.weight
                risk_reasons[player].append(signal.describe())
        prior_tied = (type(round_no) is int
                      and round_no - 1 in self.memory.load_variable("tied_vote_rounds"))
        tiebreak = _seer_tiebreak_target(round_no, me, choices, lone, claims, pushes, votes) if prior_tied else None
        if tiebreak is not None and any(
                score >= 2.75 and score - risk_scores[tiebreak] >= 1.5
                for player, score in risk_scores.items() if player != lone):
            tiebreak = None
        evidence["seer_tiebreak_target"] = tiebreak
        if prior_tied and not evidence["claimants"]:
            prior_votes = {v["voter"]: v["target"] for v in votes if v["round"] == round_no - 1}
            tally = Counter(prior_votes.values())
            current_targets = {p["target"] for p in pushes
                               if p["round"] == round_no and p["speaker"] in choices}
            if (len(tally) == 2 and len(set(tally.values())) == 1
                    and tally.keys() <= set(choices) & current_targets):
                evidence["split_ballot"] = sorted(tally.items())
        evidence['vote_double_standards'] = examples
        evidence["early_save_clue"] = _early_save_clue(
            speeches,me,choices,self.memory.load_variable("opening_peace")) if round_no == 1 else None
        evidence["risk_scores"] = risk_scores
        evidence["risk_reasons"] = risk_reasons
        false_sources = evidence["self_false_claimants"]
        evidence["self_false_target"] = (false_sources[0] if len(false_sources) == 1
            and active_claimants == set(false_sources)
            and not any(score >= 2.75 for seat, score in risk_scores.items() if seat != false_sources[0])
            and not evidence.get("seer_coherent_targets") else None)
        duel = None
        if (os.getenv("VILLAGER_REPORT_DUEL", "on") == "on"
                and self.memory.load_variable("opening_night_seen")
                and not self.memory.load_variable("crisis_finished")):
            duel = report_duel.compare(me, round_no, choices, claims, active_claimants,
                                       evidence["contradictions"])
        evidence["report_duel"] = duel
        # Only the first-person contradiction is a strong new fallback; the
        # rival's consistent gold does not authenticate the rival. Require an
        # independently expressed matching preference and no strong competing signal.
        evidence["duel_self_target"] = (duel.wolf_reporter if duel and duel.target == me
            and current_explicit.get(duel.good_reporter) == duel.wolf_reporter
            and not any(score >= 2.75 for seat, score in risk_scores.items()
                        if seat != duel.wolf_reporter) else None)
        history = ballot_integrity.visible_history(self.memory.load_history(), votes)
        # Avoid drowning critical evidence in the expanding multi-day transcript.
        history = history[-7500:] if len(history) > 7500 else history
        summary = []
        for c in claims[-12:]:
            summary.append(f"第{c['round']}天 {c['speaker']}自述验{c['target']}={c['verdict']}"
                           f"（玩家声明，{c.get('confidence', 'explicit')}，来源{c.get('source', '旧记录')}，未经核实）")
        for r in roles[-8:]:
            if not any(c["speaker"] == r["speaker"] for c in claims):
                summary.append(f"第{r['round']}天 {r['speaker']}自称预言家，但未提供可解析查验")
        if not summary:
            summary = ["没有收到可核实到目标的预言家声明"]
        pushes_str = "；".join(f"{p['speaker']}主张投{p['target']}" for p in pushes[-12:]) or "暂无"
        if me:
            my_targets = sorted({p["speaker"] for p in pushes if p["target"] == me and p["speaker"] != me})
            self_note = f"我就是{me}，由可信系统确认是平民（好人）；{my_targets or '无人'}曾公开主张投我。任何未经实际查验的'我是狼'指控均不能成为真查验。"
        else:
            self_note = "未找到自己的座位编号；不得推断自己身份对应的具体玩家号。"
            _log("[VILLAGER-STATE-MISSING] seat unknown; check game start/restart")
        reliability = (f"唯一具有明确查验的预言家自述者：{evidence['lone_plausible_seer'] or '无'}；"
                       f"对自己真实平民身份或同一查验前后自相矛盾者：{evidence['contradictions'] or '无'}；"
                       f"仅基于单一自述形成的查杀对象：{evidence['wolf_targets'] or '无'}；"
                       f"自述查杀与本轮本人归票一致的对象：{focused or '无'}。"
                       f"与上一轮双方票型和本轮独立发言互相印证的暂定备选："
                       f"{evidence['seer_tiebreak_target'] or '无'}。"
                       "这不是系统验证的真相，不要把'建议票谁'误解为'验出谁是狼'。"
                       + ("首日尚未收到以下合法候选有效发言：" + "、".join(evidence["missing_speech_candidates"])
                          + "；唯一声明不等于真实预言家。" if evidence["incomplete_first_day_claim"] else "")
                       + (f"；{evidence['early_save_clue'][0]}首发提及具体获救者{evidence['early_save_clue'][1]}，"
                          f"后来{evidence['early_save_clue'][2]}自称女巫并报相同救人目标；仅供核对，可能巧合或串供。"
                          if evidence.get("early_save_clue") else ""))
        if expanded_claim_view:
            reliability += ("\n【本轮简写报验补充】以上平民当前公开报验视图含两位声明者；"
                            "共享摘要及Bayes/CSP可能未覆盖简写，不可据其旧单一声明推断认证任一方。"
                            "按本人收到的原话逐条复核，所有查验均为未核实玩家声明。")
        situation = None
        if (os.getenv("VILLAGER_CRISIS_DISCIPLINE", "on") == "on"
                and not self.memory.load_variable("crisis_finished")):
            situation = crisis.situation(me, round_no, choices,
                self.memory.load_variable("crisis_settlements") or (), speeches, votes)
        evidence["crisis"] = situation
        evidence["crisis_claims"] = claims
        if situation is not None:
            reliability += "\n【轮次警戒】" + situation.text() + situation.ballot_text()
            reliability += ("核对上一轮的全部声明及实票；死亡不认证身份，也不抹去此前声明。"
                            "明确区分别人投我和别人是狼；表水时回应具体证据，尽量与其他好人集中有效票。"
                            "不能仅因未发言或少数票而判狼；票向不是实票。")
        if duel:
            reliability += "\n【两条相反的报验：逐条核对，不把另一方自动当真】" + duel.brief(me, evidence["duel_self_target"])
        comparison = None
        if (os.getenv("VILLAGER_SPLIT_REPORT", "on") == "on" and not duel
                and self.memory.load_variable("opening_night_seen")
                and not self.memory.load_variable("crisis_finished") and me not in outs):
            explicit_intents = {s: t for s, t in current_explicit.items()
                                if s in choices and t in set(choices) | {me}
                                and s != t and current.get(s) == t}
            comparison = split_report.compare(me, round_no, choices, claims, active_claimants,
                                              explicit_intents, ballots,
                                              situation.alive if situation else None)
        evidence["split_report"] = comparison
        evidence["split_report_target"] = (comparison.refute if comparison and comparison.refute
            and comparison.support and not any(score >= 2.75 for seat, score in risk_scores.items()
                                                if seat != comparison.refute) else None)
        if comparison:
            reliability += "\n【不同对象报验：条件世界线和可核对矛盾】" + comparison.context()

        board = None
        if (os.getenv("VILLAGER_PUBLIC_COORDINATION", "on") == "on"
                and not self.memory.load_variable("crisis_finished")):
            board = coordination.build(me, round_no, choices,
                self.memory.load_variable("crisis_settlements") or (), speeches,
                ballots, evidence, claims)
        evidence["coordination"] = board
        if board and (len(board.intents)>=2 or board.corrections or board.refute or board.common):
            reliability += "\n【证据归票与说服对象】" + board.context()

        values = {
            "name": me or "未知编号", "history": history,
            "round_no": round_no if round_no is not None else "未知",
            "game_rules": GAME_RULE_PROMPT,
            "claim_summary": "\n".join(summary),
            "seer_status": reliability,
            "role_status": "；".join(f"{r}自称女巫（尚未验证）" for r in evidence["claimed_witches"]) or "暂无自称女巫者",
            "risk_summary": "；".join(f"{p}:风险提示{risk_scores[p]:.2f}，{','.join(risk_reasons[p][:3])}"
                                     for p in choices if risk_scores.get(p, 0) > 0)
                            or "暂无可靠区分候选人的行为证据",
            "self_evidence": self_note,
            "pressure_summary": pushes_str,
            "vote_summary": "；".join(ballot_integrity.ballot_line(v) for v in votes[-18:]) or "暂无",
            "out_players": "、".join(outs) or "暂无",
            "choices": list(choices),
        }
        _log(f"[VILLAGER-CONTEXT] round={round_no!r} self={me!r} "
             f"claims={len(claims)} roles={len(roles)} pushes={len(pushes)} "
             f"focus={focused!r} vote_audit={examples!r} "
             f"hist_chars={len(history)} out={outs!r}")
        if cross_round_bridge.enabled() and not self.memory.load_variable("crisis_finished"):
            try:
                evidence["cross_round_ledger"] = cross_round_bridge.build(
                    me, round_no, choices, self.memory.load_variable("crisis_settlements") or (),
                    speeches, votes)
            except Exception as exc:
                _log(f"[BRIDGE-BUILD-SKIP] type={type(exc).__name__}")
        if argument_policy.enabled():
            try:
                evidence["argument_duel"] = argument_policy.build(me, round_no, choices, speeches)
            except Exception as exc:
                _log(f"[SAG-BUILD-SKIP] type={type(exc).__name__}")
        return values, evidence, pushes

    def recover_identity(self, seat, events=()):
        """Recover trusted own seat only; do not reset live role memory."""
        if seat not in r4.SEATS:
            return False
        with self._lock:
            self._ensure_memory()
            old = self.memory.load_variable("name")
            if old and old != seat:
                return False
            if not old:
                self.memory.set_variable("name", seat)
                self.memory.append_history(GAME_RULE_PROMPT)
                self.memory.append_history("[可信行动信封] 本局你是平民，属于好人阵营。自身座位：" + seat)
            return True

    def perceive(self, req=AgentReq):
        with self._lock:
            if req.status == STATUS_START:
                self.game_epoch += 1
                self.memory.clear()
                self._ensure_memory()
                name = req.name if _PLAYER.fullmatch(str(req.name or "")) else ""
                self.memory.set_variable("name", name)
                self.memory.append_history(GAME_RULE_PROMPT)
                self.memory.append_history("[可信系统消息] 本局你是平民，属于好人阵营。")
                _log(f"[VILLAGER-START] self={name!r}")
                return
            self._ensure_memory()
            if req.status in (STATUS_NIGHT_INFO, STATUS_VOTE_RESULT):
                self._append_unique("crisis_settlements", [(req.round, req.status, req.name, req.message)], 32)
            elif req.status == STATUS_RESULT:
                self.memory.set_variable("crisis_finished", True)
            if req.status == STATUS_NIGHT:
                self.memory.append_history(f"[可信主持人消息] 第{req.round}夜开始。")
            elif req.status == STATUS_NIGHT_INFO:
                if req.round == 1:
                    self.memory.set_variable("opening_night_seen", True)
                    self.memory.set_variable("opening_peace", bool(re.fullmatch(
                        r"(?:昨晚|首夜)?平安夜[。！!]?", str(req.message or "").strip())))
                text = str(req.message or "未提供")
                self.memory.append_history(f"[可信主持人消息] 夜间公告：{text}")
                self._append_unique("known_out_players", _parse_eliminated(text, req.name), 6)
            elif req.status == STATUS_DISCUSS:
                if _PLAYER.fullmatch(str(req.name or "")):
                    speaker, speech = req.name, str(req.message or "")
                    self.memory.append_history(f"[不可信玩家发言] {speaker}：{speech}")
                    self._on_player_speech(speaker, speech, req.round)
                    _log(f"[VILLAGER-RECEIVE-DISCUSS] round={req.round!r} speaker={speaker!r} "
                         f"chars={len(speech)} preview={speech[:100]!r}")
                else:
                    self.memory.append_history(f"[可信主持人消息] 第{req.round}天讨论开始。")
            elif req.status == STATUS_VOTE:
                voter, target = str(req.name or ""), str(req.message or "")
                self.memory.append_history(f"[公开投票事件] 第{req.round}轮{voter}投{target}")
                if _PLAYER.fullmatch(voter):
                    # Retain the presence of a malformed receipt as uncertainty,
                    # never as a target. A valid/malformed conflict stays unknown.
                    self._append_unique("observed_votes", [{"round": req.round, "voter": voter,
                                                            "target": target if _PLAYER.fullmatch(target) else None}], 40)
            elif req.status == STATUS_VOTE_RESULT:
                text = str(req.message or (f"{req.name}出局" if req.name else "未提供投票结果"))
                self.memory.append_history(f"[可信主持人消息] 投票结果：{text}")
                self._append_unique("known_out_players", _parse_eliminated(text, req.name), 6)
                if is_tied_vote_result(text) or _parse_eliminated(text, req.name):
                    self._append_unique("settled_vote_rounds", [req.round], 4)
                if is_tied_vote_result(text):
                    self._append_unique("tied_vote_rounds", [req.round], 4)
            elif req.status == STATUS_RESULT:
                self.memory.append_history(f"[可信主持人消息] 游戏结束：{req.message or ''}")
            else:
                raise NotImplementedError(f"Unsupported villager perceive: {req.status}")

    def _decide_vote(self, raw, choices, evidence, pushes, me, speech_target=None, *, decision_round=None):
        if decision_round is None:
            target, reason = self._base_decide_vote(raw, choices, evidence, pushes, me, speech_target)
        else:
            target, reason = self._base_decide_vote(raw, choices, evidence, pushes, me, speech_target,
                                                   decision_round=decision_round)
        board = evidence.get("coordination")
        # Do not displace a legal model answer, established speech commitment,
        # or stronger existing evidence. Re-evaluate the current supported
        # first-person contradiction, rather than vote for the loudest group.
        if (board and board.refute in choices and board.refute != target
                and extract_vote_target(raw, choices) is None and speech_target not in choices
                and reason in ("stable_legal_last_resort_no_evidence", "soft_gold_avoidance_no_model",
                               "public_evidence_fallback")
                and (evidence.get("risk_scores") or {}).get(target, 0) < 1.5):
            return board.refute, "supported_self_refutation_coordination"
        # A separate, explicit switch for an uncalibrated final-ballot policy.
        # Default behavior never changes an actual vote. Even when enabled,
        # preserve a legal model answer and all stronger existing anchors.
        if (os.getenv("VILLAGER_TERMINAL_VOTE", "off") == "on"
                and extract_vote_target(raw, choices) is None
                and reason in ("stable_legal_last_resort_no_evidence", "same_round_public_plan",
                               "soft_gold_avoidance_no_model", "public_evidence_fallback")
                and max((evidence.get("risk_scores") or {}).values(), default=0) < 1.8
                and not evidence.get("wolf_targets") and not evidence.get("self_false_target")):
            result = crisis.final_day_choice(evidence.get("crisis"), target,
                evidence.get("crisis_claims", ()), evidence.get("claimants", ()),
                evidence.get("contradictions", ()))
            if result is not None and result[0] in choices:
                _log(f"[VILLAGER-TERMINAL-COORDINATION] baseline={target} selected={result[0]} assumption_gain={result[1]:.4f}")
                return result[0], "terminal_coordination_assumption_guard"
        # Soft suspicion is NOT a ballot commitment. Reuse the final emitted
        # speech already cached by E06. Only break an evidence-free emergency
        # tie, and never change a usable model answer or existing fallback.
        if (reason == "stable_legal_last_resort_no_evidence"
                and extract_vote_target(raw, choices) is None
                and speech_target not in choices):
            focus = (self._emergency_soft_focus(choices, evidence, me)
                     if decision_round is None else self._emergency_soft_focus(
                         choices, evidence, me, decision_round=decision_round))
            if focus is not None and focus != target:
                _log(f"[VILLAGER-SOFT-FOCUS-EMERGENCY] baseline={target!r} focus={focus!r}")
                return focus, "same_round_soft_focus_emergency"
        try:
            decision = unified_policy.select(target, reason, choices, evidence, me,
                (decision_round if decision_round is not None else self.memory.load_variable("vote_round")),
                extract_vote_target(raw, choices),
                speech_target, bool(self.memory.load_variable("crisis_finished")))
            return decision.target, decision.reason
        except Exception as exc:
            _log(f"[UNIFIED-VOTE-SKIP] type={type(exc).__name__}")
        return target, reason

    def _emergency_soft_focus(self, choices, evidence, me, *, decision_round=None):
        # Call only after all existing decision rules have declined to act.
        # No new state/prompt, no model call, no memory writes. Round/epoch
        # isolation and late result caching are inherited from E06.
        if me not in {f"{n}号" for n in range(1, 7)}:
            return None
        round_no = decision_round if decision_round is not None else self.memory.load_variable("vote_round")
        plan = self.memory.load_variable("speech_plan")
        if (type(round_no) is not int or round_no < 1 or not plan
                or plan[0] != round_no or plan[1] is not None):
            return None
        focus = public_vote_focus(plan[2], round_no=round_no)
        if focus not in choices or focus == me:
            return None
        if focus in (self.memory.load_variable("known_out_players") or ()):
            return None
        # Do not bypass any existing claim/protection, even when the older
        # fallback itself would choose a protected target.
        protected = (set(evidence.get("claimants") or ())
                     | set(evidence.get("claimed_witches") or ())
                     | set(evidence.get("gold_targets") or ())
                     | set(evidence.get("provisional_good") or ())
                     | {evidence.get("lone_plausible_seer"), evidence.get("provisional_reporter")})
        if focus in protected or evidence.get("wolf_targets"):
            return None
        scores = evidence.get("risk_scores") or {}
        # Only genuine ties: no weak independent risk signal is sacrificed.
        if any(abs(scores.get(n, 0.0)) > 1e-9 for n in choices):
            return None
        return focus

    def _base_decide_vote(self, raw, choices, evidence, pushes, me, speech_target=None, *, decision_round=None):
        """Vote from public evidence and optional Qwen hint, never replay roles."""
        model_target = extract_vote_target(raw, choices)
        lone = evidence.get("lone_plausible_seer")
        wolves = list(evidence.get("wolf_targets") or [])
        coherent = evidence.get('seer_coherent_targets') or []
        # A repeated seer/check/call alignment is actionable but still only
        # a player declaration. Explicit role contradictions and competing
        # claims cancel this shortcut upstream in _seer_evidence().
        false_target = evidence.get("self_false_target")
        if false_target in choices:
            return false_target, "explicit_self_check_contradiction"
        if (len(coherent) == 1
                and (not evidence.get("incomplete_first_day_claim")
                     or (model_target is None and speech_target in choices))
                and os.getenv('VILLAGER_COHERENT_SEER_VOTE', '1') == '1'):
            _log(f"[VILLAGER-SEER-COHERENCE] claimed_seer={lone!r} "
                 f"target={coherent[0]!r} model={model_target!r} unverified=True")
            return coherent[0], 'coherent_single_seer_check_and_push'
        if (len(wolves) == 1 and model_target is None
                and not evidence.get("incomplete_first_day_claim")
                and (speech_target not in choices or speech_target == wolves[0])
                and os.getenv("VILLAGER_RESPECT_SINGLE_CHECK", "1") == "1"):
            _log(f"[VILLAGER-SEER-VOTE-PRIORITY] claimed_wolf={wolves[0]} "
                 f"claimer={lone} model_raw={str(raw)[:45]!r} unverified=True")
            return wolves[0], "single_seer_claim_wolf"

        # Repeated public calls to execute a purported witch on the grounds that
        # they 'look like a god' are higher risk than a lone, tentative accusation
        # against our known-good self. Claims are *not* automatically trusted.
        scores = evidence.get("risk_scores") or {}
        ranked = sorted((name for name in choices if name != lone),
                        key=lambda n: (-scores.get(n, 0), choices.index(n)))
        lead = ranked[0] if ranked else None
        lead_score = scores.get(lead, 0) if lead else 0
        # Cross-checked double standards are stronger than mere "I suspect X":
        # the accuser condemns someone else for the same vote they cast.
        # This is a soft behavioral signal, not a hard role fact. Act only
        # when its margin is large and no coherent check takes precedence.
        if (lead in evidence.get('vote_double_standards', {}) and lead_score >= 3.0
                and lead_score - max((scores.get(x, 0) for x in choices if x != lead),
                                     default=0.0) >= 2.5
                and os.getenv('VILLAGER_PUBLIC_VOTE_AUDIT', '1') == '1'):
            _log(f"[VILLAGER-VOTE-AUDIT] target={lead!r} model={model_target!r} "
                 f"risk={lead_score!r} evidence={evidence['vote_double_standards'][lead]!r}")
            return lead, 'public_vote_double_standard'

        tiebreak = evidence.get("seer_tiebreak_target")
        if tiebreak in choices:
            return tiebreak, "seer_recommendation_corroborated_by_ballot"

        # Choose an evidence-backed alternative when the putative witch is the
        # model's target or when the evidence is clear enough to avoid a slow LLM.
        if lead is not None and lead_score >= 2.75:
            gap = lead_score - scores.get(model_target, 0)
            if model_target is None or (model_target in evidence.get("claimed_witches", ()) and gap >= 1.5):
                _log(f"[VILLAGER-PUBLIC-GUARD] model={model_target!r} "
                     f"selected={lead!r} risks={scores!r} reasons={evidence.get('risk_reasons', {}).get(lead)!r}")
                return lead, "public_role_attack_risk"

        # Preserve the earlier 369897 repair: an unopposed seer claimant who
        # reports a specific check should not be executed solely because their
        # *inference* points at us. This is a soft guard, never authentication.
        if (lone and model_target == lone and len(choices) > 1
                and os.getenv("VILLAGER_SEER_GUARD", "1") == "1"):
            alternate_scores = {n: scores.get(n, 0.0) for n in choices if n != lone}
            for push in pushes:
                speaker = push.get("speaker")
                if speaker not in alternate_scores:
                    continue
                if push.get("target") == me:
                    alternate_scores[speaker] += 1.5
                elif push.get("target") == lone:
                    alternate_scores[speaker] += 0.8
            alternative = max(alternate_scores, key=lambda n: (alternate_scores[n], -choices.index(n)),
                              default=None)
            if alternative is not None and alternate_scores[alternative] >= 1.8:
                _log(f"[VILLAGER-SEER-SOFT-GUARD] original={lone} alternative={alternative} "
                     f"evidence={alternate_scores!r} unverified_claim=True")
                return alternative, "seer_soft_guard_public_evidence"
        if speech_target in choices and speech_target == evidence.get("stale_public_plan"):
            _log(f"[VILLAGER-PUBLIC-PLAN-INVALIDATED] target={speech_target!r} "
                 "reason=sole_seer_premise_changed unverified=True")
            speech_target = None
        if model_target and speech_target in choices and model_target != speech_target:
            gold = evidence.get("gold_targets") or []
            newly_supported = (
                model_target in wolves
                or (speech_target in gold and model_target not in gold)
                or scores.get(model_target, 0.0) - scores.get(speech_target, 0.0) >= 1.5
            )
            if not newly_supported:
                return speech_target, "same_round_plan_no_support_for_change"
        if model_target:
            return model_target, "model"
        refute = evidence.get("duel_self_target")
        if refute in choices and speech_target not in choices:
            return refute, "opposed_report_self_contradiction_fallback"
        different = evidence.get("split_report_target")
        if different in choices and speech_target not in choices:
            return different, "different_report_self_contradiction_fallback"
        protected = set(evidence.get("provisional_good") or ()) | {evidence.get("provisional_reporter")}
        if (speech_target in protected and lead is not None and lead not in protected
                and lead_score >= 1.0):
            return lead, "late_public_report_and_independent_evidence"
        if speech_target in choices:
            return speech_target, "same_round_public_plan"
        conflict = evidence.get("contested_role_reciprocal_push") or set()
        if (len(conflict) == 1 and lead in conflict and 0.0 < lead_score < 0.7
                and all(lead_score > scores.get(n, 0.0) for n in choices if n != lead)):
            return lead, "contested_role_reciprocal_push_weak_fallback"
        # Only an otherwise weak/no-evidence emergency fallback. Do not
        # override a legal fresh model vote or stronger independent evidence.
        alternative = evidence.get("contested_anchor_alternative")
        if (alternative in choices and lead_score < 0.7
                and evidence.get("stale_public_plan") in choices):
            return alternative, "contested_stale_anchor_reciprocal_fallback"
        if (len(wolves) == 1 and evidence.get("incomplete_first_day_claim")
                and os.getenv("VILLAGER_RESPECT_SINGLE_CHECK", "1") == "1"
                and lead_score < 2.75):
            clue = evidence.get("early_save_clue")
            # This competing weak clue is useful only when the sole reporter
            # has not been challenged because not all valid speeches arrived.
            # Do not overrule any usable model, public plan or stronger evidence.
            if (clue and clue[0] in choices and clue[0] not in (lone,wolves[0])
                    and clue[0] not in evidence.get("claimed_witches", ())):
                _log(f"[VILLAGER-EARLY-SAVE-CLUE] speaker={clue[0]} victim={clue[1]} "
                     f"witch_claimant={clue[2]} unverified=True")
                return clue[0], "early_specific_save_guess_weak_fallback"
            return wolves[0], "unverified_single_check_no_model"
        if lead is not None and lead_score >= 0.7:
            if lead in evidence.get("ballot_signals", {}):
                return lead, "settled_ballot_evidence:" + evidence["ballot_signals"][lead].kind
            return lead, "public_evidence_fallback"

        # Unverified gold water is *soft* negative evidence for an emergency
        # no-model vote.  Never mask a valid model choice or strong independent
        # evidence; a wolf might be posing as seer to protect an accomplice.
        gold = set(evidence.get('gold_targets') or ())
        if gold and os.getenv('VILLAGER_FALLBACK_SOFT_GOLD', '1') == '1':
            other = [n for n in choices if n not in gold]
            # Only in the no-model/no-independent-evidence emergency branch.
            unclaimed = [n for n in other if n != lone]
            if unclaimed:
                other = unclaimed
            if other:
                round_no = decision_round if decision_round is not None else self.memory.load_variable('vote_round')
                opposing = [p.get('speaker') for p in pushes
                            if p.get('target') in gold and p.get('speaker') in other
                            and (round_no is None or p.get('round') == round_no)]
                if opposing:
                    preferred = opposing[-1]
                    _log(f"[VILLAGER-FALLBACK-GOLD-CONFLICT] claimant={lone} "
                         f"target={preferred} claimed_gold={sorted(gold)} unverified=True")
                    return preferred, 'unverified_gold_conflict_no_model'
                # Conservative tie-break only in evidence-free emergency mode.
                round_no = decision_round if decision_round is not None else self.memory.load_variable('vote_round')
                key = (str(me) + '|' + str(round_no) + '|soft-gold|' +
                       ','.join(sorted(other))).encode('utf-8')
                target = other[int.from_bytes(hashlib.sha256(key).digest()[:4], 'big') % len(other)]
                _log(f"[VILLAGER-FALLBACK-SOFT-GOLD] target={target} gold={sorted(gold)}")
                return target, 'soft_gold_avoidance_no_model'

        # With no usable information, select a legal target reproducibly but
        # without favoring the first position of the host's candidate list.
        round_no = decision_round if decision_round is not None else self.memory.load_variable("vote_round")
        key = (str(me) + "|" + str(round_no) + "|" + ",".join(sorted(choices))).encode("utf-8")
        index = int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % len(choices)
        return sorted(choices)[index], "stable_legal_last_resort_no_evidence"

    def _cached_vote(self, round_no, choices):
        key = f"{round_no}|{','.join(sorted(choices))}"
        return key, dict(self.memory.load_variable("vote_cache") or {}).get(key)

    def _save_vote(self, key, target):
        votes = dict(self.memory.load_variable("vote_cache") or {})
        if key not in votes:
            votes[key] = target
            self.memory.set_variable("vote_cache", votes)
        return votes[key]

    def remember_speech_plan(self, round_no, speech, game_epoch):
        """Save only the final public text selected by the HTTP speech handler."""
        if type(round_no) is not int or round_no < 1:
            return
        with self._lock:
            if game_epoch != self.game_epoch or not self.memory.has_variable("name"):
                return
            self._ensure_memory()
            if self._name() in (self.memory.load_variable("known_out_players") or ()):
                return
            previous = self.memory.load_variable("speech_plan")
            if previous and previous[0] > round_no:
                return
            if any(key.startswith(f"{round_no}|") for key in self.memory.load_variable("vote_cache")):
                return
            target = public_vote_intent(speech, round_no=round_no)
            if target == self._name():
                target = None
            self.memory.set_variable("speech_plan", (round_no, target, speech))
            # Record the premise when the final public speech is emitted.
            # The target number alone cannot tell whether later claims have
            # invalidated the original reason to follow it.
            basis = None
            if target:
                def visible(field):
                    return [row for row in (self.memory.load_variable(field) or [])
                            if type(row.get("round")) is int and row["round"] <= round_no]
                outs = set(self.memory.load_variable("known_out_players") or [])
                me = self._name()
                legal = [f"{n}号" for n in range(1, 7) if f"{n}号" not in outs | {me}]
                claims = visible("public_seer_claims")
                roles = visible("seer_role_claims")
                retractions = visible("seer_retractions")
                claims, roles, _ = _day_one_claim_view(
                    me, round_no, legal, claims, roles, retractions,
                    visible("public_speeches"), outs, self.memory.load_variable("opening_night_seen"),
                    self.memory.load_variable("crisis_finished"))
                state = _seer_evidence(claims, roles, me, legal, outs, retractions)
                origin = state["lone_plausible_seer"]
                if (origin in legal and target in state["wolf_targets"]
                        and any(p["speaker"] == origin and p["target"] == target
                                and p["round"] == round_no for p in visible("public_vote_pushes"))):
                    basis = (round_no, origin, target)
            self.memory.set_variable("speech_seer_basis", basis)
            if target:
                _log(f"[VILLAGER-SPEECH-PLAN] round={round_no} target={target}")

    def _speech_plan(self, round_no, choices):
        plan = self.memory.load_variable("speech_plan")
        if plan and plan[0] == round_no and plan[1] in choices:
            return plan[1], plan[2]
        return None, ""

    def _priority_public_speech(self, evidence, choices):
        """Explain the same public evidence that controls an actionable vote."""
        false_target = evidence.get("self_false_target")
        if false_target in choices:
            return (f"我是{self._name()}平民。{false_target}声称查验我是狼人，这与我的真实身份矛盾。"
                    f"请大家把他的报验和普通怀疑分开核对，我今天暂投{false_target}。"
                    "这只能证明报验不实，仍需结合其他发言判断其阵营。")
        focused = evidence.get('seer_coherent_targets') or []
        if (len(focused) == 1 and focused[0] in choices
                and os.getenv('VILLAGER_COHERENT_SEER_VOTE', '1') == '1'):
            target, seer = focused[0], evidence['lone_plausible_seer']
            if evidence.get('incomplete_first_day_claim') and not evidence.get('seer_public_support'):
                return (f'{seer}自称预言家并报验{target}为狼人，但还有玩家没有有效发言。'
                        f'请{target}回应这条报验，其他有查验线索的玩家说明验谁和结果。'
                        '我会在投票前再核对，不把唯一报验当作已证实的身份。')
            return (f'{seer}自称预言家，亲口报验{target}为狼人，且本轮明确主张投{target}。'
                    f'这是尚未认证的查验声明，但目前无已知对跳或明显矛盾。'
                    f'我今天暂优先投{target}，请{target}回应；若出现更可靠反证会改票。')[:210]
        scores = evidence.get('risk_scores') or {}
        ranked = sorted((name for name in choices if name in evidence.get('vote_double_standards', {})),
                        key=lambda n: (-scores.get(n, 0), choices.index(n)))
        if ranked and os.getenv('VILLAGER_PUBLIC_VOTE_AUDIT', '1') == '1':
            lead = ranked[0]
            gap = scores.get(lead, 0) - max((scores.get(n, 0) for n in choices if n != lead), default=0)
            if scores.get(lead, 0) >= 3.0 and gap >= 2.5:
                accused, rnd, past_target = evidence['vote_double_standards'][lead]
                return (f'公开票型显示，{lead}和{accused}第{rnd}轮都投了{past_target}。'
                        f'{lead}今天把相同票型作为怀疑{accused}的理由。'
                        f'这一评价标准需要核对，我暂优先投{lead}，'
                        '请说明两人的行为究竟有何不同；若有新证据会改票。')[:210]
        target = evidence.get("seer_tiebreak_target")
        if target in choices:
            seer = evidence["lone_plausible_seer"]
            return (f'上一轮{seer}和{target}互投并打成平票。{seer}这轮自称验我是好人，'
                    f'仍建议投{target}，且有上一轮投{target}的存活玩家再次公开推这张票。'
                    f'我今天暂投{target}。这是公开票型推断，有反证会改票。')
        duel = evidence.get("report_duel")
        if duel and duel.target == self._name():
            return duel.brief(self._name(), evidence.get("duel_self_target"))
        comparison = evidence.get("split_report")
        if comparison and comparison.refute:
            return comparison.brief(self._name(), evidence.get("split_report_target"))
        if evidence.get("split_ballot"):
            (left, left_votes), (right, right_votes) = evidence["split_ballot"]
            return (f'上一轮收到的实票中，{left} {left_votes}票、{right} {right_votes}票，主持人判平。'
                    f'今天仍有人分别提议投{left}和{right}。请两边各说一条能核对的依据。'
                    '剩下的发言我会一起听，有新的报验或发言矛盾再定主票。')
        try:
            if cross_round_bridge.enabled():
                p = cross_round_bridge.proposal(evidence.get("cross_round_ledger"), evidence)
                if p is not None and p.target in choices:
                    speech = p.speech()
                    if len(speech) <= 210 and public_vote_intent(speech, round_no=evidence["cross_round_ledger"].day) == p.target:
                        return speech
        except Exception as exc:
            _log(f"[BRIDGE-SPEECH-SKIP] type={type(exc).__name__}")
        return None

    def _crisis_speech(self, evidence, *, allow_pressure=False):
        s = evidence.get("crisis")
        if s is None:
            return None
        heard = len(set(s.alive)-{s.me}-set(evidence.get("missing_speech_candidates", ())))
        return crisis.speech(s, evidence.get("crisis_claims", ()),
                             evidence.get("claimants", ()), evidence.get("contradictions", ()),
                             current_heard=heard, allow_pressure=allow_pressure)

    def _public_evidence_speech(self, round_no=None):
        """Short, sourced public action brief; claims never become official facts.

        The speech is allowed to ask a named player to explain their vote or
        check claim, but does not fabricate a role or an undelivered vote.
        It is computed exclusively from the seat's own perceived messages.
        """
        me = self._name()
        outs = set(self.memory.load_variable("known_out_players") or [])
        roles = list(self.memory.load_variable("seer_role_claims") or [])
        claims = list(self.memory.load_variable("public_seer_claims") or [])
        retracted = {r.get("speaker") for r in (self.memory.load_variable("seer_retractions") or [])}
        pushes = list(self.memory.load_variable("public_vote_pushes") or [])
        if round_no is None:
            spoken = self.memory.load_variable("public_speeches") or []
            rounds = [e["round"] for e in spoken if type(e.get("round")) is int]
            round_no = max(rounds, default=self.memory.load_variable("vote_round"))
        available = [f'{n}号' for n in range(1, 7)
                     if f'{n}号' != me and f'{n}号' not in outs]
        _, evidence, _ = self._state(round_no, available)
        if evidence.get("expanded_claim_view"):
            claims = evidence["crisis_claims"]
        priority = self._priority_public_speech(evidence, available)
        board = evidence.get("coordination")
        if priority:
            return coordination.enrich(priority, board,
                board.refute if board and board.refute and f"倾向投{board.refute}" in priority else None)
        correction = board.correction_speech() if board else None
        if correction:
            return correction
        anchored = self._crisis_speech(evidence, allow_pressure=True)
        if anchored:
            return anchored
        # Refuting actual self-pressure is more useful than a generic duel
        # summary, but preserve existing high-priority check/audit anchors.
        pressure = board.pressure_speech() if board else None
        if pressure and (board.refute or (not evidence.get("report_duel") and not evidence.get("split_report")
                                        and not evidence.get("lone_plausible_seer"))):
            return pressure
        scores = evidence["risk_scores"]
        protected = evidence["provisional_good"] | {evidence["provisional_reporter"]}
        ranked = sorted((n for n in scores if n not in protected), key=scores.get, reverse=True)
        if ranked:
            lead = ranked[0]
            gap = scores[lead] - (scores[ranked[1]] if len(ranked) > 1 else 0)
            signal = evidence["ballot_signals"].get(lead)
            if signal and gap >= 1.0:
                return signal.describe() + f"我今天先投{lead}，请解释这张票。"
        duel = evidence.get("report_duel")
        if duel:
            return duel.brief(me, evidence.get("duel_self_target"))
        comparison = evidence.get("split_report")
        if comparison:
            return comparison.brief(me, evidence.get("split_report_target"))
        lone = evidence.get('lone_plausible_seer')
        if lone in retracted:
            lone = None
        checks = [c for c in claims if c.get("speaker") == lone and c.get("target") not in outs]
        if lone and checks:
            # A player can contradict their own reported results; discard the
            # shortcut rather than pretending that one account is verified.
            if any(len({x.get('verdict') for x in checks if x.get('target') == c.get('target')}) > 1
                   for c in checks):
                lone = None
            if any(c.get('target') == me and c.get('verdict') == '狼人' for c in checks):
                lone = None
        if lone and checks:
            last = checks[-1]
            target, side = last['target'], last['verdict']
            if side == '好人':
                against = [p['speaker'] for p in pushes
                           if p.get('target') == target and p.get('speaker') not in outs
                           and p.get('speaker') != me and p.get('speaker') != target
                           and (round_no is None or p.get('round') == round_no)]
                if against:
                    focus = against[-1]
                    return (f"{lone}自称预言家，报验{target}为好人（尚未证实）。"
                            f"{focus}主张投{target}，我暂先请{focus}解释为何不采纳这一报验；"
                            "也要核对预言家本人是否可信，不能把自述当系统事实。")[:210]
                return (f"{lone}自称预言家，称验{target}为好人，这是未经核实的声明。"
                        f"我暂不主张仅凭态度出{target}，请大家给出可核对的其他嫌疑依据；"
                        "如果报验者说法矛盾会改判。")[:210]
            if side == '狼人':
                return (f"{lone}自称预言家并报验{target}是狼人，但这仍是玩家声明。"
                        f"我暂优先请{target}回应具体查验，并核对{lone}之前有无自相矛盾；"
                        "有人提供新的可核对证据，我会调整票向。")[:210]
        against_self = [p['speaker'] for p in pushes if p.get('target') == me
                        and p.get('speaker') not in outs and p.get('speaker') != me
                        and (round_no is None or p.get('round') == round_no)]
        if against_self:
            focus = against_self[-1]
            return (f"{focus}提出投我{me}，但我知道自己是平民。"
                    f"我请{focus}具体解释投票依据；我暂把他的推票逻辑作为核对重点，"
                    "并不因为有人怀疑我就认定他是狼人。")[:210]
        same_round = [p for p in pushes if p.get('speaker') not in outs and p.get('speaker') != me
                      and p.get('target') not in outs and
                      (round_no is None or p.get('round') == round_no)]
        positions = defaultdict(list)
        for speaker, target in {p["speaker"]: p["target"] for p in same_round}.items():
            positions[target].append(speaker)
        if len(positions) > 1:
            sides = sorted(positions.items(), key=lambda item: (-len(item[1]), item[0]))[:2]
            summary = "，".join(f"{'、'.join(speakers)}倾向投{target}" for target, speakers in sides)
            return (f"目前{summary}。请两边各给出一条能核对的依据，"
                    "尤其说明对方哪句话或哪张票有问题。我会按证据决定票向。")
        if same_round:
            push = same_round[-1]
            return (f"{push['speaker']}公开主张投{push['target']}，我会重点核对这条理由是否有原话支撑，"
                    f"也请{push['target']}回应。眼下先讨论具体的推票依据，不把跟票或沉默直接定性为狼。")[:210]
        votes = [v for v in self._settled_records(round_no)
                 if v.get('voter') != me and v.get('voter') not in outs]
        if votes:
            item = votes[-1]
            return (f"我已收到实际投票记录：第{item['round']}轮{item['voter']}投{item['target']}。"
                    "我想先核对这票的理由及其是否与之前发言一致；"
                    "玩家宣称的票数不能代替主持人实际通知。")[:210]
        return ("目前尚未收到足以确定阵营的具体查验和实票。"
                "请每位玩家说明暂定怀疑对象和一条能核对的依据；"
                "我不会凭空指定狼人，也不会把角色自称当作系统验证。")

    def _opening_speech(self, round_no, evidence):
        """Conservative active opening on a received day-one night result.

        Two early positions with no check have no adequate evidence for a
        named execution plan. Ask for evidence rather than supply a random one.
        """
        if (os.getenv("VILLAGER_OPENING_DISCIPLINE", "on") != "on" or round_no != 1
                or not self.memory.load_variable("opening_night_seen")
                or evidence.get("claimants") or evidence.get("provisional_reporter")
                or self._settled_records(round_no)):
            return None
        me = self._name()
        outs = set(self.memory.load_variable("known_out_players") or ())
        if not me or me in outs:
            return None
        speakers = sorted({row["speaker"] for row in self.memory.load_variable("public_speeches") or ()
                           if row.get("round") == 1 and row["speaker"] != me
                           and row["speaker"] not in outs and str(row.get("text") or "").strip()})
        if len(speakers) > 1:
            return None
        first = f"我是{me}平民，没有自己的夜间查验。"
        if speakers:
            other = speakers[0]
            if (evidence.get("coordination") and self.memory.load_variable("opening_peace")
                    and not evidence.get("claimed_witches")):
                rows = [row for row in self.memory.load_variable("public_speeches") or ()
                        if row.get("speaker") == other and row.get("round") == 1]
                text = _hide_quoted_reports(rows[-1]["text"]) if rows else ""
                guesses = {m[1] for m in _EARLY_SAVED.finditer(text)
                           if not _own_claim_context_is_unsafe(text,m.start())}
                if guesses == {me}:
                    return (first + f"{other}在平安夜具体推测我{me}被女巫救了。"
                            f"请{other}解释为什么能指到这个座位，而不是其他人；这是猜测还是有公开依据？"
                            "平安夜本身不能确认刀口，我不会仅凭这个猜测认定他是狼。请后面的玩家按具体证据判断，我听完再定票。")
            return (first + f"我已经听到{other}的发言，想请他说明判断来自哪条公开信息，哪些只是推测。"
                    "仅凭目前这些信息还不能定狼。请后面的玩家把报验和普通怀疑分开，给出具体依据，我会听完再决定票向。")
        return (first + "现在还没听到其他玩家的有效发言，不凭座次猜身份。"
                "请后面有查验线索的玩家说明哪一晚、验谁、结果如何；其他人给出能核对的理由。"
                "我会听完发言再决定票向，不提前指定主票。")

    def _last_words(self, round_no):
        """Only repeat already received claims and settled ballot facts."""
        me = self._name()
        parts = [f"我是{me}平民，已出局。" if me else "我是平民，已出局。"]
        claims = [c for c in self.memory.load_variable("public_seer_claims") or ()
                  if type(c.get("round")) is int and type(round_no) is int and c["round"] <= round_no]
        seen = set()
        for c in reversed(claims):
            key = (c["speaker"], c["target"], c["verdict"])
            if key in seen:
                continue
            seen.add(key)
            parts.append(f"{key[0]}曾公开报验{key[1]}为{key[2]}（未证实）。")
            if len(seen) == 2:
                break
        if type(round_no) is int and round_no in (self.memory.load_variable("settled_vote_rounds") or ()):
            ballots = {v["voter"]: v["target"] for v in self._settled_records(round_no + 1)
                       if v.get("round") == round_no}
            if ballots:
                parts.append(f"本轮已收到的实票有{sum(t == me for t in ballots.values())}票投我。")
        parts.append("请存活好人核对原话和后续票型，不要把玩家报验当作主持人确认，也不要仅凭投我就定狼。")
        return "".join(parts)[:210]

    def safe_timeout_speech(self, round_no=None):
        """Evidence-backed, non-LLM deadline fallback with source boundaries."""
        with self._lock:
            self._ensure_memory()
            if self._name() in (self.memory.load_variable("known_out_players") or ()):
                return self._last_words(round_no)
            me = self._name()
            outs = set(self.memory.load_variable("known_out_players") or ())
            choices = [f"{n}号" for n in range(1,7) if f"{n}号" not in outs | {me}]
            _, evidence, _ = self._state(round_no,choices)
            result = self._opening_speech(round_no,evidence) or self._public_evidence_speech(round_no)
            _log(f"[VILLAGER-SPEECH-EVIDENCE-FALLBACK] chars={len(result)}")
            return result

    def suggest_vote_fallback(self, official_choices, round_no=None):
        """HTTP escape hatch if SDK failed to return a legal vote (no extra model call)."""
        with self._lock:
            self._ensure_memory()
            me = self._name()
            official = [x for x in official_choices if x != me]
            outs = set(self.memory.load_variable("known_out_players") or [])
            if round_no is None:
                round_no = self.memory.load_variable("vote_round")
            else:
                self.memory.set_variable("vote_round", round_no)
            key, cached = self._cached_vote(round_no, official)
            if cached in official:
                return cached
            allowed = [x for x in official if x not in outs]
            if not allowed:
                return None
            _, evidence, pushes = self._state(round_no, allowed)
            speech_target, _ = self._speech_plan(round_no, allowed)
            target, source = self._decide_vote(None, allowed, evidence, pushes, me, speech_target)
            target, source = learned_vote("villager",round_no,me,allowed,target,source)
            selected = target
            target = self._save_vote(key, target)
            record_decision("villager",round_no,target,source if target==selected else "cached_ballot")
            _log(f"[VILLAGER-HTTP-FALLBACK] target={target!r} source={source} "
                 f"scores={evidence['risk_scores']!r} reasons={evidence['risk_reasons']!r}")
            return target

    def interact(self, req=AgentReq) -> AgentResp:
        # Never hold the state lock while awaiting Qwen: delayed /perceive messages
        # must not get stuck behind a long model completion.
        if req.status == STATUS_DISCUSS:
            with self._lock:
                self._ensure_memory()
                if req.message:
                    self.memory.append_history(f"[可信主持人提示] {req.message}")
                me = self._name()
                outs = set(self.memory.load_variable('known_out_players') or [])
                speech_choices = [f'{n}号' for n in range(1, 7)
                                  if f'{n}号' != me and f'{n}号' not in outs]
                context, evidence, _ = self._state(req.round, speech_choices)
                if me in outs or (req.message or "").strip().rstrip("。！!") == "你已经出局，请发表最后的遗言":
                    return AgentResp(success=True, result=self._last_words(req.round), errMsg=None)
                opening = self._opening_speech(req.round, evidence)
                if opening:
                    _log(f"[VILLAGER-OPENING-DISCIPLINE] round={req.round!r} local=True")
                    return AgentResp(success=True, result=opening, errMsg=None)
                # SDK format_prompt rejects extra variables that str.format accepts.
                # Only vote prompts refer to the choices field.
                speech_context = {k: v for k, v in context.items() if k != "choices"}
                prompt = format_prompt(DESC_PROMPT, speech_context)
                priority_speech = self._priority_public_speech(evidence, speech_choices)
                board = evidence.get("coordination")
                if priority_speech:
                    priority_speech = coordination.enrich(priority_speech, board,
                        board.refute if board and board.refute and f"倾向投{board.refute}" in priority_speech else None)
                if not priority_speech and board:
                    priority_speech = board.correction_speech()
                if not priority_speech:
                    priority_speech = self._crisis_speech(evidence)
                if os.getenv('VILLAGER_ACTIONABLE_SPEECH', '1') == '1':
                    # Preserve SDK strict placeholder checking by appending
                    # the independently extracted evidence AFTER formatting.
                    # The card is provisional and the model must recheck sources.
                    brief = self._public_evidence_speech(req.round)
                    prompt += ("\n【本轮可核对的公开争点（玩家陈述未认证）】\n" + brief +
                               "\n请核对以上引述是否与原发言相符；给出暂定焦点和改判条件，" +
                               "若没有具体证据不要凭空认定狼人。不要照抄这段提要。")
                claims = self.memory.load_variable("public_seer_claims") or []
                claim_pairs = ["{}->{}:{}".format(x["speaker"], x["target"], x["verdict"]) for x in claims[-8:]]
            if priority_speech:
                # A bounded, sourced public action needs no extra model call.
                _log(f"[VILLAGER-SPEECH-ANCHOR] round={req.round!r} "
                     f"seer={evidence.get('lone_plausible_seer')!r} "
                     f"focus={evidence.get('seer_coherent_targets')!r} "
                     f"vote_audit={evidence.get('vote_double_standards')!r}")
                return AgentResp(success=True, result=priority_speech, errMsg=None)
            _log(f"[VILLAGER-PROMPT] action=discuss claim_count={len(claims)} "
                 f"claims={claim_pairs!r} prompt_chars={len(prompt)}")
            try:
                answer = self.llm_caller(prompt)
            except Exception as exc:
                _log(f"[VILLAGER-LLM-ERROR] action=discuss error={type(exc).__name__}")
                answer = ""
            answer = complete_speech(answer, 210)
            if not answer:
                answer = self.safe_timeout_speech(req.round)
                if behavior_policy.enabled():
                    try:
                        b = behavior_policy.board_for(me, req.round, speech_choices, "discuss")
                        answer = behavior_policy.speech(b, me, speech_choices, answer)
                    except Exception as exc:
                        _log(f"[BEHAVIOR-SPEECH-SKIP] type={type(exc).__name__}")
                _log("[VILLAGER-DISCUSS-FALLBACK] empty model reply with public evidence")
            return AgentResp(success=True, result=answer, errMsg=None)

        if req.status == STATUS_VOTE:
            with self._lock:
                self._ensure_memory()
                self.memory.append_history("[可信主持人消息] 进入投票环节。")
                self.memory.set_variable("vote_round", req.round)
                me = self._name()
                game_epoch = self.game_epoch
                official_choices = [n for n in parse_vote_choices(req.message or "") if n != me]
                key, cached = self._cached_vote(req.round, official_choices)
                if cached in official_choices:
                    _log(f"[VILLAGER-VOTE-CACHED] round={req.round!r} target={cached}")
                    record_decision("villager",req.round,cached,"cached_ballot")
                    return AgentResp(success=True, result=cached, errMsg=None)
                out = set(self.memory.load_variable("known_out_players") or [])
                choices = [n for n in official_choices if n not in out]
                if not choices:
                    _log(f"[VILLAGER-VOTE-NO-CHOICES] self={me!r} msg={req.message!r}")
                    return AgentResp(success=False, result=None, errMsg="No legal vote candidate")
                context, evidence, pushes = self._state(req.round, choices)
                speech_target, spoken = self._speech_plan(req.round, choices)
                prompt = format_prompt(VOTE_PROMPT, context)
                if speech_target:
                    prompt += (f"\n【本人本轮已公开的暂定主票】{speech_target}。"
                               f"先前发言：{spoken!r}\n"
                               "用最新公开证据复核这个暂定主票，可以有依据地改票。"
                               "只返回合法玩家编号。")
                claims = self.memory.load_variable("public_seer_claims") or []
                claim_pairs = ["{}->{}:{}".format(x["speaker"], x["target"], x["verdict"]) for x in claims[-8:]]
            _log(f"[VILLAGER-PROMPT] action=vote claim_count={len(claims)} "
                 f"claims={claim_pairs!r} candidates={choices!r} prompt_chars={len(prompt)}")
            scores = evidence.get('risk_scores') or {}
            high = max(scores.values(), default=0)
            # Model voting is the default. Optional fast mode is retained for
            # latency experiments. Sourced speech-vote anchors also use a local
            # fast path so the two decisions cannot disagree on their premise.
            fast = (r4.local_vote() or evidence.get('self_false_target') or (evidence.get('seer_coherent_targets')
                     and not evidence.get('incomplete_first_day_claim')
                     and os.getenv("VILLAGER_COHERENT_SEER_VOTE", "1") == "1") or
                    (evidence.get('vote_double_standards') and high >= 3.0) or
                    evidence.get("seer_tiebreak_target") or
                    (os.getenv("VILLAGER_VOTE_FAST_MODE", "0") == "1"
                     and (len(evidence['wolf_targets']) == 1 or high >= 2.75)))
            raw = None
            if not fast:
                try:
                    raw = self.llm_caller(prompt)
                except Exception as exc:
                    _log(f"[VILLAGER-LLM-ERROR] action=vote error={type(exc).__name__}")
            with self._lock:
                if game_epoch != self.game_epoch or not self.memory.has_variable("vote_round"):
                    return AgentResp(success=False, result=None, errMsg="Game changed while voting")
                # A response already submitted by the timeout handler is final.
                _, cached = self._cached_vote(req.round, official_choices)
                if cached in official_choices:
                    return AgentResp(success=True, result=cached, errMsg=None)
                out = set(self.memory.load_variable("known_out_players") or [])
                choices = [n for n in official_choices if n not in out]
                if not choices:
                    return AgentResp(success=False, result=None, errMsg="No legal vote candidate")
                _, evidence, pushes = self._state(req.round, choices)
                speech_target, _ = self._speech_plan(req.round, choices)
                target, reason = self._decide_vote(raw, choices, evidence, pushes, me, speech_target)
                target, reason = learned_vote("villager",req.round,me,choices,target,reason)
                selected = target
                target = self._save_vote(key, target)
                record_decision("villager",req.round,target,reason if target==selected else "cached_ballot")
            if fast:
                _log(f"[VILLAGER-VOTE-FAST] target={target} reason={reason}")
            _log(f"[VILLAGER-VOTE] round={req.round!r} target={target!r} source={reason} "
                 f"speech_target={speech_target!r} lone_seer={evidence['lone_plausible_seer']!r} "
                 f"known_self_good={me!r} scores={evidence['risk_scores']!r} "
                 f"reasons={evidence['risk_reasons']!r}")
            return AgentResp(success=True, result=target, errMsg=None)
        raise NotImplementedError(f"Unsupported villager interact: {req.status}")
