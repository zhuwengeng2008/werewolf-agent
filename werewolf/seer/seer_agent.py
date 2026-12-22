"""Seer v6: reliable check receipts, cautious disclosure, prompt-safe speech, and fast night actions.

Compatibility: only uses official AgentResp.result by default for skill decisions.
Legacy dual-field behavior is opt-in via SEER_SKILL_WIRE_MODE=dual.
Never infer a player's role from an unbound/null skill_result.
"""

import os
import round_guard as r4
from decision_audit import record_decision
import secrets
import re
import threading
import unicodedata

from agent_build_sdk.model.roles import ROLE_SEER
from agent_build_sdk.model.werewolf_model import (
    AgentResp, AgentReq, STATUS_START, STATUS_VOTE_RESULT,
    STATUS_SKILL, STATUS_SKILL_RESULT, STATUS_NIGHT_INFO,
    STATUS_DISCUSS, STATUS_VOTE, STATUS_RESULT, STATUS_NIGHT,
)
from agent_build_sdk.utils.logger import logger
from agent_build_sdk.sdk.role_agent import BasicRoleAgent
from role_memory import isolate_memory
from prompt_runtime import format_prompt
from vote_utils import extract_vote_target, parse_vote_choices, filter_vote_choices, public_vote_intent
from speech_utils import complete_speech
from good_coordination import PublicCouncil
from public_evidence import _is_self_seer, closed_ballots
from shared_strategy import _settlement
from seer.leadership import enabled as leadership_enabled, speech_addition, first_day_gold_lead
from seer.gcr_s2 import enabled as gcr_s2_enabled, decide as gcr_s2_decide
from seer.gcr_tactics import enabled as tactic_enabled, protect as tactic_protect
from seer.prompt import DESC_PROMPT, VOTE_PROMPT, SKILL_PROMPT, GAME_RULE_PROMPT

_PLAYER = re.compile(r"[1-6]号")
_CHECK_FULL = re.compile(
    r"^(?:查验(?:结果)?\s*[:：]\s*)?([1-6]号)\s*(?:的身份)?\s*"
    r"(?:是|为|[:：])\s*(狼人|好人)\s*[。.!！]?$"
)
_CHECK_SIDE = re.compile(r"^(?:是|为|[:：])?\s*(狼人|好人)\s*[。.!！]?$")
_NULL_RESULT = re.compile(r"^(?:null|none|nil|无|空)\s*(?:是|为|[:：])", re.I)
_ELIMINATED_SUFFIX = re.compile(
    r"((?:[1-6]号\s*[、，,和及]?\s*){1,6})(?:被)?(?:投票出局|出局|死亡|被击杀|被杀)"
)

# On unverified days the model can discuss a *different* player's seer claim, but
# cannot claim the narrator's own seer role or reveal privileged check details.
_ROLE_LEAK_PATTERNS = (
    re.compile(r"(?:我|本人|本玩家)(?:是|就是|作为|乃|担任|的真实身份(?:是|为))\s*(?:[1-6一二三四五六]号)?\s*(?:真|真正的|一名|个)?\s*预言家"),
    re.compile(r"(?:作为|身为)\s*(?:[1-6一二三四五六]号)?\s*(?:真|真正的|一名|个)?\s*预言家"),
    re.compile(r"(?:预言家|神职)\s*(?:就是|正是|是)\s*我"),
    re.compile(r"(?:我|本人|自己).{0,12}(?:亲自查验|我查验|查验了|验过|验到|验出|查出|我查到|查杀|金水|神验)"),
    re.compile(r"(?:我|本人|自己).{0,15}(?:查验|验人|查验记录|查验回执|技能回执).{0,12}(?:确认|未确认|不确定|结果|无效|失败)"),
    re.compile(r"(?:昨晚|昨夜|今夜|昨天夜里)\s*(?:我)?\s*(?:查验|验人|验了|查了|查出|验出)"),
    re.compile(r"(?:查验回执|技能回执|主持人给我的查验|系统查验结果|我的技能回执|我的夜间技能)"),
    re.compile(r"(?:我|本人|本玩家).{0,12}(?:验的是|查到|拿到了金水|拥有查验能力|查验信息|夜间技能)"),
    re.compile(r"(?:昨晚|昨夜|昨夜的|昨晚的).{0,6}(?:查验|验人)(?:无效|失败|未确认|结果)?"),
    re.compile(r"\b(?:i am|i.m|as|my role is)\s+(?:the\s+)?seer\b", re.I),
    re.compile(r"(?:我|本人).{0,10}(?:身份|职业).{0,6}(?:是|为|[:：])\s*(?:[1-6一二三四五六]号)?\s*预言家"),
)


def _player(value):
    if not isinstance(value, str):
        return None
    value = unicodedata.normalize("NFKC", value).strip()
    return value if _PLAYER.fullmatch(value) else None


def _round_key(round_value, stored_round=None):
    n = round_value if round_value is not None else stored_round
    return str(n) if n is not None else "unknown"


def _visible_round(event_round, action_round):
    return type(event_round) is int and type(action_round) is int and 0 < event_round <= action_round


def _parse_receipt(req, expected_target):
    """Only accept an explicit checked player AND official side.

    Example safe: name='3号', message='3号是狼人'.
    Example safe: name=None, message='3号是狼人' (explicit name in message).
    Example unsafe: name=None, message='null是好人' (no target, no identity).
    """
    raw = str(getattr(req, "message", None) or "").strip()
    text = re.sub(r"[【】\[\]（）()]", "", raw).strip()
    if not text:
        return None, None, "empty_message"
    if _NULL_RESULT.match(text):
        return None, None, "null_target"

    supplied_name = _player(getattr(req, "name", None))
    full_match = _CHECK_FULL.fullmatch(text)
    if full_match:
        target, side = full_match.group(1), full_match.group(2)
        if supplied_name and supplied_name != target:
            return None, None, "name_message_mismatch"
    else:
        side_match = _CHECK_SIDE.fullmatch(text)
        if not supplied_name or not side_match:
            return None, None, "target_or_side_unverifiable"
        target, side = supplied_name, side_match.group(1)

    if expected_target is None:
        return None, None, "no_recorded_request"
    if target != expected_target:
        return None, None, "different_from_requested_target"
    return target, side, None


def _verified_facts(checked):
    facts = []
    for target, result in (checked or {}).items():
        if not _player(target) or not isinstance(result, str):
            continue
        if result == f"{target}是狼人":
            facts.append((target, "狼人"))
        elif result == f"{target}是好人":
            facts.append((target, "好人"))
    return facts


def _parse_eliminated(message, name=None):
    text = str(message or "")
    if "平票" in text or "无人出局" in text or "平安夜" in text:
        return set()
    targets = {_player(name)} if _player(name) else set()
    for match in _ELIMINATED_SUFFIX.finditer(text):
        targets.update(re.findall(r"[1-6]号", match.group(1)))
    return targets


def _clean_skill_target(raw, choices):
    target = extract_vote_target(raw, choices)
    if target:
        return target
    matches = re.findall(r"(?:查验|验|查|目标)\s*(?:是|为|[:：])?\s*([1-6]号)", str(raw or ""))
    for candidate in reversed(matches):
        if candidate in choices:
            return candidate
    return None


def _reveals_own_seer_role(text, self_name):
    if not text:
        return False
    s = unicodedata.normalize("NFKC", str(text)).replace("\n", " ")
    if any(pattern.search(s) for pattern in _ROLE_LEAK_PATTERNS):
        return True
    # Catch "我是6号预言家", "我6号是预言家", "6号预言家就是我".
    if re.search(r"我\s*(?:是|就是)?\s*[1-6一二三四五六]号\s*[,，:：]?\s*(?:的|是|作为)?\s*(?:真)?预言家", s):
        return True
    if self_name and re.search(rf"{re.escape(self_name)}\s*(?:这里|这边)?\s*(?:就是|是|[:：])\s*预言家", s):
        return True
    if self_name and re.search(rf"{re.escape(self_name)}\s*预言家", s) and ("我是" in s or "本人" in s):
        return True
    return False


def _leaks_unannounced_official_check(speech, facts):
    """Do not leak a private verified side through an ordinary villager speech."""
    clean = _without_quoted_passages(speech) if "_without_quoted_passages" in globals() else str(speech or "")
    for player, side in facts:
        if re.search(re.escape(player) + r"\s*(?:\u662f|\u4e3a|[:\uFF1A])\s*" + re.escape(side), clean):
            return True
    return False


def _is_last_words(message):
    s = str(message or "")
    return ("遗言" in s or "你已经出局" in s or "最后的发言" in s)


def _safe_neutral_speech(history):
    # No private role name, no technical skill/error detail.
    # Reuse grounded public night information without inventing an identity.
    last_night = None
    for line in reversed(str(history).splitlines()):
        if "夜间公开信息：" in line:
            candidate = line.split("夜间公开信息：", 1)[-1].strip()
            if candidate.startswith("昨晚") and len(candidate) <= 25:
                last_night = candidate.rstrip("。")
            break
    prefix = f"{last_night}。" if last_night else "现在信息还不充分。"
    return (prefix + "我想先听清每个人的投票目标和理由，尤其关注前后说法是否一致。"
            "不要只凭语气强硬或一时沉默认定身份，也不要盲目跟票。")


def _without_quoted_passages(speech):
    s = str(speech or "")
    # A quoted first-person statement is not necessarily the speaker's own claim.
    for pattern in (
        r"\u201c[^\u201d]*\u201d", r"\u300c[^\u300d]*\u300d",
        r'"[^"]*"', r"\u2018[^\u2019]*\u2019", r"『[^』]*』",
    ):
        s = re.sub(pattern, "", s)
    return s


_SEER_CLAIM = re.compile(
    r"(?:我|本人)\s*(?:就是|才是|确实是|是|作为|跳)\s*"
    r"(?:(?P<seat>[1-6]号)\s*[,，:：]?\s*)?(?:真(?:正的)?)?\s*预言家"
)
_SEER_RETRACTION = re.compile(
    r"(?:我|本人)\s*(?:(?:并不是|不是|并非)(?:真(?:正的)?)?\s*预言家|"
    r"收回(?:刚才的)?(?:预言家)?(?:身份|声明|发言)|退水|(?:刚才|之前)是?假跳)"
)
_INDIRECT_CLAIM = re.compile(
    r"如果|假如|假设|倘若|万一|(?:[1-6]号|别人|他|她|对方)\s*(?:说|表示|声称|宣称|提到|引用|转述|喊)"
)


def _direct_seer_statement(speech, pattern, speaker=None):
    text = _without_quoted_passages(unicodedata.normalize("NFKC", str(speech or "")))
    for match in pattern.finditer(text):
        clause = re.split(r"[。.!！?？;；\n]", text[:match.start()])[-1]
        declared_seat = match.groupdict().get("seat")
        if speaker and declared_seat and declared_seat != speaker:
            continue
        if not _INDIRECT_CLAIM.search(clause):
            return True
    return False


def _other_player_claims_seer(speech, speaker=None):
    return (_direct_seer_statement(speech, _SEER_CLAIM, speaker)
            and not _direct_seer_statement(speech, _SEER_RETRACTION, speaker))


# A player who attributes a *previous* statement to someone who has not yet
# spoken may be inventing evidence. This is a weak signal, never proof of wolf.
_PREVIOUS_CLAIM = re.compile(
    r"([1-6]\u53f7)\s*(?:\u90a3\u53e5|\u521a\u624d\s*(?:\u8bf4|\u63d0|\u8bb2)|"
    r"\u521a\u521a\s*(?:\u8bf4|\u63d0)|\u524d\u9762\s*(?:\u8bf4|\u63d0)|"
    r"\u4e4b\u524d\s*(?:\u8bf4|\u63d0)|"
    r"(?:的)?(?:发言|表态|陈述|回应)\s*(?:说|提|表示|比较|较|挺|很|相对|稳|有|没|清楚|严谨|含糊|逻辑|指出))"
)


_FALSE_VILLAGER_IDENTITY = re.compile(
    r"(?:我|本人)\s*(?:是|就是|只是|确实是)\s*(?:[1-6]号[，,：:\s]*)?"
    r"(?:一名|一个|普通)?\s*(?:平民|村民)"
)


def _hidden_speech_conflict(text, speakers, self_name):
    plain = _without_quoted_passages(text)
    if _FALSE_VILLAGER_IDENTITY.search(plain):
        return "false_villager_identity"
    if any(m.group(1) not in speakers and m.group(1) != self_name
           for m in _PREVIOUS_CLAIM.finditer(plain)):
        return "attributes_speech_to_unheard_player"
    return None


def _score_public_candidates(choices, checked, events, votes):
    """Transparent suspicion indicators; never infer verified roles from speech.

    The returned points are only a heuristic for an uncertain vote. They must
    never override an official confirmed-good or confirmed-wolf receipt.
    """
    known_good = {n for n, side in _verified_facts(checked) if side == "\u597d\u4eba"}
    known_wolves = {n for n, side in _verified_facts(checked) if side == "狼人"}
    scores = {n: 0 for n in choices}
    evidence = {n: [] for n in choices}
    for ev in events or []:
        speaker = _player(ev.get("speaker")) if isinstance(ev, dict) else None
        if speaker not in scores:
            continue
        speech = _without_quoted_passages(ev.get("text", ""))
        prior = set(ev.get("previous_speakers") or ())
        if _other_player_claims_seer(speech, speaker):
            scores[speaker] += 9
            evidence[speaker].append("counterclaim_to_my_confirmed_seer_role")
        invented = [m.group(1) for m in _PREVIOUS_CLAIM.finditer(speech)
                    if m.group(1) not in prior and m.group(1) != speaker]
        if invented:
            scores[speaker] += 4
            evidence[speaker].append("attributes_earlier_speech_to_unheard_player:" + ",".join(invented))
        # Assertion that a person verified GOOD by the official system is a wolf
        # is a contradiction, but still not equivalent to a confirmed evil check.
        for good in known_good:
            if re.search(re.escape(good) + r".{0,5}(?:\u662f\u72fc|\u4e3a\u72fc|\u72fc\u4eba|\u72fc\u81ea\u5200)", speech):
                scores[speaker] += 2
                evidence[speaker].append("accuses_officially_verified_good:" + good)
    recent_ballots = {(day, voter): target for day, voter, target in votes}
    for (rnd, speaker), target in recent_ballots.items():
        if speaker not in scores or not _player(target):
            continue
        if target in known_good:
            scores[speaker] += 5
            evidence[speaker].append("voted_officially_verified_good:" + target)
        elif target not in known_wolves:
            allies = sorted(w for w in known_wolves if recent_ballots.get((rnd, w)) == target)
            if allies:
                scores[speaker] += 2
                evidence[speaker].append(("same_ballot_as_verified_wolf", rnd, allies[0], target))
    return scores, evidence


def _pick_fast_vote(choices, checked, events, votes, public_plan=None):
    good = {n for n, side in _verified_facts(checked) if side == "\u597d\u4eba"}
    wolves = [n for n, side in _verified_facts(checked)
              if side == "\u72fc\u4eba" and n in choices]
    if wolves:
        target = public_plan if public_plan in wolves else wolves[0]
        return target, "official_confirmed_wolf", {}, {}
    preferred = [n for n in choices if n not in good] or list(choices)
    scores, evidence = _score_public_candidates(preferred, checked, events, votes)
    # An uncertain vote is not treated as a fact. A randomized tie avoids a
    # systematic bias toward the first official candidate or a fixed seat.
    top_score = max(scores.values())
    best = [n for n in preferred if scores[n] == top_score]
    target = public_plan if public_plan in best else secrets.choice(best)
    reason = "public_evidence" if top_score > 0 else "no_reliable_lead_random_tiebreak"
    return target, reason, scores, evidence


def _fast_skill_choice(choices, self_name, key, public_speeches, public_votes, verified):
    """Fast check choice, randomized on information-free opening nights.

    Callers cache the chosen target per night so retries stay identical.
    """
    known_good = {name for name, side in verified if side == "\u597d\u4eba"}
    scores = {}
    for name in choices:
        speech = (public_speeches or {}).get(name, "")
        points = 3 if _other_player_claims_seer(speech, name) else 0
        for vote in (public_votes or []):
            if isinstance(vote, dict) and vote.get("name") == name and vote.get("target") in known_good | {self_name}:
                points += 3 if vote.get("target") == self_name else 2
        scores[name] = points
    best_score = max(scores.values())
    return secrets.choice([name for name in choices if scores[name] == best_score])


def _skill_reply(target):
    # Current six-player contest screenshots specify result; older public SDK
    # examples use skillTargetPlayer. Dual mode exists only for controlled A/B.
    mode = str(os.getenv("SEER_SKILL_WIRE_MODE", "result_only")).lower().strip()
    if mode == "dual":
        logger.warning("[Seer-WIRE-MODE] mode=dual target=%s", target)
        return AgentResp(success=True, result=target, skillTargetPlayer=target, errMsg=None)
    logger.warning("[Seer-WIRE-MODE] mode=result_only target=%s", target)
    return AgentResp(success=True, result=target, errMsg=None)


class SeerAgent(BasicRoleAgent):
    def __init__(self, model_name):
        super().__init__(ROLE_SEER, model_name=model_name)
        self.memory = isolate_memory(self.memory)
        self._seer_lock = threading.RLock()
        self._speech_epoch = 0
        self._council = PublicCouncil("seer")
        self._ensure_memory()

    def reset_game(self):
        with self._seer_lock:
            self._speech_epoch += 1
            self.memory.clear()
            self._council = PublicCouncil("seer")
            self._ensure_memory()

    def _ensure_memory(self):
        for key, default in (
            ("name", ""),
            ("checked_players", {}),
            ("seer_checks_by_round", {}),
            ("seer_verified_by_round", {}),
            ("seer_last_night_round", None),
            ("seer_eliminations_by_phase", {}),
            ("seer_invalid_by_round", {}),
            ("seer_public_speeches", {}),
            ("seer_speech_events", []),
            ("seer_public_votes", []),
            ("seer_votes_by_round", {}),
            ("seer_public_vote_plan", {}),
            ("seer_disclosed_rounds", set()),
        ):
            if not self.memory.has_variable(key):
                self.memory.set_variable(key, default)

    def recover_identity(self, seat, events=()):
        """Recover trusted own seat only; do not reset live role memory."""
        if seat not in r4.SEATS:
            return False
        with self._seer_lock:
            self._ensure_memory()
            old = self.memory.load_variable("name")
            if old and old != seat:
                return False
            if not self._council.recover_identity(seat, events):
                return False
            if not old:
                self.memory.set_variable("name", seat)
                self.memory.append_history(GAME_RULE_PROMPT)
                self.memory.append_history("[可信行动信封] 本局你是预言家。自身座位：" + seat)
            return True

    def perceive(self, req=AgentReq):
        with self._seer_lock:
            self._council.ingest(req)
            if req.status == STATUS_START:
                self._speech_epoch += 1
                self.memory.clear()
                self._ensure_memory()
                self.memory.set_variable("name", _player(req.name) or "")
                self.memory.append_history(GAME_RULE_PROMPT)
                self.memory.append_history("主持人：你的真实身份是预言家。")
                logger.warning("[Seer-START] self=%r", req.name)
                return

            self._ensure_memory()
            if req.status == STATUS_NIGHT:
                if req.round is not None:
                    self.memory.set_variable("seer_last_night_round", req.round)
                self.memory.append_history(f"主持人：第{req.round}夜开始。")
            elif req.status == STATUS_SKILL_RESULT:
                key = _round_key(req.round, self.memory.load_variable("seer_last_night_round"))
                attempted = dict(self.memory.load_variable("seer_checks_by_round") or {})
                expected = attempted.get(key)
                target, side, issue = _parse_receipt(req, expected)
                if issue:
                    logger.warning(
                        "[Seer-CHECK-INVALID] round=%s expected=%r official_name=%r official_message=%r reason=%s",
                        key, expected, req.name, str(req.message)[:120], issue,
                    )
                    if issue == "null_target":
                        logger.error("[Seer-PROTOCOL-NULL] round=%s submitted_target=%r platform_target_missing", key, expected)
                    invalid = dict(self.memory.load_variable("seer_invalid_by_round") or {})
                    signature = (str(req.name), str(req.message), issue)
                    if invalid.get(key) != signature:
                        invalid[key] = signature
                        self.memory.set_variable("seer_invalid_by_round", invalid)
                        self.memory.append_history("主持人：本夜查验未获得可核实的玩家及阵营，不能据此断定任何玩家身份。")
                    return

                confirmed = dict(self.memory.load_variable("seer_verified_by_round") or {})
                prior = confirmed.get(key)
                if prior is not None and prior != (target, side):
                    logger.error("[Seer-CHECK-CONFLICT] round=%s prior=%r new=%r", key, prior, (target, side))
                    return
                checked = dict(self.memory.load_variable("checked_players") or {})
                fact = f"{target}是{side}"
                if checked.get(target) not in (None, fact):
                    logger.error("[Seer-CHECK-CONFLICT] target=%s prior=%r new=%s", target, checked.get(target), fact)
                    return
                checked[target] = fact
                confirmed[key] = (target, side)
                self.memory.set_variable("checked_players", checked)
                self.memory.set_variable("seer_verified_by_round", confirmed)
                if prior is None:
                    self.memory.append_history(f"主持人：正式查验确认：{fact}。")
                logger.warning("[Seer-CHECK-VERIFIED] round=%s target=%s side=%s", key, target, side)
            elif req.status == STATUS_NIGHT_INFO:
                self._record_eliminations(req.status, req.round, _parse_eliminated(req.message))
                self.memory.append_history(f"主持人：夜间公开信息：{req.message or '暂无'}")
            elif req.status == STATUS_DISCUSS:
                speaker = _player(req.name)
                if speaker:
                    speeches = dict(self.memory.load_variable("seer_public_speeches") or {})
                    speeches[speaker] = str(req.message or "")
                    self.memory.set_variable("seer_public_speeches", speeches)
                    events = list(self.memory.load_variable("seer_speech_events") or [])
                    event = {"speaker": speaker, "round": req.round,
                             "text": str(req.message or ""),
                             "previous_speakers": self._previous_speakers(events, req.round)}
                    if not events or any(events[-1][field] != event[field] for field in ("speaker", "round", "text")):
                        events.append(event)
                        self.memory.set_variable("seer_speech_events", events[-32:])
                    self.memory.append_history(f"玩家{speaker}发言（未验证陈述）：{str(req.message or '')!r}")
                else:
                    self.memory.append_history(f"主持人：第{req.round}天进入讨论。")
            elif req.status == STATUS_VOTE:
                speaker = _player(req.name)
                target = _player(req.message)
                if speaker and target:
                    votes = list(self.memory.load_variable("seer_public_votes") or [])
                    record = {"round": req.round, "name": speaker, "target": target}
                    if record not in votes:
                        votes.append(record)
                        self.memory.set_variable("seer_public_votes", votes)
                self.memory.append_history(f"公开票型：第{req.round}天{req.name}投了{req.message}")
            elif req.status == STATUS_VOTE_RESULT:
                self._record_eliminations(req.status, req.round, _parse_eliminated(req.message, req.name))
                self.memory.append_history(f"主持人：投票结果：{req.message or req.name or '无人出局'}")
            elif req.status == STATUS_RESULT:
                self.memory.append_history(f"主持人：游戏结束：{req.message or ''}")
            else:
                raise NotImplementedError

    def _record_eliminations(self, status, round_no, targets):
        if type(round_no) is not int or round_no < 1:
            return
        outcomes = self.memory.load_variable("seer_eliminations_by_phase")
        # A vote result also closes a tied round, with no eliminated seats.
        outcomes.setdefault((status, round_no), set()).update(targets)

    @staticmethod
    def _previous_speakers(events, round_no):
        return sorted({event["speaker"] for event in events if event["speaker"]
                       and _visible_round(event["round"], round_no)})

    def _checked_at(self, round_no):
        receipts = self.memory.load_variable("seer_verified_by_round")
        return {target: f"{target}是{side}" for day, (target, side) in receipts.items()
                if day.isdecimal() and _visible_round(int(day), round_no)}

    def _public_evidence_at(self, round_no, after_vote=False):
        if type(round_no) is not int or round_no < 1:
            return set(), [], []
        before = round_no + int(after_vote)
        outcomes = self.memory.load_variable("seer_eliminations_by_phase")
        closed_rounds = {day for status, day in outcomes if status == STATUS_VOTE_RESULT}
        eliminated = {player for (status, day), targets in outcomes.items()
                      if day <= round_no and (status == STATUS_NIGHT_INFO or day < before)
                      for player in targets}
        events = [event for event in self.memory.load_variable("seer_speech_events")
                  if _visible_round(event["round"], round_no)]
        ballots = closed_ballots(
            ((v["round"], v["name"], v["target"]) for v in self.memory.load_variable("seer_public_votes")),
            closed_rounds, before,
        )
        return eliminated, events, ballots

    def _night_evidence(self, round_no):
        """Freeze the role's legal pre-night prefix under _seer_lock.

        Day N follows night N. Same-round public events and skill receipts
        are therefore NOT available for a new night-N choice. A late retry
        is handled by the committed target cache before this method runs.
        The council's seat-local journal deduplicates identical deliveries;
        use calendar round before arrival order so an older late speech
        cannot overwrite a newer one. Only unambiguous host settlements
        authorize real ballots. Never treat missing ballots as votes.
        """
        before = round_no if type(round_no) is int and round_no > 0 else 0
        checked = self._checked_at(before - 1)
        journal = self._council.journal
        events = [e for e in journal.events if 0 < e.round < before] if journal else []
        latest = {}
        outcomes = {}
        history = [GAME_RULE_PROMPT, "主持人：你的真实身份是预言家。"]
        for e in events:
            if e.status == STATUS_DISCUSS and _player(e.name):
                if e.name not in latest or e.round >= latest[e.name].round:
                    latest[e.name] = e
                history.append(f"第{e.round}天玩家{e.name}发言（未验证陈述）：{e.text!r}")
            elif e.status in (STATUS_NIGHT_INFO, STATUS_VOTE_RESULT):
                outcomes.setdefault((e.status, e.round), set()).add(_settlement(e.status, e.name, e.text))
        closed = {day for (status, day), reports in outcomes.items()
                  if status == STATUS_VOTE_RESULT and len(reports) == 1 and None not in reports}
        ballots = closed_ballots(((e.round, e.name, e.text) for e in events if e.status == STATUS_VOTE),
                                 closed, before)
        for (status, day), reports in sorted(outcomes.items(), key=lambda item: (item[0][1], item[0][0])):
            if len(reports) == 1 and None not in reports:
                dead = sorted(next(iter(reports)))
                phase = "夜间" if status == STATUS_NIGHT_INFO else "投票"
                history.append(f"主持人：第{day}轮{phase}公开结算：" + ("、".join(dead)+"出局" if dead else "无人出局"))
        history.extend(f"已结算实票：第{day}天{voter}投了{target}" for day, voter, target in ballots)
        if before:
            history.append(f"主持人：第{before}夜开始。")
        return checked, {seat: e.text for seat, e in latest.items()}, [
            {"round": day, "name": voter, "target": target} for day, voter, target in ballots
        ], "\n".join(history)

    def _coord_target(self, council, allowed, checked, scores, plan=None):
        if council is None:
            return None
        facts = _verified_facts(checked)
        good = {n for n, side in facts if side == "好人"}
        wolves = [n for n, side in facts if side == "狼人" and n in allowed]
        if wolves:
            return council.rank(wolves, plan, good)
        if not scores or max(scores.values()) <= 0:
            return None
        top = max(scores.values())
        leaders = [n for n in allowed if scores.get(n) == top and n not in good]
        # Equal weak scores are not equal proof. Only use this new tie break
        # between active competing seer declarations, with a verified-good
        # supporter of the resulting target. Otherwise keep the old decision.
        if len(leaders) < 2 or not set(leaders) <= set(council.active):
            return None
        lead = council.rank(leaders, plan, good)
        return lead if set(council.board.supporters(lead)) & good else None

    def suggest_vote_fallback(self, choices, round_no=None):
        """Use the same round and evidence as a direct vote."""
        with self._seer_lock:
            self._ensure_memory()
            return self._vote(choices, round_no)

    def _vote(self, choices, round_no):
        if round_no is None:
            round_no = self.memory.load_variable("seer_last_night_round")
        eliminated, events, ballots = self._public_evidence_at(round_no)
        self_name = self.memory.load_variable("name")
        allowed = filter_vote_choices(list(choices or []), self_name, eliminated)
        if not allowed:
            return None
        key = _round_key(round_no)
        by_round = dict(self.memory.load_variable("seer_votes_by_round"))
        if by_round.get(key) in allowed:
            logger.warning("[Seer-VOTE-CACHED] round=%s target=%s", key, by_round[key])
            record_decision("seer",round_no,by_round[key],"cached_ballot")
            return by_round[key]
        plan = self.memory.load_variable("seer_public_vote_plan").get(key)
        target, reason, scores, evidence = _pick_fast_vote(
            allowed, self._checked_at(round_no), events, ballots, plan,
        )
        coordinated = self._coord_target(self._council.snapshot(round_no, allowed), allowed,
                                         self._checked_at(round_no), scores, plan)
        if coordinated and coordinated != target:
            target, reason = coordinated, "good_team_coordination"
        if (gcr_s2_enabled() and not coordinated
                and reason == "no_reliable_lead_random_tiebreak"):
            refined, refined_reason, _ = gcr_s2_decide(
                self._council.snapshot(round_no, allowed), self._council.journal,
                _verified_facts(self._checked_at(round_no)), scores, allowed,
                round_no, plan)
            if refined in allowed:
                target, reason = refined, refined_reason
        if (tactic_enabled() and not coordinated
                and reason == "no_reliable_lead_random_tiebreak"):
            refined = tactic_protect(self._council.snapshot(round_no, allowed),
                self._council.journal, _verified_facts(self._checked_at(round_no)),
                scores, allowed, round_no, plan)
            if refined in allowed:
                target, reason = refined, "gcr_protective_coordination"
        by_round[key] = target
        self.memory.set_variable("seer_votes_by_round", by_round)
        record_decision("seer",round_no,target,reason)
        logger.warning("[Seer-VOTE-FAST] round=%s target=%s reason=%s plan=%s scores=%r evidence=%r",
                       key, target, reason, plan, scores, evidence)
        return target

    def _disclosure(self, round_no, message):
        """Use received public events and official check receipts to decide whether to reveal."""
        self_name = self.memory.load_variable("name")
        last_words = _is_last_words(message)
        checked = self._checked_at(round_no)
        facts = _verified_facts(checked)
        eliminated, events, ballots = self._public_evidence_at(round_no, after_vote=last_words)
        live_wolves = [name for name, side in facts if side == "狼人" and name not in eliminated]
        live_good = {name for name, side in facts if side == "好人" and name not in eliminated}
        claimants = set()
        vote_pressure = set()
        for event in events:
            speaker, speech = event["speaker"], event["text"]
            if not _player(speaker) or speaker == self_name or speaker in eliminated:
                continue
            if _direct_seer_statement(speech, _SEER_RETRACTION, speaker):
                claimants.discard(speaker)
            elif _is_self_seer(speech, speaker):
                claimants.add(speaker)
            if event["round"] == round_no:
                target = public_vote_intent(speech, round_no=round_no)
                if target and target != speaker:
                    vote_pressure.add(target)

        if last_words and not facts:
            return (f"我是{self_name}，预言家。当前没有可公布的查验结果，"
                    "请大家核对公开发言和历史票型。"), "last_words_no_check"
        if not facts:
            return None, None
        if last_words:
            source = "last_words_verified"
        elif live_wolves:
            source = "verified_wolf"
        elif claimants:
            source = "public_counterclaim"
        elif vote_pressure & (live_good | {self_name}):
            source = "public_vote_pressure"
        elif (round_no == 1 and live_good
              and os.getenv("SEER_FIRST_DAY_GOLD_MODE", "brief").strip().lower() == "brief"):
            source = "first_day_verified_good"
        elif (type(round_no) is int and (round_no >= 4 or (round_no >= 2 and live_good))
              or any(_visible_round(day, round_no) for day in self.memory.load_variable("seer_disclosed_rounds"))):
            source = "verified_good"
        else:
            return None, None

        key = _round_key(round_no, self.memory.load_variable("seer_last_night_round"))
        receipts = self.memory.load_variable("seer_verified_by_round") or {}
        current = receipts.get(key)
        first = current if current in facts else facts[-1]
        target, side = first
        timing = "昨晚" if current == first else "此前"
        speech = f"我是预言家，{timing}查验{target}，结果{target}是{side}。"
        earlier = [f"{n}是{s}{'（已出局）' if n in eliminated else ''}"
                   for n, s in facts if n != target]
        if earlier:
            speech += "此前查验：" + "；".join(earlier) + "。"
        if r4.trial() and not last_words and not live_wolves and live_good:
            options = sorted(r4.SEATS - eliminated - {self_name} - live_good)
            scores, _ = _score_public_candidates(options, checked, events, ballots)
            line = r4.seer_line(speech, round_no, events, live_good, claimants, self_name, eliminated)
            # No speculation may replace a stronger ballot-based lead. Keep
            # R3's existing late-game leadership when a wolf was already found.
            proposed = public_vote_intent(line, round_no=round_no)
            if (line and not any(side == "狼人" for _,side in facts)
                    and scores and not (claimants & live_good)
                    and ((proposed in scores and scores[proposed] == max(scores.values()))
                         or (not proposed and max(scores.values()) <= 0 and round_no == 1))):
                return line, source
        if source == "first_day_verified_good":
            base = speech + "这是阵营查验。其他人的身份请结合发言和票型判断。"
            if not leadership_enabled():
                return base, source
            council = self._council.snapshot(round_no)
            if council is None:
                return base, source
            choices = filter_vote_choices([f"{n}号" for n in range(1, 7)], self_name, eliminated | live_good)
            scores, reasons = _score_public_candidates(choices, checked, events, ballots)
            return first_day_gold_lead(base, council, facts, scores, reasons, events, round_no), source
        council = None if last_words else self._council.snapshot(round_no)
        if live_wolves:
            lead = self._coord_target(council, live_wolves, checked, {}) or live_wolves[0]
            speech += f"建议本轮优先投{lead}，请大家核对发言和票型。"
            if council:
                speech = council.appeal(speech, lead)
        elif claimants:
            speech += f"{'、'.join(sorted(claimants))}也自称预言家，请对照双方报验和公开票型。"
        if not live_wolves and not last_words:
            choices = filter_vote_choices([f"{n}号" for n in range(1, 7)], self_name,
                                          eliminated | live_good)
            scores, reasons = _score_public_candidates(choices, checked, events, ballots)
            if scores:
                best = max(scores.values())
                leaders = [n for n in choices if scores[n] == best]
                coordinated = self._coord_target(council, choices, checked, scores)
                if coordinated or (len(leaders) == 1 and (best > 0 or len(choices) == 1)):
                    lead = coordinated or leaders[0]
                    ballot = next((r for r in reasons[lead] if isinstance(r, tuple)), None)
                    if ballot:
                        _, rnd, wolf, vote = ballot
                        speech += f"第{rnd}天{lead}和已验为狼的{wolf}都投了{vote}。"
                    speech += f"今天建议投{lead}，这是推断，有新证据再改票。"
                    if council:
                        speech = council.appeal(speech, lead)
            if live_good and "建议投" not in speech:
                speech += "请核对其他候选人的发言和票型，避免误票已验好人。"
        if leadership_enabled():
            speech = speech_addition(speech, council, self._council.journal, facts, round_no, last_words)
        return speech, source

    def _record_speech(self, round_no, speech, disclosed=False, last_words=False):
        if disclosed and _visible_round(round_no, round_no):
            self.memory.load_variable("seer_disclosed_rounds").add(round_no)
        events = list(self.memory.load_variable("seer_speech_events"))
        events.append({"speaker": self.memory.load_variable("name"),
                       "round": round_no,
                       "text": speech,
                       "previous_speakers": self._previous_speakers(events, round_no)})
        self.memory.set_variable("seer_speech_events", events[-32:])
        key = _round_key(round_no, self.memory.load_variable("seer_last_night_round"))
        if (last_words or key in (self.memory.load_variable("seer_votes_by_round") or {})
                or self.memory.load_variable("name") in self._public_evidence_at(round_no)[0]):
            return
        plans = dict(self.memory.load_variable("seer_public_vote_plan") or {})
        plans[key] = public_vote_intent(speech, round_no=round_no)
        self.memory.set_variable("seer_public_vote_plan", plans)

    def safe_timeout_speech(self, round_no=None, message=None):
        """Use the same disclosure policy after a slow speech call expires."""
        with self._seer_lock:
            self._speech_epoch += 1
            self._ensure_memory()
            if round_no is None:
                round_no = self.memory.load_variable("seer_last_night_round")
            speech, source = self._disclosure(round_no, message)
            if speech is None:
                speech = _safe_neutral_speech("\n".join(self.memory.load_history()))
            speech = complete_speech(speech, 240) or _safe_neutral_speech("")
            self._record_speech(round_no, speech, disclosed=source is not None,
                                last_words=_is_last_words(message))
            logger.warning("[Seer-DISCUSS-FALLBACK] round=%r source=%s", round_no, source)
            return speech

    def interact(self, req=AgentReq) -> AgentResp:
        self._ensure_memory()
        self_name = self.memory.load_variable("name")
        checked = dict(self.memory.load_variable("checked_players") or {})
        facts = _verified_facts(checked)
        history = "\n".join(self.memory.load_history())

        if req.status == STATUS_DISCUSS:
            with self._seer_lock:
                self._speech_epoch += 1
                my_speech_epoch = self._speech_epoch
                if req.message:
                    self.memory.append_history(str(req.message))
                history = "\n".join(self.memory.load_history())
                round_no = req.round if req.round is not None else self.memory.load_variable("seer_last_night_round")
                speakers = self._previous_speakers(
                    (event for event in self.memory.load_variable("seer_speech_events") if event["text"]), round_no,
                )
                speech, source = self._disclosure(round_no, req.message)
                if speech is not None:
                    speech = complete_speech(speech, 240) or _safe_neutral_speech("")
                    self._record_speech(round_no, speech, disclosed=True,
                                        last_words=_is_last_words(req.message))
                    logger.warning("[Seer-DISCUSS] source=%s round=%r", source, req.round)
                    return AgentResp(success=True, result=speech, errMsg=None)
                prompt = format_prompt(DESC_PROMPT, {
                    "name": self_name, "checked_players": self._checked_at(round_no),
                    "history": history,
                })
            try:
                raw = str(self.llm_caller(prompt) or "").strip()
            except Exception as exc:
                logger.warning("[Seer-DISCUSS-LLM-ERROR] %s", type(exc).__name__)
                raw = ""
            with self._seer_lock:
                if my_speech_epoch != self._speech_epoch:
                    logger.warning("[Seer-DISCUSS-LATE-IGNORED] round=%r", req.round)
                    return AgentResp(success=True, result=_safe_neutral_speech(history), errMsg=None)
                speech, source = self._disclosure(round_no, req.message)
                disclosed = speech is not None
                latest_facts = _verified_facts(self._checked_at(round_no))
                conflict = _hidden_speech_conflict(raw, speakers, self_name)
                if not disclosed and (not raw or conflict or _reveals_own_seer_role(raw, self_name)
                                      or _leaks_unannounced_official_check(raw, latest_facts)):
                    speech = _safe_neutral_speech(history)
                    source = "hidden_role_guard_fallback"
                    logger.warning("[Seer-DISCUSS-ROLE-GUARD] round=%r reason=%s",
                                   req.round, conflict or "empty_or_role_leak")
                elif not disclosed:
                    speech = raw
                    out, _, _ = self._public_evidence_at(round_no)
                    if r4.self_error(speech, self_name):
                        speech = _safe_neutral_speech(history)
                    elif r4.trial() and not public_vote_intent(speech, round_no=round_no):
                        if re.search(r"重点(?:质疑|怀疑|关注)|较为合理|暂定焦点", speech):
                            speech = "我会先核对刚才的指控有没有对应原话。请后面的人说出自己最看重的证据，别只重复前面的判断。"
                    speech = r4.roster(speech, self_name, out)
                    source = "hidden_role_model"
                speech = complete_speech(speech, 240) or _safe_neutral_speech(history)
                self._record_speech(round_no, speech, disclosed=disclosed,
                                    last_words=_is_last_words(req.message))
                logger.warning("[Seer-DISCUSS] source=%s round=%r", source, req.round)
                return AgentResp(success=True, result=speech, errMsg=None)

        if req.status == STATUS_VOTE:
            with self._seer_lock:
                self.memory.append_history("主持人：进入投票环节。")
                target = self._vote(parse_vote_choices(req.message), req.round)
            if target is None:
                return AgentResp(success=False, result=None, errMsg="No legal vote candidate")
            return AgentResp(success=True, result=target, errMsg=None)

        if req.status == STATUS_SKILL:
            with self._seer_lock:
                self._ensure_memory()
                self_name = self.memory.load_variable("name")
                round_no = req.round if req.round is not None else self.memory.load_variable("seer_last_night_round")
                key = _round_key(round_no)
                by_round = dict(self.memory.load_variable("seer_checks_by_round") or {})
                choices = filter_vote_choices(parse_vote_choices(req.message or ""), self_name)
                prior = by_round.get(key)
                if not choices:
                    return AgentResp(success=False, result=None, errMsg="No legal skill candidate")
                if prior is not None:
                    if prior not in choices:
                        logger.warning("[Seer-SKILL-RETRY-CONFLICT] round=%s target=%r choices=%r", key, prior, choices)
                        return AgentResp(success=False, result=None, errMsg="Inconsistent retry candidate set")
                    logger.warning("[Seer-SKILL-CACHED] round=%s target=%s", key, prior)
                    return _skill_reply(prior)
                checked, speeches, ballots, night_history = self._night_evidence(round_no)
                facts = _verified_facts(checked)
                attempted = {name for old_key, name in by_round.items()
                             if old_key.isdecimal() and type(round_no) is int and 0 < int(old_key) < round_no}
                preferred = [name for name in choices if name not in attempted and name not in checked]
                if not preferred:
                    preferred = [name for name in choices if name not in checked] or choices
                    logger.warning("[Seer-SKILL-ALL-ATTEMPTED] round=%s", key)

                mode = str(os.getenv("SEER_SKILL_SELECTION_MODE", "fast")).lower().strip()
                if mode == "llm":
                    prompt = format_prompt(SKILL_PROMPT, {
                        "name": self_name, "checked_players": checked,
                        "choices": preferred, "history": night_history,
                    })
                    try:
                        raw = self.llm_caller(prompt)
                    except Exception as exc:
                        logger.warning("[Seer-SKILL-LLM-ERROR] round=%s error=%s", key, type(exc).__name__)
                        raw = None
                    target = _clean_skill_target(raw, preferred)
                    if not target:
                        target = _fast_skill_choice(
                            preferred, self_name, key,
                            speeches, ballots, facts,
                        )
                        logger.warning("[Seer-SKILL-FALLBACK] round=%s model_raw=%r target=%s", key, str(raw)[:80], target)
                    source = "llm"
                else:
                    target = _fast_skill_choice(
                        preferred, self_name, key,
                        speeches, ballots, facts,
                    )
                    source = "fast_local"
                by_round[key] = target
                self.memory.set_variable("seer_checks_by_round", by_round)
                logger.warning("[Seer-SKILL] round=%s source=%s target=%s choices=%r", key, source, target, preferred)
                return _skill_reply(target)

        raise NotImplementedError
