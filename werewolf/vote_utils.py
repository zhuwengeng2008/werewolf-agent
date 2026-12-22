"""狼人杀投票目标清洗和安全过滤。

注意：平台的 vote.message 是逗号分隔的可投玩家名单，响应 result
必须是该名单中的一个精确名称。这里不负责判断谁是狼人。
"""
import json
import logging
import re
import unicodedata
from typing import NamedTuple, Optional

logger = logging.getLogger("pku_agent.vote")
_PLAYER_RE = re.compile(r"[1-6]号")
_VOTE_CUE_RE = re.compile(
    r"(?:最终(?:决定)?(?:选择|投给|投票给|投)|"
    r"改投|决定投(?:给)?|"
    r"我(?:今天|现在|会|要|决定|选择)?投(?:票)?(?:给)?|"
    r"(?:投票|出票)(?:目标|对象|给)?|"
    r"建议(?:优先)?(?:投|出)|"
    r"(?:选择|倾向|票投给)|"
    r"result\s*[:=]|target\s*[:=])"
    r"\s*[:：=]?\s*(?:给)?\s*([1-6])\s*号?",
    re.I,
)
_NEGATION_BEFORE = re.compile(r"(?:不|别|不要|不能|勿|不应该|不要去)\s*$")


def is_tied_vote_result(message):
    """Recognize the host's closed ballot result."""
    text = unicodedata.normalize("NFKC", str(message or "")).strip()
    return bool(re.fullmatch(r"(?:投票结果\s*:\s*)?平票(?:[,、\s]*无人出局)?[。.!]?", text))


def parse_vote_choices(message):
    """只接受官方名单中的单独玩家编号；不从任意正文猜测候选人。"""
    if not isinstance(message, str):
        return []
    out = []
    for token in re.split(r"[,，、;；\s]+", unicodedata.normalize("NFKC", message)):
        token = token.strip()
        if _PLAYER_RE.fullmatch(token) and token not in out:
            out.append(token)
    return out


def filter_vote_choices(choices, self_name=None, wolf_teammates=()):
    """删除已知不合理目标；调用方需确认队友信息来自可靠系统消息。"""
    forbidden = {str(x).strip() for x in (wolf_teammates or ()) if x}
    if self_name:
        forbidden.add(str(self_name).strip())
    return [name for name in choices if name not in forbidden]


def _atomic_target(value, allowed):
    if value is None:
        return None
    s = unicodedata.normalize("NFKC", str(value)).strip()
    # 只处理整段为一个玩家名/玩家编号的输出。
    s = s.strip(" \t\r\n`*'\"。.!！?？,，;；:：()（）[]【】")
    if s in allowed:
        return s
    if re.fullmatch(r"[1-6]", s) and s + "号" in allowed:
        return s + "号"
    return None


def extract_vote_target(raw_result, choices, forbidden=()):
    """解析模型给出的明确投票对象，无法可靠识别时返回 None。

    兼容旧用法 extract_vote_target(raw_result, choices)。绝不在此处随机兜底。
    """
    allowed = [str(x).strip() for x in choices if str(x).strip()]
    blocked = {str(x).strip() for x in (forbidden or ()) if x}
    allowed = [x for x in dict.fromkeys(allowed) if x not in blocked]
    if not allowed:
        logger.warning("[VOTE-NO-CHOICES]")
        return None

    target = _atomic_target(raw_result, allowed)
    if target:
        return target
    if raw_result is None:
        return None
    raw = unicodedata.normalize("NFKC", str(raw_result)).strip()
    if not raw:
        return None

    # JSON 中明确给出的目标优先，避免将解释里提及的玩家误当成目标。
    if raw.startswith("{"):
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                for key in ("result", "vote", "target", "vote_target"):
                    if key in data:
                        target = _atomic_target(data[key], allowed)
                        if target:
                            return target
        except (TypeError, ValueError):
            pass

    # 去掉 Markdown 格式符，再匹配明确的投票意向（而不是随便提到的号码）。
    plain = re.sub(r"[`*'\"【】\[\]()]", "", raw)
    matches = []
    for match in _VOTE_CUE_RE.finditer(plain):
        target = match.group(1) + "号"
        if target not in allowed:
            continue
        # 避免“不要投3号”“别投3号”被当成投票意向。
        prefix = plain[max(0, match.start() - 7): match.start()]
        if _NEGATION_BEFORE.search(prefix):
            continue
        matches.append(target)
    if matches:
        # 多次明确建议，以最后一次为准：例如“先投2号，不，改投3号”。
        return matches[-1]

    logger.warning("[VOTE-UNPARSED] raw_preview=%r allowed=%r", raw[:100], allowed)
    return None


# A bare numeral is a seat only after an explicit voting cue and at a token
# boundary.  "投3票", "投30号" and numbers in explanations are not seats.
_INTENT_SEAT = r"(?P<seat>[1-6])(?![0-9])(?:\s*号|(?=\s*(?:$|[,，:：、;；/]|或|还是|和|与)))"
_PUBLIC_VOTE_INTENT = re.compile(
    r"(?P<cue>(?:我(?:的)?|当前|今天|本轮|这轮|暂定)?主票(?:先)?(?:投给|投|给)|"
    r"暂定主票|我的主票|本轮主票|我今天主投|我主投|"
    r"(?:今天|本轮|这轮)?我(?:的|这|这一|一)?票(?:先)?(?:投给|给)|"
    r"我(?:今天|本轮|这轮|现在|这边)?\s*(?:暂(?:先|定|优先)?|先|优先|决定|准备|会|要|"
    r"倾向(?:今天|本轮)?(?:先)?|建议(?:先)?|坚持|选择|重点怀疑并)?\s*(?:投票给|票投给|投给|投|出)|"
    r"(?:建议|请|今天|本轮)(?:大家|好人|我们|全员|今天|本轮)?"
    r"(?:必须|优先|集中(?:票力)?|统一|全票|先)*\s*(?:集中票给|集中票|统一票给|统一票|投票给|投给|投|出)|"
    r"暂优先投|改投|转投|改票(?:为|到)|归票|全票出|集中票出|(?<![\u4e00-\u9fff])(?:主票|先投))"
    r"\s*(?:[:：]|是|为)?\s*(?:[:：]\s*)?" + _INTENT_SEAT
)
_QUOTED_TEXT = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"]*"|‘[^’]*’')
_UNCERTAIN_INTENT = re.compile(r"如果|假如|假设|倘若|万一|即使|除非|只要|若|否则")
_REPORT_SUBJECT = r"(?:[1-6]号|别人|有人|某人|他|她|对方)"
_REPORT_TIME = r"(?:刚才|刚刚|刚|此前|先前|之前|曾经|曾|昨天|明确|公开|又|也)*"
_REPORTED_INTENT = re.compile(_REPORT_SUBJECT + r"\s*" + _REPORT_TIME
                              + r"\s*(?:说|表示|声称|主张|建议|喊|要求|让|劝|转述|引用)")
_PAST_INTENT = re.compile(r"昨天|昨晚|前天|上(?:一)?轮|上一天|此前|之前|刚才")
# Generic cues can be used by the speaker, but not when another player is
# their grammatical subject ("3号建议投4号", "3号都归票4").
_OTHER_SUBJECT = re.compile(
    r"(?:[1-6]\s*号?|他|她|别人|对方|他们)"
    r"(?:一上来就|上来就|直接|立刻|马上|已经|就|都|也|仍|的|在|正|又|先|明确|强烈|准备|会|要|倾向|决定|表示|建议|说)*\s*$"
)

# A named player's opening-position commentary is not the speaker's ballot.
# Keep this separate from _OTHER_SUBJECT (also used for public-risk features).
# Do not scan arbitrary text between a seat and a cue: a first-person or
# imperative clause may follow the named seat. Only this bounded form is new.
_OTHER_OPENING_VOTE_SUBJECT = re.compile(
    r"^\s*(?:但|而|不过|另外|同时|至于)?\s*[1-6]号\s*"
    r"(?:首置位|前置位|后置位|末置位|起手|开局)"
    r"(?:\s*(?:无信息|没有信息|无依据|没有依据|无理由|没有理由|"
    r"在无信息时|在无依据时|在没有信息时|在没有依据时))?"
    r"\s*(?:即|就|便|直接|马上|立刻|急着|先|强行)?\s*$"
)


_NEGATIVE_OR_HEDGE = re.compile(
    r"备选|备用|次选|暂定焦点|不确定|可能|还没(?:有)?决定|尚未决定|是否|"
    r"(?:不(?:是|再|想|愿意|打算|准备|倾向|赞成|同意|认为|希望|建议|主张)?|"
    r"没有|没|并非|无意|拒绝|别|禁止|取消|放弃|反对|否认|撤回)"
    r"(?:再|要|会|应(?:该)?|能|想|说|建议|今天|本轮|现在|大家)*\s*$"
)
_MULTI_TARGET = re.compile(
    r"^\s*(?:[,，]?\s*(?:或(?:者)?|还是|与|和|、|/|及|以及|再投)\s*"
    r"(?:我)?(?:改投|转投|投(?:给)?)?\s*[1-6](?![0-9])|"
    r"[,，]\s*[1-6](?![0-9])\s*号?\s*(?=$|[,，、/]))"
)
_POST_CONDITION = re.compile(
    r"^\s*(?:(?:如果|若|只要|除非|才|还是不|是不可能)|"
    r"[,，;；]\s*(?:前提是|条件是|只有|只要|除非|(?:如果|若)[^,，;；]*才))"
)
_UNQUOTED_REPORT = re.compile(
    _REPORT_SUBJECT + r"\s*" + _REPORT_TIME
    + r"\s*(?:说|表示|声称|主张|喊|要求|转述|引用)\s*:\s*"
    + r"(?:我|今天|本轮|主票|暂定|建议)"
)
_CANCEL_INTENT = re.compile(
    r"(?:^|(?<=[,，;；]))\s*(?:我(?:今天|本轮|现在)?|(?:今天|本轮|现在)(?:我)?)?\s*"
    r"(?:(?:取消|撤回|放弃)(?:我的|之前的|原来的|原先的|刚才的)*主票"
    r"(?:\s*[:：]?\s*([1-6])(?![0-9])\s*号?)?|"
    r"(?:不再|不|暂不|暂时不)(?:建议|打算|准备)?(?:跟票|投票给|投给|投|出)"
    r"(?:\s*([1-6])(?![0-9])\s*号?|任何人|任何玩家)?)"
    r"(?:了)?(?=\s*(?:$|[,，;；]))"
)


_ROUND_REFERENCE = re.compile(r"第([0-9]+|[一二三四五六七八九十]+)(?:天|轮|日)")
_CHINESE_ROUND = dict(zip("一二三四五六七八九十", range(1, 11)))
_SHORT_ROUND_REFERENCE = re.compile(r"(?<![A-Za-z0-9])[Rr]([1-4])(?![0-9])")


def _round_references(clause):
    return _ROUND_REFERENCE.findall(clause) + _SHORT_ROUND_REFERENCE.findall(clause)



# Exclude criticism of another speaker's call. Keep the subject grammar
# separate from risk features, which also use _OTHER_SUBJECT.
_CRITICISM = re.compile(
    r"(?:[1-6]号|他|她|对方)(?:在)?(?:没有|无|缺乏|没)(?:任何|明确|硬|实际|具体)?"
    r"(?:查杀|报验|验人|查验|依据|理由|证据)(?:的情况下|时)?(?:却|就|还|仍|也)?(?:直接|强行|执意|急着)?\s*$"
)


class PublicVoteRead(NamedTuple):
    target: Optional[str]
    kind: str
    state: str


def public_vote_read(speech, *, round_no=None):
    """Read one explicit current preference, not a prediction or a role fact.

    Conditional alternatives and backup targets do not replace a clear plan.
    Conflicting unconditional targets require an explicit change; ambiguity
    returns None.  This is deliberately a bounded grammar, not Chinese NLU.
    If given, round_no prevents a past explicit day reference from becoming a
    current preference. Alive status and trust in new evidence remain caller
    obligations.
    """
    text = _QUOTED_TEXT.sub(" [引语] ", unicodedata.normalize("NFKC", str(speech or "")))
    # Unquoted direct speech has no reliable end boundary. Do not claim to
    # know whether later first-person sentences belong to the current speaker.
    if _UNQUOTED_REPORT.search(text):
        return PublicVoteRead(None, "none", "unquoted_report")
    target, ambiguous = None, False
    kinds = set()
    skipped = False
    withdrawn = False
    # A semicolon does not necessarily end the scope of a conditional.
    sentences = re.split(r"([。.!！?？\n])", text)
    for index in range(0, len(sentences), 2):
        sentence = sentences[index]
        ending = sentences[index + 1] if index + 1 < len(sentences) else ""
        if re.match(r"^\s*(?:前提是|条件是|除非)", sentence):
            target, ambiguous = None, True
            kinds.clear()
            skipped = True
            continue
        events = [(m.start(), False, m) for m in _PUBLIC_VOTE_INTENT.finditer(sentence)]
        events += [(m.start(), True, m) for m in _CANCEL_INTENT.finditer(sentence)]
        for _, cancellation, match in sorted(events, key=lambda item: item[0]):
            prior = sentence[:match.start()]
            clause = re.split(r"[,，;；]", prior)[-1]
            after = sentence[match.end():]
            if (_UNCERTAIN_INTENT.search(prior) or _REPORTED_INTENT.search(prior)
                    or _PAST_INTENT.search(clause) or _NEGATIVE_OR_HEDGE.search(clause)):
                skipped = True
                continue
            if type(round_no) is int:
                dates = _round_references(clause)
                if any((int(d) if d.isascii() and d.isdigit() else _CHINESE_ROUND.get(d)) != round_no
                       for d in dates):
                    continue
            if ((ending in ("?", "？") and not re.search(r"[,，;；]", after))
                    or re.match(r"\s*(?:吗|么|呢|好不好|可以吗|行不行)", after)):
                continue
            if cancellation:
                digit = match.group(1) or match.group(2)
                if digit is None or target == digit + "号":
                    target, ambiguous = None, False
                    kinds.clear()
                    withdrawn = True
                continue
            cue = match.group("cue")
            if not cue.startswith("我") and (_OTHER_SUBJECT.search(clause)
                    or _OTHER_OPENING_VOTE_SUBJECT.fullmatch(clause)
                    or _CRITICISM.search(clause)):
                continue
            if _POST_CONDITION.match(after) or _MULTI_TARGET.match(after):
                # Do not reinterpret the second alternative as an independent
                # change. A later sentence may explicitly resolve ambiguity.
                target, ambiguous = None, True
                kinds.clear()
                skipped = True
                break
            candidate = match.group("seat") + "号"
            if ("建议" in cue or "请" in cue or "归票" in cue
                    or "全票" in cue or "集中" in cue or "统一" in cue):
                kind = "recommendation"
            elif (cue.startswith("我") or re.match(r"(?:今天|本轮|这轮)我", cue)
                    or cue.startswith(("改投","转投","改票"))):
                kind = "personal"
            else:
                kind = "declared_plan"
            if cue.startswith(("改投", "转投", "改票")):
                target, ambiguous = candidate, False
                kinds = {kind}
            elif not ambiguous:
                if target is not None and target != candidate:
                    target, ambiguous = None, True
                    kinds.clear()
                else:
                    target = candidate
                    kinds.add(kind)
    if target is not None and not ambiguous:
        kind = next(iter(kinds)) if len(kinds) == 1 else "mixed"
        return PublicVoteRead(target, kind, "actionable")
    state = ("ambiguous_or_conditional" if ambiguous else "withdrawn" if withdrawn
             else "not_asserted" if skipped else "unparsed_or_no_plan")
    return PublicVoteRead(None, "none", state)


def public_vote_intent(speech, *, round_no=None):
    """Compatibility API: a recognized actionable preference, not a receipt."""
    return public_vote_read(speech, round_no=round_no).target


# A soft public focus is not an explicit ballot commitment. It is retained as
# a same-round emergency hint only; never overrides a usable model or
# established evidence. Keep this grammar deliberately narrow.
_FOCUS_INTENT = re.compile(
    r"(?P<cue>我(?:今天|本轮|这轮|现在)?(?:目前|暂定|暂时)?(?:的)?"
    r"(?:重点怀疑|主嫌|焦点|主票)|"
    r"(?:本轮|今天|现在)?(?:主嫌暂定|暂定焦点|暂定主票|主票暂定|暂定归票))"
    r"\s*(?:在|为|是|指向|给|投向)?\s*"
    r"(?P<seat>[1-6])(?![0-9])(?:\s*号|(?=\s*(?:$|[,，:：、;；/]|或|还是|和|与)))"
)
_FOCUS_NEGATIVE = re.compile(
    r"备选|备用|次选|不确定|可能|也许|还没(?:有)?决定|尚未决定|"
    r"是否|不再|撤回|取消|放弃|反对|否认|并非|不是"
)


# A later, unqualified withdrawal must invalidate an earlier soft focus.
# Deliberately abstain on uncertain scope instead of promoting a suspicion
# into a vote. This grammar is separate from the existing hard-plan parser.
_FOCUS_WITHDRAW = re.compile(
    r"^\s*(?:但|不过|后来|现在|其实|因此|所以|而|我|今天|本轮|暂时|目前)*\s*"
    r"(?:(?:取消|撤回|放弃)(?:我的|之前的|原来的|原先的|刚才的)*"
    r"(?:暂定)?(?:焦点|主嫌|主票|怀疑)\s*(?:[1-6]\s*号?)?|"
    r"(?:不再|暂不|暂时不|不)(?:怀疑|重点怀疑|考虑|准备投|打算投|想投|投票给|投给|投|出)"
    r"\s*[1-6]\s*号?|(?:并非|不是)(?:要投|怀疑|主嫌|焦点|要出)?\s*[1-6]\s*号?)"
    r"(?:了)?(?=\s*(?:$|[,，;；]))"
)
_FOCUS_CONNECTOR = re.compile(r"^\s*(?:所以|因此|综上|故|但|不过|现在|目前|那么|最终|改为|我改为)?\s*$")


def public_vote_focus(speech, *, round_no=None):
    """Read one bounded tentative focus from our emitted speech, not a vote.

    Reject reports, questions, conditional alternatives, past rounds and
    withdrawals. An ambiguous utterance deliberately produces no anchor.
    """
    text = _QUOTED_TEXT.sub(" [引语] ", unicodedata.normalize("NFKC", str(speech or "")))
    if _UNQUOTED_REPORT.search(text):
        return None
    found = None
    ambiguous = False
    sentences = re.split(r"([。.!！?？\n])", text)
    for index in range(0, len(sentences), 2):
        sentence = sentences[index]
        ending = sentences[index + 1] if index + 1 < len(sentences) else ""
        # The whole clause is unsafe when it withdraws a focus after making it.
        for clause in re.split(r"[,，;；]", sentence):
            if _FOCUS_WITHDRAW.match(clause) or _CANCEL_INTENT.search(clause):
                return None
        for match in _FOCUS_INTENT.finditer(sentence):
            prior = sentence[:match.start()]
            clause = re.split(r"[,，;；]", prior)[-1]
            after = sentence[match.end():]
            if (_UNCERTAIN_INTENT.search(prior) or _REPORTED_INTENT.search(prior)
                    or _PAST_INTENT.search(clause) or _FOCUS_NEGATIVE.search(clause)
                    or _NEGATIVE_OR_HEDGE.search(clause)
                    or _OTHER_SUBJECT.search(clause) or _OTHER_OPENING_VOTE_SUBJECT.fullmatch(clause)
                    or _CRITICISM.search(clause)):
                continue
            if not _FOCUS_CONNECTOR.fullmatch(clause):
                continue
            if type(round_no) is int:
                dates = _round_references(clause)
                if any((int(d) if d.isascii() and d.isdigit() else _CHINESE_ROUND.get(d)) != round_no
                       for d in dates):
                    continue
            if ((ending in ("?", "？") and not re.search(r"[,，;；]", after))
                    or re.match(r"\s*(?:吗|么|呢|好不好|可以吗|行不行)", after)):
                continue
            if (_MULTI_TARGET.match(after) or _POST_CONDITION.match(after)
                    or re.match(r"\s*(?:不|并非|不是|没有|没|为好人|是好人)", after)):
                ambiguous = True
                continue
            candidate = match.group("seat") + "号"
            if found is not None and found != candidate:
                ambiguous = True
            else:
                found = candidate
    return found if found is not None and not ambiguous else None
