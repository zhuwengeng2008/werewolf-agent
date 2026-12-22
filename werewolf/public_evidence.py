"""Parse seat-visible public evidence without promoting a player's claims to facts."""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import re
import unicodedata


def _norm(text):
    return unicodedata.normalize("NFKC", str(text or ""))


_PLAYER = re.compile(r"[1-6]号")
_ROLE_CLAIM = re.compile(
    r"(?:我\s*(?:是|就是真|才是|确实是|是真正的|为)\s*(?:[1-6]号[ ,:]*\s*)?(?:真|真正的)?\s*预言家|"
    r"(?:这里|现在|正式)\s*(?:自)?报(?:出)?\s*预言家(?:身份|牌)|"
    r"本人\s*(?:是|为)\s*(?:真)?预言家|我这张牌是预言家|我(?:要|现在)?跳预言家|"
    r"我\s*(?:其实|真的|确实)\s*(?:是|就是)\s*(?:[1-6]号[ ,:]*\s*)?(?:真|真正的)?\s*预言家)"
)
# Compact self-identification observed in E10 live public speech. Require the
# actual speaker's own seat and a complete leading declaration, not a mention.
_COMPACT_SELF_SEER = re.compile(
    r"^\s*(?:我|本人)\s*([1-6]号)\s*[,，:：]\s*(?:真)?预言家\s*(?=$|[。.!！;；\n])"
)
_CHECK_ACTION = re.compile(
    r"(?:查验(?:的)?结果\s*(?:是|为|显示|[:：])?|"
    r"查验|查过|查了|验过|验了|验出|验到|验的是|验|查)"
    r"\s*(?:了|过|的|的是|是|到|出|出来|了下)?\s*(?:的身份\s*)?([1-6]号)"
)
_REVERSED_CHECK = re.compile(
    r"([1-6]号)\s*(?:[,，]\s*)?我(?:昨晚|昨夜|曾经|确实)?\s*(?:查验|验|查)(?:了|过)"
)
_FIRST_PERSON_CHECK = re.compile(
    r"(?:我|本人)\s*(?:昨晚|昨夜|前一晚|第一夜|第[一二三四1-4]夜|亲自|确实|曾经)?\s*$"
)
_DIRECT_VERDICT = re.compile(
    r"(?:结果(?:是|为|显示|证明|[:：])?|身份(?:是|为|[:：])?|"
    r"验出|验到|确认(?:是|为)?|(?:是|为)\s*)\s*(?:个)?\s*"
    r"(不是狼人|非狼人|好人|金水|狼人|狼|查杀)"
)
_SHORT_CHECK = re.compile(r"(?:(查杀|金水)\s*([1-6]号)|([1-6]号)\s*(?:是|为)?\s*(?:我(?:的|验出(?:的)?)?)?\s*(查杀|金水))")
_WITCH_ROLE_CLAIM = re.compile(
    r"(?:我|本人)\s*(?:是|就是|确实是|这张牌是)\s*(?:([1-6]号)[ ,:]*\s*)?(?:真|真正的)?\s*女巫"
)


def _hide_quoted_reports(text):
    """Do not promote an attributed quotation to the current speaker's own claim.

    This is a conservative parser boundary, NOT a full language understanding tool.
    The original raw speech remains in history for Qwen to assess separately.
    """
    text = _norm(text)
    text = re.sub(r'[“"][^”"]{3,300}[”"]', ' [他人引语] ', text)
    text = re.sub(r'「[^」]{3,300}」|『[^』]{3,300}』|‘[^’]{3,300}’', ' [他人引语] ', text)
    return text


_REPORT_VERB = r'(?:说|声称|自称|表示|称|宣称|认为|提到|提过|写|引用|转述|告诉|报告|原话)'
_THIRD_PERSON = r'(?:[1-6]号|他|她|对方|别人|某人|有人|他们|那位预言家|预言家)'
_SEER_RETRACTION = re.compile(r'(?:我|本人)\s*(?:不是|并非|不是真|从来不是)\s*(?:真|真正的)?\s*预言家|'
                               r'(?:我|本人).{0,12}(?:假跳|冒充)\s*预言家|'
                               r'(?:我|本人)(?:今天|现在|正式|先)?\s*退水|'
                               r'(?:我|本人)(?:今天|现在|正式)?\s*撤回\s*(?:自己的|之前的)?\s*预言家(?:身份|声明)(?=\s*[。！!；;，,]|\s*$)')



def _reported_frame_before(text, offset, distance=70):
    """Detect a whole third-party report, not only an immediately adjacent '3号说'."""
    prefix = text[max(0, offset-distance):offset]
    segment = re.split(r'[。.!！?？;；\n]', prefix)[-1]
    tokens = list(re.finditer(_THIRD_PERSON + r'\s*(?:的)?\s*'
                             + _REPORT_VERB + r'(?:了|过)?', segment))
    if not tokens:
        return False
    suffix = segment[tokens[-1].end():]
    # An explicit change of speaker within the same sentence restores '我' scope.
    if re.search(r'(?:但是|但|不过|而|其实|至于)\s*(?:我|本人)\s*', suffix):
        return False
    if re.search(r'[,，]\s*(?:我|本人)\s*(?:昨晚|昨天|第[一二三四1-4]夜|查|验)\s*', suffix):
        return False
    return True


def _own_claim_context_is_unsafe(text, offset, *, distance=55):
    """Reject a nearby hypothetical, third-person report, or proposed action.

    Conservative rejection is preferable to fabricating official check evidence.
    """
    prefix = text[max(0, offset-distance):offset]
    segment = re.split(r'[。.!！?？;；\n]', prefix)[-1]
    probe = segment.rstrip(' ,，:：')
    if (re.search(r"(?:假如|如果|假设|倘若|倘使|设想|万一|比如|例如|假装|冒充)", segment)
            or _reported_frame_before(text, offset)):
        return True
    # A report '3号说：我是预言家' belongs to 3号, not to this speaker.
    if re.search(_THIRD_PERSON + r'\s*' + _REPORT_VERB
                 + r'(?:了|过)?(?:一句|这些话)?\s*$', probe):
        return True
    if re.search(r'(?:听见|听到|引用|转述)\s*' + _THIRD_PERSON + r'\s*' + _REPORT_VERB + r'\s*$', probe):
        return True
    return False


def _own_check_context_is_unsafe(text, offset):
    """Screen out someone else's check, a future plan, negations, and hypotheticals."""
    prefix = text[max(0, offset-65):offset]
    segment = re.split(r'[。.!！?？;；\n]', prefix)[-1]
    probe = segment.rstrip(' ,，:：')
    if _reported_frame_before(text, offset):
        return True
    if re.search(r'(?:没|未|没有|从未|不能|无法|不曾)\s*$', probe):
        return True
    if re.search(r'(?:如果|假如|假设|倘若|打算|计划|准备|想|建议|要求|希望|明晚|下一晚|今夜)'
                 r'(?:.{0,9})$', probe):
        return True
    # '3号说他昨晚验2号' / '3号说昨晚验的是2号' are other people's words.
    if re.search(_THIRD_PERSON + r'\s*' + _REPORT_VERB
                 + r'\s*[:：,，]?\s*(?:他|她|自己|预言家|我)?\s*(?:昨晚|昨天|第一夜|第[一二三四1-4]夜)?\s*$', probe):
        return True
    if re.search(r'(?:让|请|叫|要求|希望|建议)\s*(?:我|预言家|他|她)?\s*$', probe):
        return True
    if re.search(r'(?:他|她|别人|对方|那位预言家)\s*(?:查|验)\s*$', probe):
        return True
    return False


def _is_self_seer(text, speaker=None, *, compact=False):
    clean = _hide_quoted_reports(text)
    compact_match = _COMPACT_SELF_SEER.match(clean) if compact else None
    if compact_match and speaker == compact_match.group(1) and not _is_seer_retraction(clean):
        return True
    for match in _ROLE_CLAIM.finditer(clean):
        if _own_claim_context_is_unsafe(clean, match.start()):
            continue
        if re.search(r"(?:别|不要|没有|不能|不该|并非|不是|不|否认)\s*$", clean[:match.start()]):
            continue
        named = _PLAYER.search(match.group())
        if (named and speaker and named.group() != speaker
                or _SEER_RETRACTION.search(clean[max(0, match.start()-12):match.end()+12])):
            continue
        return True
    return False


def _is_seer_retraction(text):
    clean = _hide_quoted_reports(text)
    for match in _SEER_RETRACTION.finditer(clean):
        if _own_claim_context_is_unsafe(clean, match.start()):
            continue
        if re.search(r'(?:如果|假如|假设|倘若).{0,8}(?:我|本人).{0,6}(?:不是|并非)\s*预言家',
                     clean[max(0, match.start()-18):match.end()]):
            continue
        return True
    return False


def _is_self_witch(text, speaker=None):
    """Recognize only the speaker's unquoted self-declaration, never certify it."""
    clean = _hide_quoted_reports(text)
    for match in _WITCH_ROLE_CLAIM.finditer(clean):
        if speaker and match.group(1) and match.group(1) != speaker:
            continue
        if _own_claim_context_is_unsafe(clean, match.start()):
            continue
        prefix = clean[max(0, match.start()-12):match.start()]
        if re.search(r'(?:不是|并非|不可能是|如果|假设)\s*$', prefix):
            continue
        return True
    return False


# The subject of a short report can be a different player even without
# a reporting verb ("6号对跳预言家并查杀5号", "3号果然查杀2号").
# Only reject a named, local, third-party subject; do not infer roles,
# change raw speech, or carry this scope across a punctuation boundary.
_OTHER_SHORT_SUBJECT = re.compile(
    r"^(?:但|而|不过|另外|同时|至于)?([1-6]号)"
    r"(?:(?:对跳|跳)(?:预言家)?(?:并且|并|且|后)?|果然|也|曾经|曾|此前|之前|"
    r"昨晚|昨夜|当时|刚才|白天|今天|实际|直接|公开|明确|随后|再次|又|还|报(?:了)?|的)*$"
)


def _other_short_subject(text, offset, speaker):
    clause = re.split(r"[。.!！?？;；,，:：\n]", text[:offset])[-1]
    if len(clause) > 64:
        return False
    subject = _OTHER_SHORT_SUBJECT.fullmatch(re.sub(r"\s+", "", clause))
    return bool(subject and subject.group(1) != speaker)


# E08: a completed, explicitly attributed report may repeat its target and
# omit the second copula ("昨晚验2号，2号好人").  Do not broaden the existing
# verdict search to arbitrary bare role words: those are often suspicions,
# quotations or somebody else's check. Keep this grammar deliberately narrow.
_E08_PAST_CHECK_PREFIX = re.compile(
    r"\s*(?:(?:我|本人)\s*)?(?:昨晚|昨夜|第[一二三四1-4]夜)\s*"
)
_E08_REPEATED_BARE_RESULT = re.compile(
    r"\s*[,，]\s*([1-6]号)\s*(好人|狼人)\s*(?=$|[。.!！;；\n])"
)
# Same unambiguous, completed past-check scope as the E08 repeated-target
# shorthand, but with the verdict immediately adjacent to the checked seat.
_COMPACT_BARE_RESULT = re.compile(r"\s*(好人|狼人)\s*(?=$|[。.!！;；\n])")
_E08_AMBIGUOUS_REPORT = re.compile(
    r"如果|假如|假设|倘若|只要|即使|万一|比如|例如|"
    r"可能|也许|大概|不确定|怀疑|猜测|推测|打算|计划|准备|"
    r"明晚|下一晚|今夜|没有|从未|并非|否认|转述|引用|\[他人引语\]|"
    r"[“”‘’\"'「」『』]"
)


def _repeated_bare_result(clean, match, explicit, speaker, *, compact=False):
    if not explicit:
        return None
    before = re.split(r"[。.!！?？;；\n]", clean[:match.start()])[-1]
    if _E08_AMBIGUOUS_REPORT.search(before):
        return None
    # The sentence must start with the past-check subject, or with an
    # entire first-person role declaration followed by that subject. A
    # colon after arbitrary narration cannot open a new speaker scope.
    parts = re.split(r"[,，]", before.strip())
    if not _E08_PAST_CHECK_PREFIX.fullmatch(parts[-1]):
        return None
    if len(parts) > 1:
        if len(parts) != 2:
            return None
        claim = parts[0].strip()
        header = re.match(r"^([1-6]号)\s*[:：]\s*", claim)
        if header:
            if header.group(1) != speaker:
                return None
            claim = claim[header.end():]
        if not _ROLE_CLAIM.fullmatch(claim) or not _is_self_seer(claim, speaker):
            return None
    # This path recognizes a second, identical subject, not a bare verdict
    # found anywhere in the following opinion. Explicit sentence boundaries
    # exclude questions and negated/hedged/conditional suffixes.
    direct = _COMPACT_BARE_RESULT.match(clean, match.end()) if compact else None
    if direct:
        return direct.group(1)
    hit = _E08_REPEATED_BARE_RESULT.match(clean, match.end())
    if not hit or hit.group(1) != match.group(1):
        return None
    return hit.group(2)



# Research-only: a named different player followed by a local past-check
# modifier is the subject of that clause, not the current speaker.
_OTHER_NAMED_CHECK_SUBJECT = re.compile(
    r"^(?:但|而|不过|另外|同时|至于)?\s*([1-6]号)\s*"
    r"(?:首夜|首晚|首轮|首次|首|第[一二三四1-4](?:夜|晚|轮))\s*$"
)


def _other_named_check_subject(text, offset, speaker):
    clause = re.split(r"[。.!！?？;；,，:：\n]", text[:offset])[-1]
    match = _OTHER_NAMED_CHECK_SUBJECT.fullmatch(clause.strip())
    return bool(match and match.group(1) != speaker)


def _extract_seer_claims(speaker, message, round_no, *, previously_claimed=False, compact=False):
    """Extract only the SPEAKER'S asserted checks, with stable local provenance.

    A speaker can claim their role in one delivery and report a check in a later
    delivery. A report of another seat's check must never be reassigned to the
    current speaker. Both forms remain player claims, never official results.
    """
    if not _PLAYER.fullmatch(str(speaker or "")):
        return []
    if _is_seer_retraction(message):
        return []
    explicit = previously_claimed or _is_self_seer(message, speaker, compact=compact)
    clean = _hide_quoted_reports(message)
    source = hashlib.sha256(
        (str(round_no) + "|" + speaker + "|" + _norm(message)).encode("utf-8")
    ).hexdigest()[:12]
    found = []
    checks = [(match, False) for match in _CHECK_ACTION.finditer(clean)]
    checks += [(match, True) for match in _REVERSED_CHECK.finditer(clean)]
    for match, reversed_order in sorted(checks, key=lambda entry: entry[0].start()):
        clause = re.split(r"[。.!！?？;；\n]", clean[:match.start()])[-1]
        if not (explicit or reversed_order or _FIRST_PERSON_CHECK.search(clause)):
            continue
        if (re.search(r"如果|假如|假设|倘若|只要|即使|(?:^|[,，:：])\s*若|\[他人引语\]", clause)
                or re.match(r"\s*(?:有没有|了吗|没有|没有结果)", clean[match.end():])):
            continue
        target = match.group(1)
        if not reversed_order and _other_named_check_subject(clean, match.start(), speaker):
            continue
        if (target == speaker or _own_check_context_is_unsafe(clean, match.start())
                or re.search(r"(?:[1-6]号|他|她|对方)\s*(?:昨晚|昨夜)?\s*$", clause)):
            continue
        # E08 only adds an explicitly completed same-target shorthand. All
        # old attribution guards above still apply; keep the original source.
        bare = None if reversed_order else _repeated_bare_result(clean, match, explicit, speaker, compact=compact)
        if bare is not None:
            found.append({"speaker": speaker, "target": target, "verdict": bare,
                          "round": round_no, "source": source})
            continue
        tail = clean[match.end():match.end() + 55]
        tail = re.split(r"[。.!！?？;；\n]", tail, maxsplit=1)[0]
        next_players = list(_PLAYER.finditer(tail))
        if next_players:
            first = next_players[0]
            if first.group(0) == target and first.start() < 6:
                before_repeat = tail[:first.start()]
                # A completed result before a repeated target belongs to
                # this check. Do not discard it and scan a later comment
                # (e.g. "验2号是金水，2号是铁好人，谁投2号就是狼").
                # Keep all existing verdict/uncertainty checks below.
                complete = re.fullmatch(
                    r"\s*(?:[,，:：]\s*)?"
                    r"(?:(?:是|为)\s*(?:好人|金水|狼人|狼|查杀)|"
                    r"不是(?:好人|狼人|狼)|非(?:好人|狼人)|金水)"
                    r"\s*[,，:：]\s*", before_repeat)
                tail = before_repeat if complete else tail[first.end():]
            else:
                tail = tail[:first.start()]
        if re.search(r"(?:没有|未|无法|不能|没能).{0,5}(?:结果|查验|确认)|"
                     r"(?:结果|回执).{0,4}(?:未|没|未知|不明|无效)|"
                     r"(?:回执|结果)\s*(?:是|为)?\s*(?:null|none|undefined)", tail, re.I):
            continue
        # A statement of opinion is not a skill receipt. Keep an already
        # explicit result before a later opinion, but never obtain the result
        # by scanning through that opinion. Unknown/empty receipts are not checks.
        tail = re.split(r"(?:我|本人)(?:个人)?(?:觉得|认为|怀疑|推测|猜测|倾向|判断|估计)|(?:个人)?(?:推测|猜测|怀疑)", tail, maxsplit=1)[0]
        if re.search(r"(?:回执|结果)(?:是|为)?\s*(?:空值|空白|空|无效|未知|不明|没有|未返回)|"
                     r"(?:没|未|没有|未能)(?:查|验)(?:出|到)(?:身份|结果)|"
                     r"(?:没有|尚无|暂无)\s*(?:查验)?结果", tail):
            continue
        if re.search(r"(?:不确定|无法判断|不能确认|尚不确定|可能是|也许是).{0,7}(?:狼人|好人|狼)", tail):
            continue
        # An alternative question ("好人还是狼人？") is not an asserted
        # check. The old unanchored verdict search matched "是狼人" inside it.
        if re.search(r"(?:好人|狼人)\s*(?:还是|或者|或)\s*(?:好人|狼人)", tail):
            continue
        if re.search(r"(?:不是好人|非好人)", tail):
            verdict = "狼人"
        elif re.search(r"(?:不是狼人|非狼人|不是狼|是好人|为好人|金水)", tail):
            verdict = "好人"
        else:
            result = _DIRECT_VERDICT.search(tail)
            if not result:
                # Some players report "查验结果是1号狼人" without a second "是".
                # Accept this shorthand only for an explicit result phrase,
                # never as a prediction or ordinary mention of another seat.
                if '结果' not in match.group(0):
                    continue
                direct = re.match(r'\s*[:：,，]?\s*(不是狼人|非狼人|好人|金水|狼人|狼|查杀)(?![\u4e00-\u9fff])', tail)
                if not direct:
                    continue
                label = direct.group(1)
            else:
                label = result.group(1)
            verdict = "好人" if label in ("不是狼人", "非狼人", "好人", "金水") else "狼人"
        found.append({"speaker": speaker, "target": target, "verdict": verdict,
                      "round": round_no, "source": source})
    for match in _SHORT_CHECK.finditer(clean) if explicit else ():
        if (_own_check_context_is_unsafe(clean, match.start())
                or (match.group(1) and _other_short_subject(clean, match.start(), speaker))):
            continue
        word = match.group(1) or match.group(4)
        target = match.group(2) or match.group(3)
        if target == speaker:
            continue
        if match.group(3) and not re.search(r"我(?:的|验出)", match.group(0)):
            continue
        found.append({"speaker": speaker, "target": target,
                      "verdict": "狼人" if word == "查杀" else "好人",
                      "round": round_no, "source": source})
    uniq, seen = [], set()
    for item in found:
        item["confidence"] = "explicit" if explicit else "implicit"
        key = (item["speaker"], item["target"], item["verdict"], item["round"], item["source"])
        if key not in seen:
            uniq.append(item)
            seen.add(key)
    return uniq[:8]


@dataclass(frozen=True)
class BallotSignal:
    round: int
    voter: str
    target: str
    source: str
    kind: str
    weight: float

    def describe(self):
        prefix = f"第{self.round}天的实票里，{self.voter}投了{self.target}。"
        if self.kind == "against_reporter":
            return prefix + f"{self.target}曾公开报过查验。"
        return prefix + f"{self.source}曾报{self.target}是好人，这条查验仍待核实。"


def closed_ballots(rows, closed_rounds, before):
    """Keep a ballot only after settlement and drop conflicting duplicates."""
    by_voter = defaultdict(set)
    for day, voter, target in rows:
        if (type(day) is int and type(before) is int and day < before
                and day in closed_rounds and voter != target
                and _PLAYER.fullmatch(str(voter or "")) and _PLAYER.fullmatch(str(target or ""))):
            by_voter[day, voter].add(target)
    return [(day, voter, next(iter(targets))) for (day, voter), targets in sorted(by_voter.items())
            if len(targets) == 1]


def ballot_signals(ballots, choices, reporter, reported_good, confidence, round_no):
    """Soft evidence under the sole report's interpretation, scoped to two days."""
    signals = {}
    if not reporter or type(round_no) is not int:
        return signals
    for day, voter, target in ballots:
        if voter not in choices or voter == reporter or round_no - day > 2:
            continue
        if target == reporter:
            kind, base = "against_reporter", 3.0
        elif target in reported_good:
            kind, base = "against_reported_good", 2.5
        else:
            continue
        recency = 1.0 if day == round_no - 1 else 0.6
        weight = base * recency * (0.65 if confidence == "implicit" else 1.0)
        signal = BallotSignal(day, voter, target, reporter, kind, weight)
        if voter not in signals or weight >= signals[voter].weight:
            signals[voter] = signal
    return signals
