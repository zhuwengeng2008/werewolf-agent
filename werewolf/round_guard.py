"""Six-seat public reasoning. No transcript, outcome, external service or room IDs.

Only delivered player statements and settled moderator notices enter this module.
Reports always remain claims. An inferred target never becomes a private check.
"""
import os
import re
from collections import defaultdict
from typing import NamedTuple, Optional

from public_evidence import (
    _extract_seer_claims, _is_self_seer, _is_seer_retraction,
    _hide_quoted_reports, _own_check_context_is_unsafe,
    _own_claim_context_is_unsafe, _other_named_check_subject,
)
from vote_utils import public_vote_intent

SEATS = frozenset(str(i) + "号" for i in range(1, 7))


def trial():
    return os.getenv("WEREWOLF_R4_MODE", "safe").strip().lower() == "trial"


def local_vote():
    return os.getenv("WEREWOLF_R4_LOCAL_VOTE", "off").strip().lower() == "on"


def clean(text):
    return re.sub(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"]*"', '', str(text or ""))[:600]


# Keep offsets for surgical edits; quoted material must never become our
# own command or a third party's direct check.
_QUOTED = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"]*"|‘[^’]*’')
_HARD_BOUNDARY = re.compile(r"[。.!！?？;；\n]")
_REPORT = re.compile(
    r"(?:[1-6]号|他|她|对方|别人|有人|某人|预言家)"
    r"(?:刚才|刚刚|先前|此前|刚|昨天|之前|曾经|曾|已经|方才|后来|也|又|原本|直接|明确|公开)*"
    r"(?:说|表示|声称|自称|要求|提出|提到|提过|转述|引用|认为|原话|让|叫)"
)
_HYPOTHESIS = re.compile(r"如果|假如|假设|倘若|倘使|万一|例如|比如|即使|(?:^|[，,：:\s])若")
_ATTRIBUTION_NEGATION = re.compile(r"并非|不是|没有|并未|没(?:有)?|不认为|不认同|不等于|否认|反对|所谓")


def _masked(text):
    return _QUOTED.sub(lambda m: " " * len(m[0]), str(text or ""))


def _prefix(text, offset):
    return _HARD_BOUNDARY.split(text[:offset])[-1]


def _command_negated(text, offset):
    # A negation in an unrelated earlier clause is not a negated command.
    clause = re.split(r"[，,：:]", _prefix(text, offset))[-1].rstrip()
    return bool(re.search(
        r"(?:不要|不用|不必|不该|并非|不是|没有|并未|未曾|没|否认|反对|别|不)"
        r"(?:再|去|应该|需要|打算|想|曾经|真的|一定|实际)?\s*$", clause))


def _reported_or_hypothetical(text, offset):
    # This is a conservative correction boundary, not a general NLP parser.
    # In particular, time adverbs between a speaker and "said" are allowed.
    prefix = _prefix(text, offset)
    return bool(_REPORT.search(prefix) or _HYPOTHESIS.search(prefix)
                or _own_claim_context_is_unsafe(text, offset))


def self_error(text, me):
    if me not in SEATS:
        return False
    s = _masked(text)[:600]
    commands = re.finditer(
        rf"(?:请|让|希望|要求|等)\s*{me}\s*(?:先|自己|详细|正面|出来|重点|直接|再){{0,3}}"
        r"(?:回应|解释|自辩|辩解|表水|回答|交代|说清|说明|补充)", s)
    for m in commands:
        if (_reported_or_hypothetical(s, m.start())
                or _command_negated(s, m.start())):
            continue
        return True
    if re.match(rf"^\s*我是(?!{me})[1-6]号(?:[，,。！!]|平民|村民|预言家|女巫)", s):
        return True
    # Apply the existing conservative vote parser, but do not turn a
    # reported/conditional clause into a definite self-vote.
    if public_vote_intent(s) == me:
        for sentence in _HARD_BOUNDARY.split(s):
            if public_vote_intent(sentence) == me and not (
                    _REPORT.search(sentence) or _HYPOTHESIS.search(sentence)):
                return True
    return False


_LIST = re.compile(r"((?:当前|现在|场上|目前)?(?:存活(?:玩家)?|还剩|只剩)(?:有|为|是|下)?[：:]?)"
                   r"([1-6]号?(?:[、和与][1-6]号?){1,5})(?![0-9人])")


def roster(text, me, out):
    if me not in SEATS or me in out:
        return text

    def fix(m):
        if me[0] in m[2] and not any(n[0] in m[2] for n in out):
            return m[0]
        # A missed elimination could make a full enumeration unreliable.
        # Do not fill in players without any settlement information.
        if not out:
            return "我仍在场"
        return "按已收到的出局公告，场上还有" + "、".join(sorted(SEATS - set(out)))
    return _LIST.sub(fix, text)


def preference(text, day):
    # Same grammar for personal votes and table recommendations. In
    # particular, an ambiguous/withdrawn result is not a request to guess.
    return public_vote_intent(text, round_no=day)

class AttributionRepair(NamedTuple):
    speech: str
    proposal: Optional[str]  # optional evidence proposal, never a committed vote


def correction(events, me, day, out, draft=None):
    """Repair a demonstrated false attribution in THIS draft.

    Merely hearing a dispute is not sufficient. Explicit existing votes and
    independent reasoning survive. A centrally invalid premise may suggest
    a fresh candidate, but the role's existing decision policy must approve
    it before a new public commitment is emitted.
    """
    if not isinstance(draft, str) or not draft or me not in SEATS or type(day) is not int:
        return None
    visible = SEATS - set(out) - {me}
    by_speaker = defaultdict(set)
    for e in events:
        if e["round"] == day and e["speaker"] in visible:
            by_speaker[e["speaker"]].add(_masked(e["text"])[:600])
    # Do not choose an arbitrary last utterance when distinct statements
    # from the same speaker could conflict.
    if any(len(rows) != 1 for rows in by_speaker.values()):
        return None
    today = {p: next(iter(rows)) for p, rows in by_speaker.items()}
    masked = _masked(draft)
    prior = public_vote_intent(draft, round_no=day)
    for source, s in today.items():
        no_follow = re.search(r"不要求(?:大家|别人|其他人|你们)?(?:都)?跟票", s)
        if not no_follow or _reported_or_hypothetical(s, no_follow.start()):
            continue
        if _command_negated(s, no_follow.start()):
            continue
        target = preference(s, day)
        if target not in today or target == source:
            continue
        if not (_is_self_seer(s, source) and any(
                c["target"] == me and c["verdict"] == "好人" and c["confidence"] == "explicit"
                for c in _extract_seer_claims(source, s, day))):
            continue
        if any(_is_self_seer(t, p) for p, t in today.items() if p != source):
            continue
        # If the original speaker also explicitly solicits votes elsewhere,
        # we cannot confidently classify the entire speech as personal only.
        positive = [m for m in re.finditer(
            r"(?:要求|请|建议|号召|必须|大家都|全场都)(?:大家|别人|其他人|你们|全场)?"
            r"(?:都|一起|统一)?(?:跟票|归票|投)[1-6]?号?", s)
            if not re.search(r"(?:不|没|没有|别|不要)$", s[max(0,m.start()-3):m.start()])]
        if positive:
            continue
        accused = today[target]
        if (source not in accused or not re.search(r"归票|强推|带票|绑票", accused)
                or re.search(r"(?:没有|没在|并非|不是|不算|不要求).{0,4}归票", accused)):
            continue
        # Match a direct assertion about the actual source AND the actual
        # target, rather than a general keyword in unrelated reasoning.
        pattern = re.compile(
            rf"{source}(?:(?:在)?(?:没有|无|缺乏|没)(?:任何|明确|硬|实际|具体)?"
            r"(?:查杀|报验|验人|查验|依据|理由|证据)(?:的情况下|时)?(?:却|就|还|仍|也)?)?"
            rf"(?:直接|强行|执意|急着)归票{target}"
        )
        hit = next((m for m in pattern.finditer(masked)
                    if not _reported_or_hypothetical(masked, m.start())
                    and not _ATTRIBUTION_NEGATION.search(_prefix(masked, m.start()))), None)
        if hit is None:
            continue
        actual = f"{source}明确说不要求别人跟票，给{target}的是个人票"
        patched = draft[:hit.start()] + actual + draft[hit.end():]
        # Do not generate a different pledge in a language repair. Even if
        # the wording is ambiguous, leave the old text rather than infer.
        if public_vote_intent(patched, round_no=day) != prior:
            return None
        if prior:
            return AttributionRepair(patched, None)
        # Only the narrow historical shape where the false premise itself
        # drives an explicit rejection of the vote merits re-evaluation.
        dependent = re.search(
            rf"(?:不盲从{source}的归票指令|不轻易跟投{target}|"
            rf"不跟从{source}的归票|不跟投{target})", masked)
        if not dependent or _reported_or_hypothetical(masked, dependent.start()):
            return AttributionRepair(patched, None)
        corrected = (f"{source}给我报了金水，这不能证明他是真预。但他明确说不要求别人跟票，"
                     f"给{target}的是个人票。{target}质疑归票理由，我想听你区分一下，"
                     "是不同意他选人，还是认为他在要求全场跟票？有对跳再比验人。")
        return AttributionRepair(corrected, target)
    return None


def seer_line(prefix, day, events, gold, rivals, me, out):
    """Input prefix is created by SeerAgent exclusively from verified receipts."""
    live = SEATS - set(out) - {me}
    available = sorted(live - set(gold))
    rival = sorted((rivals - set(gold)) & live)
    if not gold or len(rival) > 1 or not available:
        return None
    prior = {e["speaker"]: e["text"] for e in events if e["round"] == day and e["speaker"] in live}
    pressures = [(p, preference(t, day)) for p, t in prior.items() if p in available]
    if rival:
        p = rival[0]
        point = next((g for who, g in pressures if who == p and g in gold), None)
        reason = (f"他把票给了我验过的好人{point}。{point}，请把他质疑你的依据讲清楚，"
                  "其他人先别跟着分票。" if point else "请大家核对我们各自报验的先后和对象，别把两边报的好人混成一条验人链。")
        return prefix + f"{p}也自称预言家。" + reason + f"今天建议投{p}。我怀疑他冒认身份，没验过他。"
    g = sorted(gold)[0]
    pressure = [(p,t) for p,t in pressures if t in gold]
    if len(pressure) == 1:
        p,t = pressure[0]
        return prefix + (f"{p}刚把票指向{t}，这和我的查验冲突。请{p}说明还有哪条独立依据。"
                         f"我先投{p}，这是根据票向做的判断，没验过他。")
    if day == 1 and len(prior) < len(live):
        # Never claim an unseen player's intentions. Invite an independent
        # response, or address an actual, already delivered personal vote.
        if g in prior:
            t = preference(prior[g], day)
            if t in available:
                return prefix + (f"{g}刚表态想投{t}。我验的是{g}的阵营，不是他的判断。"
                                 f"请{t}先回应他提出的理由，其他人再说是否同意，别因金水身份直接跟票。")
            return prefix + (f"{g}已经发过言了。请后面的人分别说说，你认不认他的判断，"
                             "哪一句话影响了你的票。今天先把我的金水排除，有对跳再比双方验人。")
        if not prior:
            return prefix + (f"我先报验，方便后面的人核对。{g}，请独立选一个怀疑对象，讲清依据。"
                             "其他人也请把个人票和跟票理由分开说。有对跳先对验人，今天别把票分给我的金水。")
        latest = next(reversed(prior))
        return prefix + (f"{g}的阵营我可以确认，具体身份我不知道。{g}，请你独立评价一下{latest}刚才的发言，"
                         "再说准备投谁。若有人对跳，先核对他验了谁，再决定站边。")
    return prefix + (f"请把{'、'.join(sorted(gold))}先从今天的候选里拿掉。剩下重点比较{'、'.join(available)}。"
                     "我会优先核对谁在用转述替代原话，谁的实票和理由相反。")


def defend(speeches, me, day, last, out, draft):
    s = str(draft or "")
    bad = self_error(s, me)
    if me not in SEATS:
        return "请把查验原话和投票理由分开说，我会对照两者判断。"
    neutral = {
        "昨晚的信息还不充分，我会结合大家的发言、实际票型和矛盾点再判断。请有明确线索的玩家说明依据。",
        "目前信息仍需结合发言和实际票型判断。请有查验线索的玩家说明具体对象，我会对比各方说法，不只凭态度跟票。",
    }
    if not bad and not (trial() and (not s.strip() or s.strip() in neutral)):
        return s
    for (d, speaker), msg in reversed(list(speeches.items())):
        if d != day or speaker == me or speaker not in SEATS:
            continue
        t = clean(msg)
        attack = any(c["target"] == me and c["verdict"] == "狼人"
                     for c in _extract_seer_claims(speaker, t, day))
        if attack or (_is_self_seer(t, speaker) and
                      re.search(rf"(?:我|昨晚)(?:查验|验了?){me}[，,]?(?:确认)?(?:他|她)?是狼", t)):
            if last:
                return (f"我不同意{speaker}给我的查杀。我出局不代表他就是真预。"
                        "请留下的人回看报验之前谁先定了票，再核对他下一轮的说法。")
            return (f"我是{me}，我不认{speaker}给我的查杀。请{speaker}说明为什么选我验。"
                    "后面的人先各自说判断，尤其请分清哪些理由来自我的发言，哪些只是转述他的结论。")
        if preference(t, day) == me or re.search(rf"(?:投出|票出|冲票|怀疑|全出){me}|{me}嫌疑", t):
            if last:
                return f"请回看{speaker}最先提我的理由和后来的实票。投过同一人并不代表互相验证，别只数跟票人数。"
            return (f"{speaker}在推我，我先回应。对一个报验有疑问，和已经知道他是假预是两回事。"
                    "请把我前后的话放在一起核对，再指出哪一句和实际票型冲突，别把跟票人数算成几条证据。")
    return "我先说自己的判断。请把各自听到的原话和推断分开，再比较谁的票向缺少依据。" if bad else s


class Plan(NamedTuple):
    target: str
    speech: str


def direct_checks(speaker, text, day):
    """Explicit direct verdicts, with the common attribution guard.

    This supplement intentionally does not broaden the existing grammar.
    Use a completed immediate verdict, not a scan through later rhetoric.
    """
    if speaker not in SEATS or type(day) is not int:
        return set()
    t = _hide_quoted_reports(text)[:600]
    compact = re.match(rf"^我是{speaker}[，,]直接报预言家[。！!]", t)
    if _is_seer_retraction(t) or not (_is_self_seer(t, speaker) or compact):
        return set()
    found = set()
    for m in re.finditer(
        r"(?:^|[。！!，,；;\n])\s*(?P<clause>(?:我)?(?:昨晚|昨夜|首夜|第[1-4一二三四]夜)?"
        r"(?:我)?(?:按位置)?(?P<verb>查验|验)了?(?P<target>[1-6]号)[，,]?"
        r"(?:结果是|结果为|结果|为|是|他是|她是)?"
        r"(?P<verdict>狼人|狼|查杀|金水|好人))(?=$|[，,。；;！!\s])", t):
        offset = m.start("verb")
        if (m["target"] == speaker
                or _own_check_context_is_unsafe(t, offset)
                or _other_named_check_subject(t, offset, speaker)
                or _reported_or_hypothetical(t, offset)
                or _command_negated(t, m.start("clause"))):
            continue
        # Reject immediately qualified alternatives/negated verdicts;
        # a later attack on voters is not a replacement verdict.
        following = t[m.end("clause"):].lstrip("，, ")
        if re.match(r"(?:还是|或者|或是|不确定|待确认|但不确定|只是猜测|只是推测|只是假设|如果|假如|若|不一定)", following):
            continue
        found.add((m["target"], "好人" if m["verdict"] in ("好人","金水") else "狼人"))
    return found


def reciprocal(reports, target, day, withdrawn):
    """Veto only an uncontradicted pair of direct, unresolved public claims."""
    if target in withdrawn or type(day) is not int:
        return False
    checks = defaultdict(set)
    for d,p,t in reports:
        if type(d) is int and d < day and p not in withdrawn:
            for n,v in direct_checks(p,t,d):
                checks[p,n].add(v)
    return any(a == target and vals == {"狼人"} and checks.get((b,a)) == {"狼人"}
               for (a,b), vals in checks.items())


def final_three(me, day, alive, claims, withdrawn, votes, settlements, rescues):
    """Test both claimant worlds. Never equate elimination with a role flip."""
    if type(day) is not int or day < 3 or len(alive) != 3 or me not in alive:
        return None
    earlier, prev = day-2, day-1
    if not all((d,k) in settlements for d,k in [(earlier,"vote_result"),(prev,"vote_result"),(day,"night_info")]):
        return None
    expelled, dawn = settlements[prev,"vote_result"], settlements[day,"night_info"]
    if len(expelled) != 1 or len(dawn) != 1 or len(settlements[earlier,"vote_result"]) > 1:
        return None
    a,b = next(iter(dawn)), next(iter(expelled))
    if a == b or {a,b} & (alive | withdrawn) or set(claims) - withdrawn != {a,b}:
        return None
    if not (claims[a]["explicit"] and claims[b]["explicit"]):
        return None
    reports = {p:set(claims[p]["checks"]) for p in (a,b)}
    if (b,"狼人") not in reports[a] or (a,"狼人") not in reports[b]:
        return None
    for p,checks in reports.items():
        if any((n,"狼人") in checks and (n,"好人") in checks for n in SEATS):
            return None
        if (me,"狼人") in checks or any(t in alive and v=="狼人" for t,v in checks):
            return None
    # If A is genuine, its gold excludes a live seat. Under B's story
    # both seats must remain possible. Stronger independent facts take priority.
    worlds = {p:(alive - {me}) - {t for t,v in reports[p] if v == "好人"} for p in (a,b)}
    if len(worlds[a]) != 1 or len(worlds[b]) != 2:
        return None
    x = next(iter(worlds[a]))
    g = next(iter(alive - {x,me}))
    if x in rescues:
        return None
    ballot = defaultdict(set)
    for r,p,n in votes:
        if r in (earlier,prev):
            ballot[r,p].add(n)
    if not all(ballot[r,p] == {a} for r in (earlier,prev) for p in (x,b)):
        return None
    if any(ballot[prev,p] != {b} for p in (g,me,a)):
        return None
    return Plan(x, f"若{a}是真预，{g}是他报的金水，剩下我该投{x}。若{b}是真预，单看查验还分不清。"
                   f"但{x}和{b}连续两轮都投了{a}，{g}上轮跟我投了{b}，现在换目标很正常。"
                   f"出局不等于验明身份。我更信{a}这条线，今天投{x}。")


def false_gold(reports, day, legal):
    """Only report an observed mismatch. Absence of another report is not proof."""
    for d,p,t in reversed(reports):
        if d != day or p not in legal:
            continue
        text = _hide_quoted_reports(t)
        m = re.search(r"(?:^|[。！!,，；;])([1-6]号)跳预言家(?:并|又)?验我金水", text)
        if not m or m[1] == p or _reported_or_hypothetical(text, m.start(1)):
            continue
        source = m[1]
        said = [(r,msg) for r,who,msg in reports if who == source and r <= day]
        if not said or any(_is_seer_retraction(msg) for _,msg in said) or any(re.search(rf"(?:验|金水|好人).{{0,3}}{p}|{p}.{{0,6}}(?:金水|好人)", clean(msg)) for _,msg in said):
            continue
        checks = {n for r,msg in said for n,v in direct_checks(source,msg,r) if v == "狼人"}
        if len(checks) == 1:
            n = next(iter(checks))
            return Plan(p, f"{p}说{source}验他金水，可我听到{source}报的是查杀{n}，没听到给{p}金水。"
                           f"请{p}指出是哪一轮、哪句话。这个出入比单纯没跟票更值得追问，我先投{p}。")
