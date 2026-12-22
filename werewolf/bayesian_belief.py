"""Experimental, seat-local Bayesian *assumption model* for six-player Werewolf.

The fixed 180-world universe and verified role/private constraints come from
shared_strategy.SeatJournal.  Public declarations and completed votes have
NONZERO, HEURISTIC likelihoods; these factors are NOT measured player behavior
and the computed posteriors are NOT calibrated win rates or certified identities.

Pure stdlib, no network/model call, no state mutations, no hidden-role data.
"""

from collections import defaultdict
from dataclasses import dataclass
from math import fsum, prod
import re

from shared_strategy import SEATS, _clean_speech, _settlement

# We recognize only unusually clear first-person role claims. It is safer to
# ignore an ambiguous claim than to assign another speaker's quotation to them.
_ROLE_CLAIM = re.compile(
    r"^\s*(?:我(?:就|才|确实)?是|本人(?:就)?是|我这张牌是)\s*"
    r"(?:[1-6]号\s*[，,]?\s*)?(?:真|真正的)?(预言家|女巫)"
    r"(?=$|[\s，,。；;！!：:])"
)
_RETRACT = re.compile(
    r"^\s*(?:我|本人)(?:不是|并非|撤回(?:此前|刚才)?(?:的)?|不再声称)\s*"
    r"(?:真|真正的)?(?:预言家|女巫)"
)
_CHECK_ACTION = re.compile(
    r"(?:我(?:昨晚)?|昨晚(?:我)?)?\s*(?:查验|查了|查过|验了|验过|查|验)"
    r"\s*(?:了|过|的|的是)?\s*([1-6]号)"
)
_CHECK_RESULT = re.compile(
    r"^[，,:：\s]*(?:(?:结果|身份)(?:是|为|[:：])|是|为)?\s*"
    r"(好人|金水|狼人|查杀|不是狼人|非狼人)(?=$|[，,。；;！!\s])"
)
_QUOTED = re.compile(r"[“\"][^”\"]{0,350}[”\"]|[‘'][^’']{0,350}[’']")
_PLANNED = re.compile(r"(?:如果|假如|假设|打算|准备|计划|明晚|下一晚|想|希望|建议|未|没|不能|无法)\s*$")
_UNCERTAIN = re.compile(r"(?:也许|可能|猜|推测|不确定|大概|怀疑|未|没|无法|不是好人|非好人)")

# These are declared assumptions, NOT empirical measurements. Every factor is
# positive, so a player's declaration can never make a world impossible.
_CLAIM_FACTOR = {
    "预言家": {"seer": 1.45, "wolf": 1.20, "villager": 0.90, "witch": 0.90},
    "女巫": {"witch": 1.45, "wolf": 1.20, "villager": 0.90, "seer": 0.90},
}


@dataclass(frozen=True)
class SoftEvidence:
    kind: str
    speaker: str
    target: str
    value: str
    round_number: int
    event_id: int


@dataclass(frozen=True)
class BeliefEstimate:
    world_count: int
    evidence: tuple
    prior: dict
    cautious: dict
    posterior: dict
    contradictions: tuple

    def seat_probability(self, seat, role="wolf", cautious=False):
        book = self.cautious if cautious else self.posterior
        return book.get(seat, {}).get(role, 0.0)


def _clean_for_claims(text):
    """A quotation is uninterpretable without provenance; remove it in full."""
    return _QUOTED.sub(" [引语] ", text)


def _explicit_claim(text):
    match = _ROLE_CLAIM.search(_clean_for_claims(text))
    return match.group(1) if match else None


def _reported_checks(text):
    """Conservative same-message attribution; never borrow another seat's verdict."""
    clean = _clean_for_claims(text)
    found = []
    for match in _CHECK_ACTION.finditer(clean):
        seat = match.group(1)
        before = clean[max(0, match.start() - 15):match.start()]
        if (_PLANNED.search(before)
                or re.search(r"[1-6]号\s*$", before)
                or re.search(r"(?:[1-6]号|别人|他|她|对方)(?:说|声称|宣称|自称|表示)[^，,。；;]{0,7}$", before)):
            continue
        # A comma/semicolon splits independent checks, so only the immediately
        # following result (or a repeated copy of the same target) is eligible.
        tail = re.split(r"[。；;！!？?\n]", clean[match.end():], maxsplit=1)[0][:35]
        other = re.search(r"[1-6]号", tail)
        if other:
            if other.group(0) == seat and other.start() < 5:
                tail = tail[other.end():]
            else:
                tail = tail[:other.start()]
        result = _CHECK_RESULT.match(tail)
        if not result or _UNCERTAIN.search(tail[:result.end()]):
            continue
        verdict = "狼人" if result.group(1) in {"狼人", "查杀"} else "好人"
        if (seat, verdict) not in found:
            found.append((seat, verdict))
    return found[:3]


def _eligible_events(journal, status, round_number):
    # During the current night, future public discussion must not be visible.
    latest = round_number - 1 if status in {"skill", "wolf_speech", "night"} else round_number
    return tuple(e for e in journal.events
                 if e.status == "discuss" and e.name in SEATS and e.name != journal.seat
                 and type(e.round) is int and 1 <= e.round <= latest
                 and _clean_speech(e.text))


def _soft_claims(journal, status, round_number):
    observed = _eligible_events(journal, status, round_number)
    claims, withdrawn, checks = defaultdict(set), set(), defaultdict(dict)
    for event in observed:
        speech = event.text.strip()
        if _RETRACT.search(_clean_for_claims(speech)):
            withdrawn.add(event.name)
        role_claim = _explicit_claim(speech)
        if role_claim:
            claims[event.name].add(role_claim)
        # Only an explicit first-person check by an *already* self-declared
        # seer, or one in this same message, counts as a noisy report.
        if "预言家" not in claims[event.name]:
            continue
        for target, verdict in _reported_checks(speech):
            if target == event.name:
                continue
            values = checks[event.name].setdefault(target, {})
            values.setdefault(verdict, event)  # repeated report is not new proof

    evidence = []
    conflicts = []
    for seat, roles in sorted(claims.items()):
        if not roles:
            continue
        if seat in withdrawn:
            conflicts.append(seat + ":已撤回")
            continue
        if len(roles) > 1:
            conflicts.append(seat + ":多重身份声明")
            continue
        role = next(iter(roles))
        first = next(e for e in observed if e.name == seat and _explicit_claim(e.text) == role)
        evidence.append(SoftEvidence("role_claim", seat, "", role, first.round, first.index))
        if role != "预言家":
            continue
        for target, reports in sorted(checks[seat].items()):
            if len(reports) != 1:
                conflicts.append(f"{seat}→{target}:查验自相矛盾")
                continue
            verdict, event = next(iter(reports.items()))
            evidence.append(SoftEvidence("check_claim", seat, target, verdict,
                                         event.round, event.index))
    return evidence, conflicts


def _completed_vote_evidence(journal, status, round_number):
    # An in-progress vote is NOT a delivered result. No same-day ballots in
    # voting prompts; only rounds with unambiguous vote_result count.
    latest = round_number if status == "discuss_last_words" else round_number - 1
    result_rounds = sorted({e.round for e in journal.events
                            if e.status == "vote_result" and type(e.round) is int
                            and 1 <= e.round <= latest})[-2:]
    seen_pairs = set()
    rows = []
    for rnd in result_rounds:
        announcements = {_settlement(e.status, e.name, e.text) for e in journal.events
                         if e.status == "vote_result" and e.round == rnd}
        if len(announcements) != 1 or None in announcements:
            continue
        ballots = defaultdict(dict)
        for e in journal.events:
            if e.status == "vote" and e.round == rnd and e.name in SEATS:
                ballots[e.name].setdefault(e.text, e)
        for voter, choices in sorted(ballots.items()):
            if voter == journal.seat or len(choices) != 1:
                continue  # our own decisions are NOT independent evidence
            target, event = next(iter(choices.items()))
            if target not in SEATS or target == voter or (voter, target) in seen_pairs:
                continue
            seen_pairs.add((voter, target))
            rows.append(SoftEvidence("ballot", voter, target, "", rnd, event.index))
    return rows


def _factor(event, world):
    actor_role = world[event.speaker]
    if event.kind == "role_claim":
        return _CLAIM_FACTOR[event.value][actor_role]
    target_wolf = world[event.target] == "wolf"
    if event.kind == "check_claim":
        reported_wolf = event.value == "狼人"
        if actor_role == "seer":
            return 1.70 if reported_wolf == target_wolf else 0.55
        if actor_role == "wolf":
            # A wolf's claimed check can deliberately mislead or sacrifice
            # another wolf: deliberately weak assumptions about such behavior.
            return (0.94 if target_wolf else 1.06) if reported_wolf else (1.06 if target_wolf else 0.94)
        return 1.0
    if event.kind == "ballot":
        if actor_role == "wolf":
            return 0.97 if target_wolf else 1.04
        return 1.08 if target_wolf else 0.97
    return 1.0


def _distribution(worlds, evidence, strength):
    if not worlds:
        return {}
    weights = [1.0 if not strength else
               prod(_factor(e, world) ** strength for e in evidence)
               for world in worlds]
    return _normalize_weights(worlds, weights)


def _normalize_weights(worlds, weights):
    total = fsum(weights)
    if not total:
        return {}
    result = {seat: {role: 0.0 for role in ("wolf", "seer", "witch", "villager")} for seat in SEATS}
    for world, weight in zip(worlds, weights):
        normalized = weight / total
        for seat in SEATS:
            result[seat][world[seat]] += normalized
    return result


def _posterior_distributions(worlds, evidence):
    """Compute the two existing strengths with the SAME factors and order.

    Factor evaluations are shared only inside this call. Retain both the
    original exponentiation and multiplication order, including empty inputs.
    No new probabilities, rounding, cache of evidence or inference policy.
    """
    cautious, full = [], []
    for world in worlds:
        factors = tuple(_factor(e, world) for e in evidence)
        cautious.append(prod(f ** 0.5 for f in factors))
        full.append(prod(f ** 1 for f in factors))
    return _normalize_weights(worlds, cautious), _normalize_weights(worlds, full)


def estimate(journal, status, round_number, *, trusted_checks=None, last_words=False):
    """Return prior/cautious/full relative distributions (never an action)."""
    if (journal is None or journal.seat not in SEATS
            or status not in {"discuss", "vote", "skill", "wolf_speech"}
            or type(round_number) is not int or round_number < 1):
        return None
    worlds, _, hard_conflicts = journal.possibilities(round_number - int(journal.role == "seer" and status == "skill"), trusted_checks)
    if not worlds:
        return BeliefEstimate(0, (), {}, {}, {}, tuple(hard_conflicts))
    soft, contradictions = _soft_claims(journal, status, round_number)
    phase = "discuss_last_words" if last_words and status == "discuss" else status
    soft.extend(_completed_vote_evidence(journal, phase, round_number))
    cautious, full = _posterior_distributions(worlds, soft)
    return BeliefEstimate(len(worlds), tuple(soft),
                          _distribution(worlds, (), 0),
                          cautious, full,
                          tuple(hard_conflicts) + tuple(contradictions))


def build_context(journal, status, round_number, *, trusted_checks=None, last_words=False,
                  max_chars=750):
    """Compact model input. Wolf public speech receives NONE to avoid team leakage."""
    if journal is None or (journal.role == "wolf" and status == "discuss"):
        return ""
    report = estimate(journal, status, round_number,
                      trusted_checks=trusted_checks, last_words=last_words)
    if report is None or report.world_count == 0:
        return ""
    categories = {"role_claim": 0, "check_claim": 0, "ballot": 0}
    for item in report.evidence:
        categories[item.kind] += 1
    lines = ["【试验性贝叶斯信念：假设似然，不是已核实身份】",
             f"硬事实筛选后{report.world_count}种初始配置。新增软证据：自报身份{categories['role_claim']}、自报查验{categories['check_claim']}、已结算实票{categories['ballot']}条；重复声称不累计。",
             "似然权重尚未经真实回放校准；数值是模型假设下的相对判断，不是可信真实概率、更不是胜率。"]
    if report.contradictions:
        lines.append("以下未经核实的声明存在冲突/撤回，未作为支持证据：" + "、".join(report.contradictions[:3]))
    if not report.evidence:
        lines.append("暂无足够的独立软证据：身份可能性沿用硬事实先验，不据此猜狼或神职。")
    else:
        role = "seer" if journal.role == "wolf" else "wolf"
        role_cn = "预言家" if role == "seer" else "狼人"
        alive = journal.alive(round_number, status, last_words=last_words)
        seats = tuple(s for s in SEATS if s != journal.seat and
                      (alive is None or s in alive) and
                      (journal.role != "wolf" or s != journal.teammate))
        if alive is None:
            lines.append("当前完整存活名单未经主持人连续结算核实：暂不展示座位排序，不能据此推可执行目标。")
        else:
            ranks = sorted(seats, key=lambda s: (-report.seat_probability(s, role), s))
            lines.append(f"{role_cn}相对排序（保守权重→完整权重，仅展示最多4名）：")
            for seat in ranks[:4]:
                cautious = 100 * report.seat_probability(seat, role, cautious=True)
                full = 100 * report.seat_probability(seat, role)
                prior = 100 * report.prior[seat][role]
                lines.append(f"{seat}: 基线{prior:.0f}%，假设区间{min(cautious, full):.0f}–{max(cautious, full):.0f}%。")
            lines.append("不同似然强度排序可能改变；可核验原话与身份组合优先，不能用这些数字单独决定投票、毒药或夜刀。")
    text = "\n".join(lines)
    while len(text) > max_chars and len(lines) > 4:
        lines.pop(-2)
        text = "\n".join(lines)
    return text if len(text) <= max_chars else ""


__all__ = ["SoftEvidence", "BeliefEstimate", "estimate", "build_context"]
