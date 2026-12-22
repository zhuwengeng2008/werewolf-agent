"""Canonical public speech rows with provenance, plus consumer projections."""
from collections import defaultdict
from dataclasses import dataclass
import re

import bayesian_belief as bayes
import constraint_reasoner as csp
import public_evidence as public
from shared_strategy import SEATS, _clean_speech

CN_ROLE = {"seer": "预言家", "witch": "女巫"}
ROLE_BY_CN = {"预言家": "seer", "女巫": "witch", "平民": "villager"}
_SENTENCE = re.compile(r"[^。.!！?？;；\n]+[。.!！?？;；\n]?")
_UNCLEAR_CHECK = re.compile(
    r"如果|假如|假设|倘若|只要|即使|(?:^|[,，:：])\s*若|"
    r"可能|也许|不确定|无法确认|无法判断|大概|怀疑|猜测|推测|我猜|"
    r"明晚|下一晚|今夜|计划|准备|打算|建议|"
    r"(?:不是|并非|没|未|从未|不曾|别|不要)(?:要|再|亲自)?(?:说|报|查|验|确认)|"
    r"(?:并非|不是)\s*(?:我的)?(?:查杀|金水)"
)
_WITHDRAWAL = re.compile(
    r"(?:我|本人)\s*(?:不是|并非|撤回(?:之前|此前|刚才)?(?:的)?|不再声称)\s*"
    r"(?:真|真正的)?(预言家|女巫|平民)(?=$|[\s，,。;；.!！:：])"
)
_VOTE_ADVICE_TAIL = re.compile(
    r"[,，]\s*(?:(?:今天|本轮|这轮)\s*)?(?:我\s*)?建议\s*"
    r"(?:大家\s*)?(?:统一|集中|优先|先)?\s*(?:投票给|投给|投|出)\s*"
    r"[1-6]号\s*[。.!！;；]?\s*$"
)


@dataclass(frozen=True)
class Check:
    target: str
    verdict: str
    confidence: str
    source: str


@dataclass(frozen=True)
class Speech:
    event_id: int
    speaker: str
    round_number: int
    roles: tuple
    withdrawals: tuple
    checks: tuple

    def role_checks(self):
        return [{"speaker": self.speaker, "target": check.target, "verdict": check.verdict,
                 "round": self.round_number, "confidence": check.confidence,
                 "source": check.source} for check in self.checks]


@dataclass(frozen=True)
class Evidence:
    speeches: tuple
    claims: tuple
    conflicts: tuple
    suppressed_roles: tuple

    def bayesian(self):
        rows = tuple(bayes.SoftEvidence(item.kind, item.speaker, item.target,
                                       CN_ROLE[item.value] if item.kind == "role_claim" else item.value,
                                       item.round_number, item.event_id)
                     for item in self.claims
                     if item.kind != "role_claim" or item.value in CN_ROLE)
        return rows, self.conflicts



def _sentences(text, *, checks=False):
    # A clearly delimited vote recommendation can follow a completed check.
    # Keep all other hedge/plan guards, including in the preceding clause.
    accepted = []
    for match in _SENTENCE.finditer(text):
        sentence = match.group()
        if sentence.endswith(("?", "？")):
            continue
        if checks:
            sentence = _VOTE_ADVICE_TAIL.sub("", sentence)
            if _UNCLEAR_CHECK.search(sentence.strip()):
                continue
        accepted.append(sentence)
    return "。".join(accepted)


def _parse(event, previously_claimed):
    text = _sentences(public._hide_quoted_reports(event.text))
    roles = []
    if public._is_self_seer(text, event.name):
        roles.append("seer")
    if public._is_self_witch(text, event.name):
        roles.append("witch")
    role_match = csp._ROLE_CLAIM.match(text)
    if role_match and role_match.group(1) == "平民":
        named = public._PLAYER.search(role_match.group())
        if not named or named.group() == event.name:
            roles.append("villager")

    withdrawals = {ROLE_BY_CN[match.group(1)] for match in _WITHDRAWAL.finditer(text)
                   if not public._own_claim_context_is_unsafe(text, match.start())}
    if public._is_seer_retraction(text):
        withdrawals.add("seer")
    checks = ()
    if "seer" not in withdrawals:
        checks = tuple(Check(row["target"], row["verdict"], row["confidence"], row["source"])
                       for row in public._extract_seer_claims(
                           event.name, _sentences(text, checks=True), event.round,
                           previously_claimed=previously_claimed or "seer" in roles))
    return Speech(event.index, event.name, event.round, tuple(roles), tuple(sorted(withdrawals)), checks)


def collect(journal):
    """One parse per visible speech, followed by seat-local claim aggregation."""
    speeches = []
    declarations = defaultdict(dict)
    withdrawn = defaultdict(set)
    reports = defaultdict(lambda: defaultdict(dict))
    for event in journal.events:
        if event.status != "discuss" or event.name not in SEATS or not _clean_speech(event.text):
            continue
        row = _parse(event, "seer" in declarations[event.name] and "seer" not in withdrawn[event.name])
        speeches.append(row)
        withdrawn[row.speaker].update(row.withdrawals)
        for role in row.roles:
            declarations[row.speaker].setdefault(role, row)
        for check in row.checks:
            if check.confidence == "explicit":
                reports[row.speaker][check.target].setdefault(check.verdict, row)

    claims, conflicts, suppressed = [], [], []
    for speaker, roles in sorted(declarations.items()):
        if not roles:
            continue
        retracted = roles.keys() & withdrawn[speaker]
        if retracted or len(roles) != 1:
            suppressed.extend((speaker, role) for role in sorted(roles))
            if speaker != journal.seat:
                reason = "多重身份声明" if len(roles) != 1 else "已撤回"
                conflicts.append(f"{speaker}:{reason}")
            continue
        if speaker == journal.seat:
            continue
        role, origin = next(iter(roles.items()))
        claims.append(csp.Claim("role_claim", speaker, "", role,
                                origin.round_number, origin.event_id))
        if role != "seer":
            continue
        for target, verdicts in sorted(reports[speaker].items()):
            if len(verdicts) != 1:
                conflicts.append(f"{speaker}→{target}:查验自相矛盾")
                continue
            verdict, origin = next(iter(verdicts.items()))
            claims.append(csp.Claim("check_claim", speaker, target, verdict,
                                    origin.round_number, origin.event_id))
    return Evidence(tuple(speeches), tuple(claims), tuple(conflicts), tuple(suppressed))
