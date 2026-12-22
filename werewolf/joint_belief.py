"""Export legacy-weighted six-seat worlds and project their marginals."""
from dataclasses import dataclass
from math import fsum, prod
from typing import Optional

import bayesian_belief as bayes
from shared_strategy import ROLES, SEATS

ROLE_ORDER = tuple(sorted(ROLES))


@dataclass(frozen=True)
class WeightedWorld:
    roles: tuple  # Positional, aligned with SEATS.
    prior: float
    cautious: float
    posterior: float


@dataclass(frozen=True)
class JointBelief:
    worlds: tuple
    evidence: tuple
    conflicts: tuple
    fallback_reason: Optional[str] = None

    def marginals(self, column):
        if column not in {"prior", "cautious", "posterior"}:
            raise ValueError("unknown weight column")
        if not self.worlds:
            return {}
        result = {seat: {role: 0.0 for role in ROLE_ORDER} for seat in SEATS}
        for world in self.worlds:
            weight = getattr(world, column)
            for seat, role in zip(SEATS, world.roles):
                result[seat][role] += weight
        return result


def estimate(journal, phase, round_number, *, trusted_checks=None, last_words=False,
             extracted=None, input_conflicts=(), ballot_evidence=None):
    """Use legacy parsing by default. The optional extractor supplies speech only."""
    if (journal.seat not in SEATS or journal.role not in ROLES
            or phase not in {"discuss", "vote", "skill", "wolf_speech"}
            or type(round_number) is not int or round_number < 1):
        raise ValueError("invalid decision point")

    worlds, _, hard_conflicts = journal.possibilities(round_number, trusted_checks)
    if input_conflicts:
        return JointBelief((), (), tuple(input_conflicts), "conflicting_verified_receipts")
    if not worlds:
        return JointBelief((), (), tuple(hard_conflicts), "no_legal_worlds")

    if extracted is None:
        extracted = bayes._soft_claims(journal, phase, round_number)
    speech, speech_conflicts = extracted
    ballot_phase = "discuss_last_words" if phase == "discuss" and last_words else phase
    if ballot_evidence is None:
        ballot_evidence = bayes._completed_vote_evidence(journal, ballot_phase, round_number)
    evidence = (*speech, *ballot_evidence)
    cautious = []
    posterior = []
    for world in worlds:
        factors = [bayes._factor(event, world) for event in evidence]
        cautious.append(prod(factor ** 0.5 for factor in factors))
        posterior.append(prod(factors))

    count = len(worlds)
    cautious_total, posterior_total = fsum(cautious), fsum(posterior)
    weighted = tuple(
        WeightedWorld(tuple(world[seat] for seat in SEATS), 1.0 / count,
                      mild / cautious_total, full / posterior_total)
        for world, mild, full in zip(worlds, cautious, posterior)
    )
    return JointBelief(weighted, evidence, (*hard_conflicts, *speech_conflicts))
