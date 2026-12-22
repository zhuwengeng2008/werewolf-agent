"""Exact one-ballot values for small, simultaneous four-survivor games."""
from collections import Counter
from dataclasses import dataclass
from itertools import product
from math import fsum

from shared_strategy import SEATS

EPSILON = 1e-12


@dataclass(frozen=True)
class Rules:
    last_ballot: bool
    allow_abstain: bool = False
    tie: str = "no_elimination"  # The alternative is a stress case only.

    def __post_init__(self):
        if self.tie not in {"no_elimination", "uniform_tiebreak"}:
            raise ValueError("unsupported tie rule")


@dataclass(frozen=True)
class Behavior:
    name: str
    declaration_fidelity: float
    anchor_follow: float
    coupling: float
    wolf_fidelity_shift: float = 0.0
    abstention: float = 0.0

    def __post_init__(self):
        for x in (self.declaration_fidelity, self.anchor_follow, self.coupling, self.abstention):
            if not 0 <= x <= 1:
                raise ValueError("invalid probability")


def unique_eliminations(ballots, rules):
    counts = Counter(target for target in ballots if target is not None)
    if not counts:
        return (None,)
    leaders = tuple(sorted(t for t, count in counts.items() if count == max(counts.values())))
    if len(leaders) > 1 and rules.tie == "no_elimination":
        return (None,)
    return leaders


def camp_outcome(alive, wolves, eliminated, rules):
    survivors = set(alive) - {eliminated}
    surviving_wolves = len(survivors & wolves)
    if not surviving_wolves:
        return "good"
    if 2 * surviving_wolves >= len(survivors) or rules.last_ballot:
        return "wolf"
    return "continue"


def settle(alive, wolves, votes, rules):
    """Each allowed branch is an (eliminated seat or None, camp result) pair."""
    if (set(votes) != set(alive) or not set(wolves) <= set(alive)
            or any((target is None and not rules.allow_abstain)
                   or (target is not None and (target not in alive or target == voter))
                   for voter, target in votes.items())):
        raise ValueError("invalid ballot profile")
    return tuple((out, camp_outcome(alive, wolves, out, rules))
                 for out in unique_eliminations(votes.values(), rules))


def active_worlds(belief, alive, *, column="posterior"):
    """Under the declared parity rule, an ongoing four-seat game has one wolf."""
    if len(alive) != 4 or set(alive) - set(SEATS):
        raise ValueError("expected four distinct living seats")
    rows = []
    for row in belief.worlds:
        wolves = frozenset(seat for seat, role in zip(SEATS, row.roles)
                          if seat in alive and role == "wolf")
        if len(wolves) == 1:
            rows.append((wolves, getattr(row, column)))
    # Roles outside the alive wolf set only affect its weight for these models.
    # Summation occurs after the full legal joint posterior was conditioned.
    by_wolves = {}
    for wolves, mass in rows:
        by_wolves.setdefault(wolves, []).append(mass)
    total = fsum(weight for _, weight in rows)
    return tuple((wolves, fsum(group)/total) for wolves, group in by_wolves.items()) if total else ()


def _distribution(alive, voter, declared, anchor, is_wolf, behavior, allow_abstain):
    allowed = tuple(seat for seat in alive if seat != voter)
    intent = declared.get(voter)
    fidelity = 0.0
    if intent in allowed:
        shift = behavior.wolf_fidelity_shift if is_wolf else 0
        fidelity = min(1.0, max(0.0, behavior.declaration_fidelity + shift))
    diffuse = tuple(seat for seat in allowed if not (fidelity and seat == intent))
    follow = behavior.anchor_follow if anchor in diffuse else 0.0
    spread = (1-fidelity) * (1-follow) / len(diffuse)
    votes = {seat: spread for seat in diffuse}
    if follow:
        votes[anchor] += (1-fidelity) * follow
    if fidelity:
        votes[intent] = fidelity
    if allow_abstain and behavior.abstention:
        votes = {seat: p*(1-behavior.abstention) for seat, p in votes.items()}
        votes[None] = behavior.abstention
    return votes


def _anchors(alive, declared):
    counts = Counter(target for voter, target in declared.items()
                     if voter in alive and target in alive and target != voter)
    total = len(alive) + sum(counts.values())
    return {seat: (1 + counts[seat])/total for seat in alive}


def ballot_law(alive, opponents, declared, wolves, behavior, rules):
    """Same one-voter marginals under independent and shared-anchor ballots."""
    anchors = _anchors(alive, declared)
    votes = {
        anchor: [_distribution(alive, voter, declared, anchor, voter in wolves,
                                behavior, rules.allow_abstain) for voter in opponents]
        for anchor in anchors
    }
    supports = [tuple(target for target in alive if target != voter)
                + ((None,) if rules.allow_abstain else ()) for voter in opponents]
    marginal = [{target: fsum(anchors[z] * votes[z][i].get(target, 0.0) for z in anchors)
                 for target in support} for i, support in enumerate(supports)]
    result = {}
    for profile in product(*supports):
        a, b, c = profile
        independent = marginal[0][a] * marginal[1][b] * marginal[2][c]
        dependent = fsum(anchors[z] * votes[z][0].get(a, 0.0)
                         * votes[z][1].get(b, 0.0) * votes[z][2].get(c, 0.0)
                         for z in anchors)
        result[profile] = (1-behavior.coupling)*independent + behavior.coupling*dependent
    return result


def score(alive, seat, choices, worlds, declared, behavior, rules):
    """Expected good/wolf/continuation probability and posterior ballot law."""
    alive = tuple(sorted(set(alive)))
    if (len(alive) != 4 or seat not in alive or not choices or len(set(choices)) != len(choices)
            or not set(choices) <= (set(alive) - {seat}) or not worlds):
        raise ValueError("ineligible voting point")
    if (any(len(wolves) != 1 or not set(wolves) <= set(alive) or mass <= 0
            for wolves, mass in worlds) or abs(fsum(mass for _, mass in worlds)-1) > EPSILON):
        raise ValueError("expected normalized active-game worlds")
    opponents = tuple(p for p in alive if p != seat)
    totals = {a: dict(good=0.0, wolf=0.0, continuation=0.0) for a in choices}
    predictive = Counter()
    for wolves, mass in worlds:
        for profile, prob in ballot_law(alive, opponents, declared, wolves, behavior, rules).items():
            if not prob:
                continue
            weight = mass * prob
            predictive[profile] += weight
            for action in choices:
                outcomes = unique_eliminations((action, *profile), rules)
                for eliminated in outcomes:
                    result = camp_outcome(alive, wolves, eliminated, rules)
                    totals[action]["continuation" if result == "continue" else result] += weight/len(outcomes)
    return totals, opponents, dict(predictive)


def leader(values, baseline=None):
    top = max(values.values())
    options = sorted(seat for seat, value in values.items() if top - value <= EPSILON)
    return baseline if baseline in options else options[0]


def robust_choice(models, baseline, camp, *, verified_terminal, margin=0.01):
    """Keep baseline unless every model certifies the same better terminal vote."""
    if not models or baseline is None:
        return {"vote": baseline, "reason": "no_eligible_baseline_or_model"}
    bounds = []
    for rows in models.values():
        lower = {a: p[camp] for a, p in rows.items()}
        upper = {a: p[camp] + p["continuation"] for a, p in rows.items()}
        bounds.append((lower, upper))
    choices = tuple(bounds[0][0])
    min_gain = {a: min(lo[a] - hi[baseline] for lo, hi in bounds) if a != baseline else 0.0
                for a in choices}
    regret = {a: max(max(hi[b] - lo[a] for b in choices if b != a)
                     for lo, hi in bounds) if len(choices) > 1 else 0.0 for a in choices}
    regret = {a: max(r, 0.0) for a, r in regret.items()}
    tops = sorted({leader(lo, baseline) for lo, _ in bounds})
    preferred = tops[0]
    reason = "unverified_terminal_day"
    vote = baseline
    if verified_terminal:
        if len(tops) > 1:
            reason = "model_ranking_reversal"
        elif preferred == baseline:
            reason = "baseline_is_best"
        elif min_gain[preferred] < margin:
            reason = "improvement_below_margin"
        else:
            vote, reason = preferred, "stable_model_improvement"
    return {"vote": vote, "reason": reason, "model_leaders": tops,
            "lower_gain_vs_baseline": min_gain, "max_regret": regret,
            "minimax_regret_vote": leader({a: -r for a, r in regret.items()}, baseline)}
