"""Bounded, observational vote analysis for the live Agent adapter."""
from dataclasses import dataclass
import base64
import hashlib
import json
from math import fsum
from threading import BoundedSemaphore, Thread
from time import perf_counter
from types import SimpleNamespace

from bayesian_belief import SoftEvidence
import canonical_evidence
import constraint_reasoner
import joint_belief
from public_evidence import closed_ballots
from seer.seer_agent import _parse_receipt
from shared_strategy import SEATS, SeatJournal, _settlement
from terminal_vote_value import Behavior, Rules, active_worlds, leader, robust_choice, score
from vote_utils import filter_vote_choices, public_vote_intent

# Stress assumptions only. The training and platform populations differ.
BEHAVIOR_MODELS = (
    Behavior("independent", .8, .7, 0, -.12),
    Behavior("shared_anchor", .8, .7, 1, -.12),
    Behavior("weak_declarations", .6, .7, 1, -.2),
    Behavior("strong_declarations", .95, .7, 1),
    Behavior("weak_coordination", .8, .25, 1, -.12),
)


@dataclass(frozen=True)
class VoteObservation:
    journal: SeatJournal
    round_number: int
    choices: tuple
    verified_by_round: tuple = ()


def _matched_receipts(journal, verified_by_round, round_number):
    """Intersect role-accepted checks with this journal's delivered receipts."""
    if journal.role != "seer":
        return (), False
    by_round = {}
    conflicts = False
    for key, fact in verified_by_round:
        key = str(key)
        if (not key.isdecimal() or len(key) > 4 or not 1 <= int(key) <= round_number
                or not isinstance(fact, (list, tuple)) or len(fact) != 2
                or fact[0] not in SEATS or fact[0] == journal.seat or fact[1] not in ("好人", "狼人")):
            continue
        role_target, side = fact
        original = by_round.setdefault(int(key), (role_target, side))
        conflicts |= original != (role_target, side)

    checks = {}
    for event in journal.events:
        if event.status != "skill_result" or event.round not in by_round:
            continue
        expected_target, verified_side = by_round[event.round]
        target, side, issue = _parse_receipt(
            SimpleNamespace(name=event.name, message=event.text), expected_target)
        if issue is not None:
            continue
        conflicts |= side != verified_side
        conflicts |= checks.setdefault(target, side) != side
    return tuple(sorted(checks.items())), conflicts


def _private_records(journal, role_agent):
    if journal.role != "seer":
        return ()
    lock = getattr(role_agent, "_seer_lock", None)
    if lock is None or not lock.acquire(blocking=False):
        return ()
    try:
        records = role_agent.memory.load_variable("seer_verified_by_round")
        if isinstance(records, dict):
            return tuple((key, tuple(fact)) for key, fact in records.items()
                         if isinstance(fact, (list, tuple)))
        return ()
    finally:
        lock.release()


def _settled_vote_evidence(journal, round_number):
    notices = {}
    for event in journal.events:
        if event.status == "vote_result" and event.round < round_number:
            notices.setdefault(event.round, set()).add(_settlement(event.status, event.name, event.text))
    closed_rounds = {day for day in sorted(notices)[-2:]
                     if len(notices[day]) == 1 and None not in notices[day]}
    positions = {(e.round, e.name, e.text): e.index for e in journal.events if e.status == "vote"}
    facts = closed_ballots(positions, closed_rounds, round_number)
    evidence, seen = [], set()
    for day, voter, target in facts:
        if voter == journal.seat or (voter, target) in seen:
            continue
        seen.add((voter, target))
        evidence.append(SoftEvidence("ballot", voter, target, "", day, positions[(day, voter, target)]))
    return tuple(evidence)


def _public_intents(journal, alive, round_number):
    declared = {}
    for event in journal.events:
        if event.status != "discuss" or event.round != round_number or event.name not in alive:
            continue
        target = public_vote_intent(event.text)
        if target in alive and target != event.name:
            declared[event.name] = target
    return declared


def analyze(observation, baseline, *, rules=None):
    """Return both full joint distributions and optional action-value diagnostics.

    An explicit Rules input activates the experimental model. The live caller
    never asserts that the vote is the last ballot of a verified competition.
    """
    journal = observation.journal
    rnd, choices = observation.round_number, observation.choices
    checked, receipt_conflict = _matched_receipts(journal, observation.verified_by_round, rnd)
    checks = dict(checked)
    parsed = canonical_evidence.collect(journal)
    conflicts = ("verified_receipt_conflict",) if receipt_conflict else ()
    old = joint_belief.estimate(journal, "vote", rnd, trusted_checks=checks,
                                input_conflicts=conflicts)
    unified = joint_belief.estimate(journal, "vote", rnd, trusted_checks=checks,
                                    extracted=parsed.bayesian(), input_conflicts=conflicts,
                                    ballot_evidence=_settled_vote_evidence(journal, rnd))
    constraint = None
    if not conflicts:
        constraint = constraint_reasoner.analyze(
            journal, "vote", rnd, trusted_checks=checks,
            parsed_claims=(parsed.claims, parsed.conflicts))
    report = {"legacy": old, "unified": unified, "constraint": constraint,
              "value_status": unified.fallback_reason or "value_disabled",
              "value": None}
    if not unified.worlds or rules is None:
        return report
    alive = journal.alive(rnd, "vote")
    if alive is None or len(alive) != 4 or alive != {journal.seat, *choices}:
        report["value_status"] = "unconfirmed_four_seat_census"
        return report

    conditioned = active_worlds(unified, alive)
    if not conditioned:
        report["value_status"] = "no_conditional_worlds"
        return report
    if baseline not in choices:
        report["value_status"] = "unavailable_baseline_vote"
        return report

    intents = _public_intents(journal, alive, rnd)
    expected = {}
    for model in BEHAVIOR_MODELS:
        expected[model.name], _, _ = score(alive, journal.seat, choices,
                                            conditioned, intents, model, rules)
    camp = "wolf" if journal.role == "wolf" else "good"
    own_value = {choice: fsum(prob for wolves, prob in conditioned
                             if (choice in wolves) == (camp == "good"))
                 for choice in choices}
    report["value"] = {
        "ranked_vote": leader(own_value, baseline),
        "expected": expected,
        "robust": robust_choice(expected, baseline, camp, verified_terminal=rules.last_ballot),
    }
    report["value_status"] = report["value"]["robust"]["reason"]
    return report


class VoteShadow:
    """At most one daemon analysis in flight. No wait, queue or SDK call."""

    def __init__(self, store, logger, *, value_enabled=False, core_enabled=True, relations_enabled=False):
        self._store = store
        self._logger = logger
        self._rules = Rules(last_ballot=False) if value_enabled else None
        self._core_enabled = core_enabled
        self._relations_enabled = relations_enabled
        self._slot = BoundedSemaphore(1)
        self._last = {}

    def capture(self, role, request_name, round_number, choices, role_agent):
        if not self._core_enabled and role not in ("villager", "witch", "seer"):
            return None
        journal = self._store.freeze_vote(role, round_number, request_name or None)
        if journal is None:
            return None
        legal = tuple(filter_vote_choices(choices, journal.seat,
                                          (journal.teammate,) if journal.teammate else ()))
        if not legal:
            return None
        return VoteObservation(journal, round_number, legal,
                               _private_records(journal, role_agent) if self._core_enabled else ())

    async def after_response(self, observation, baseline, request_id):
        try:
            self.submit(observation, baseline, request_id=request_id)
        except Exception as exc:
            self._logger.warning("[CORE-VOTE-SUBMIT-SKIP] request_id=%s reason=%s",
                                 request_id, type(exc).__name__)

    def submit(self, observation, baseline, *, request_id=None):
        if baseline not in observation.choices or not self._slot.acquire(blocking=False):
            return
        role = observation.journal.role
        previous = self._last.get(role)
        try:
            key = (observation.journal.generation, observation.round_number,
                   observation.journal.events, observation.choices,
                   observation.verified_by_round, baseline)
            if previous == key:
                self._slot.release()
                return
            self._last[role] = key
            Thread(target=self._run, args=(observation, baseline, request_id), daemon=True,
                   name="werewolf-core-vote-shadow").start()
        except Exception:
            if previous is None:
                self._last.pop(role, None)
            else:
                self._last[role] = previous
            self._slot.release()
            raise

    def _run(self, observation, baseline, request_id):
        try:
            if not self._store.is_current(observation.journal):
                return
            if not self._core_enabled:
                self._run_relations(observation, baseline, request_id)
                return
            started = perf_counter()
            report = analyze(observation, baseline, rules=self._rules)
            if not self._store.is_current(observation.journal):
                return
            old, updated = report["legacy"], report["unified"]
            audit = {
                "request_id": request_id,
                "round": observation.round_number,
                "role": observation.journal.role,
                "world_count": len(updated.worlds),
                "posterior_mass": fsum(w.posterior for w in updated.worlds),
                "prior_mass": fsum(w.prior for w in updated.worlds),
                "cautious_mass": fsum(w.cautious for w in updated.worlds),
                "legacy_evidence_count": len(old.evidence),
                "unified_evidence_count": len(updated.evidence),
                "conflict_count": len(updated.conflicts),
                "csp_min_penalty": report["constraint"].min_penalty if report["constraint"] else None,
                "value_status": report["value_status"],
                "elapsed_ms": round((perf_counter() - started) * 1000, 3),
            }
            if old.worlds and updated.worlds:
                old_marginals = old.marginals("posterior")
                new_marginals = updated.marginals("posterior")
                audit["max_wolf_posterior_shift"] = round(max(
                    abs(old_marginals[seat]["wolf"] - new_marginals[seat]["wolf"]) for seat in SEATS
                ), 6)
            if report["value"]:
                # Keep seat-level actions, private facts and worlds in memory.
                audit["model_count"] = len(report["value"]["expected"])
                audit["distinct_model_leaders"] = len(report["value"]["robust"]["model_leaders"])
                audit["marginal_rank_differs"] = report["value"]["ranked_vote"] != baseline
                audit["confirmed_final_ballot"] = False
                camp = "wolf" if observation.journal.role == "wolf" else "good"
                base_rows = [values[baseline] for values in report["value"]["expected"].values()]
                audit["baseline_immediate_win_range"] = [
                    round(min(row[camp] for row in base_rows), 6),
                    round(max(row[camp] for row in base_rows), 6),
                ]
            payload = json.dumps(audit, sort_keys=True)
            self._store.publish_if_current(
                observation.journal, self._logger.info, "[CORE-VOTE-SHADOW] %s", payload)
            self._run_relations(observation, baseline, request_id)
        except Exception as exc:
            self._store.publish_if_current(
                observation.journal, self._logger.warning,
                "[CORE-VOTE-SHADOW-SKIP] request_id=%s reason=%s",
                request_id, type(exc).__name__)
        finally:
            self._slot.release()

    def _run_relations(self, observation, baseline, request_id):
        if not self._relations_enabled or observation.journal.role not in ("villager", "witch", "seer"):
            return
        try:
            from collections import Counter
            from relationship_evidence import analyze as relations
            started = perf_counter()
            report = relations(observation.journal, observation.round_number)
            # Bounded public-only audit. No speech bodies, checks, secret
            # assignments or role-memory values. No result is read by a role.
            selected = report.relations[:24]
            sources = {source for row in selected for source in row.sources}
            payload = json.dumps({
                "request_id": request_id, "role": observation.journal.role,
                "round": observation.round_number, "status": report.status,
                "atom_count": len(report.atoms),
                "kinds": dict(Counter(r.kind for r in report.relations)),
                "complete_days": report.complete_ballot_days,
                "incomplete_days": report.incomplete_ballot_days,
                "elapsed_ms": round((perf_counter()-started)*1000,3),
                "relations": [{"kind": r.kind, "actors": r.actors, "target": r.target,
                               "day": r.day, "sources": r.sources,
                               "strength": r.strength, "counterfactual": r.counterfactual} for r in selected],
                "sources": [{"id": a.id, "kind": a.kind, "day": a.day, "actor": a.actor,
                             "target": a.target, "detail": a.detail, "source": a.source,
                             "last_source": a.last_source} for a in report.atoms if a.id in sources],
                "truncated": len(report.relations)>24,
            }, sort_keys=True, ensure_ascii=False)
            # ModelScope may truncate a long physical log line. Preserve the
            # original format for short reports and frame large ones losslessly.
            raw = payload.encode("utf-8")
            if len(raw) <= 1200:
                self._store.publish_if_current(observation.journal, self._logger.info,
                                               "[RELATION-SHADOW] %s", payload)
            else:
                digest = hashlib.sha256(raw).hexdigest()
                chunks = [raw[i:i+600] for i in range(0, len(raw), 600)]
                for index, chunk in enumerate(chunks, 1):
                    frame = json.dumps({"sha256": digest, "part": index,
                                        "total": len(chunks),
                                        "data": base64.b64encode(chunk).decode("ascii")},
                                       sort_keys=True, separators=(",", ":"))
                    self._store.publish_if_current(observation.journal, self._logger.info,
                                                   "[RELATION-SHADOW-PART] %s", frame)
        except Exception as exc:
            self._store.publish_if_current(observation.journal, self._logger.warning,
                "[RELATION-SHADOW-SKIP] request_id=%s reason=%s", request_id, type(exc).__name__)
