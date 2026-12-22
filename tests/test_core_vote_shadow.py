"""R04 isolation and parity checks in fresh interpreters alongside legacy SDK doubles."""
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[1]
PURE = """
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from math import fsum
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import bayesian_belief as bayes
from core_vote_shadow import VoteObservation, VoteShadow, analyze
from shared_strategy import SharedStrategy
from terminal_vote_value import Behavior, Rules, ballot_law, score, settle

CHOICES = ("2号", "3号", "4号")
MIXED = "我是预言家，2号是我的查杀，今天建议投2号。"

def four(role="villager", speech=MIXED):
    store = SharedStrategy()
    store.ingest(role, "start", "1号")
    for day, text in [(1, "昨晚5号出局"), (2, "昨晚6号出局"), (3, "平安夜")]:
        store.ingest(role, "night_info", None, text, day)
        store.ingest(role, "vote_result", None, "平票，无人出局", day)
    store.ingest(role, "night_info", None, "平安夜", 4)
    store.ingest(role, "discuss", "4号", speech, 4)
    return store

def observed(store, role="villager"):
    return VoteObservation(store.freeze_vote(role, 4), 4, CHOICES)
"""
HTTP = """
import json
import os
import sys
import threading
from unittest.mock import patch
from fastapi.testclient import TestClient

import app
prompts = []
completed = threading.Event()
status = []
if app._CORE_VOTE_SHADOW is not None:
    import core_vote_shadow
    original = core_vote_shadow.analyze

    def traced(*args, **kwargs):
        report = original(*args, **kwargs)
        status.append((report["value_status"], len(report["unified"].worlds)))
        completed.set()
        return report

    shadow_patch = patch.object(core_vote_shadow, "analyze", traced)
    shadow_patch.start()
else:
    assert "core_vote_shadow" not in sys.modules

role = app.agent.role_agent_map["villager"]

def fake_llm(prompt):
    prompts.append(prompt)
    return "4号"

role.llm_caller = fake_llm
app._install_llm_probe(role, "villager")
vote = {"status": "vote", "name": "1号", "message": "1号,2号,3号,4号",
        "round": 4, "role": "villager"}
with TestClient(app.app) as client:
    assert client.post("/agent/init").json()["success"]
    def send(phase, day=None, speaker=None, text=None):
        assert client.post("/agent/perceive", json={"status": phase, "round": day,
            "name": speaker, "message": text, "role": "villager"}).json()["success"]
    send("start", speaker="1号")
    for day, night in [(1, "昨晚5号出局"), (2, "昨晚6号出局"), (3, "平安夜")]:
        send("night_info", day, text=night)
        send("vote_result", day, text="平票，无人出局")
    send("night_info", 4, text="平安夜")
    send("discuss", 4, "4号", "我是预言家，2号是我的查杀，今天建议投3号。")
    body = client.post("/agent/interact", json=vote)
    assert body.status_code == 200
    assert body.json() == {"success": True, "result": "4号"}
    assert len(prompts) == 1
    assert "原角色任务" in prompts[0]
    assert "CORE-VOTE" not in prompts[0]
    if app._CORE_VOTE_SHADOW is not None:
        assert completed.wait(4), "shadow did not run"
        assert status == [("unverified_terminal_day", 60)]
        assert app._CORE_VOTE_SHADOW._slot.acquire(timeout=4)
        app._CORE_VOTE_SHADOW._slot.release()
        shadow_patch.stop()
    assert client.get("/agent/checkHealth").json()["success"]
assert app._REQUEST_ID.get() is None
assert app._CURRENT_INTERACTION.get() is None
print(json.dumps({"wire": body.text, "prompts": prompts}, ensure_ascii=False))
"""


SDK_ROLES = """
import asyncio
import json
from threading import Event
from unittest.mock import patch
import httpx
import app
import core_vote_shadow

port = httpx.ASGITransport(app=app.app)
completed = {role: Event() for role in ("villager", "seer", "witch", "wolf")}
original = core_vote_shadow.analyze
observations = {}

def observed(view, baseline, **kwargs):
    row = original(view, baseline, **kwargs)
    observations[view.journal.role] = row
    completed[view.journal.role].set()
    return row

async def run():
    prompts = {role: [] for role in completed}
    receipts = {}

    async def send(client, role, phase, message=None, name="1号", day=1):
        r = await client.post("/agent/perceive", json={
            "role":role,"status":phase,"message":message,"name":name,"round":day})
        assert r.json() == {"success": True}, r.text

    async def act(client, role, phase, message=None, day=1):
        r = await client.post("/agent/interact", json={
            "role":role,"status":phase,"message":message,"name":"1号","round":day})
        return r.json()

    async with httpx.AsyncClient(transport=port,base_url="http://asgi") as client:
        for role in completed:
            assert (await client.post("/agent/init")).json()["success"]
            agent = app.agent.role_agent_map[role]
            def mock_model(prompt, role=role):
                prompts[role].append(prompt)
                return "2号"
            agent.llm_caller = mock_model
            app._install_llm_probe(agent, role)
            await send(client,role,"start","队友5号" if role=="wolf" else None)
            await send(client,role,"night")
            if role == "seer":
                first = await act(client,role,"skill","2号,3号")
                assert first["success"],first
                chosen=first["result"]
                alternate="2号" if chosen=="3号" else "3号"
                assert await act(client,role,"skill",f"{alternate},{chosen}")==first
                rejected=await act(client,role,"skill",alternate)
                assert not rejected["success"] and "Inconsistent retry" in rejected["errMsg"],rejected
                await send(client,role,"skill_result",f"{chosen}是狼人",chosen)
            if role == "witch":
                first = await act(client,role,"skill","今晚2号被杀，解药可用，毒药可用")
                assert first["success"],first
                assert await act(client,role,"skill","今晚2号被杀，解药可用，毒药可用")==first

            await send(client,role,"night_info","平安夜",None)
            await send(client,role,"discuss","我在听大家发言。","4号")
            speech = await act(client,role,"discuss","轮到你发言")
            vote = await act(client,role,"vote","1号,2号,3号,4号,5号,6号")
            assert speech.get("success") and speech.get("result"),speech
            assert vote.get("success") and vote.get("result") in ("2号","3号","4号","5号","6号"),vote
            if role == "wolf":
                assert vote["result"]!="5号"
            if app._CORE_VOTE_SHADOW is not None:
                assert await asyncio.to_thread(completed[role].wait,4),role
                assert observations[role]["unified"].worlds
                assert await asyncio.to_thread(app._CORE_VOTE_SHADOW._slot.acquire,True,4)
                app._CORE_VOTE_SHADOW._slot.release()
                if role == "seer":
                    assert observations[role]["constraint"].hard_checks == ((chosen, "狼人"),)
            receipts[role]=(speech,vote)
        assert (await client.get("/agent/checkHealth")).json()=={"success":True,"result":"healthy"}
    print(json.dumps({"receipts":receipts,"model_calls":{role:len(p) for role,p in prompts.items()}},
                     ensure_ascii=False))

with patch.object(core_vote_shadow,"analyze",observed):
    asyncio.run(run())
"""


class TestCoreVoteShadow(unittest.TestCase):
    def run_child(self, code, *, prelude=PURE, mode="off", value="0"):
        child_env = dict(os.environ, PYTHONPATH=str(ROOT / "werewolf"),
                         MODEL_NAME="offline-r04", API_KEY="offline-test",
                         BASE_URL="http://127.0.0.1:1", DIAG_STATIC_ACTIONS="0",
                         WEREWOLF_IFLOW_TRANSPORT_MODE="off",
                         WEREWOLF_SHARED_INTEL="1", WEREWOLF_CORE_SHADOW=mode,
                         WEREWOLF_CORE_SHADOW_VALUE=value, WEREWOLF_BAYES_MODE="on",
                         WEREWOLF_CSP_MODE="on")
        result = subprocess.run(
            [sys.executable, "-c", prelude + "\n" + textwrap.dedent(code)],
            cwd=ROOT, env=child_env, capture_output=True, encoding="utf-8", timeout=35,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_legacy_full_joint_reprojects_original_marginals(self):
        self.run_child("""
            for role in ("villager", "seer", "witch", "wolf"):
                obs = observed(four(role), role)
                old = bayes.estimate(obs.journal, "vote", 4, trusted_checks={})
                joint = analyze(obs, "2号")["legacy"]
                assert len(joint.worlds) == old.world_count
                for name in ("prior", "cautious", "posterior"):
                    assert abs(fsum(getattr(row, name) for row in joint.worlds)-1) <= 1e-12
                    direct, expected = joint.marginals(name), getattr(old, name)
                    assert max(abs(p-expected[seat][identity]) for seat, outcomes in direct.items()
                               for identity, p in outcomes.items()) <= 1e-12
        """)

    def test_unified_mixed_clause_is_soft_and_reaches_bayes_and_csp(self):
        self.run_child("""
            obs = observed(four())
            row = analyze(obs, "2号")
            assert len(row["legacy"].worlds) == len(row["unified"].worlds) == 60
            expected = [("4号", "2号", "狼人")]
            assert [(e.speaker,e.target,e.value) for e in row["unified"].evidence
                    if e.kind=="check_claim"] == expected
            assert [(e.speaker,e.target,e.value) for e in row["constraint"].claims
                    if e.kind=="check_claim"] == expected
            assert row["value"] is None
        """)

    def test_uncertain_quoted_and_future_checks_stay_soft_absent(self):
        self.run_child("""
            store = four()
            for speech in (
                "我是预言家，如果3号是我的查杀，今天建议投3号。",
                "我是预言家，明晚准备验3号，今天建议投3号。",
                "我是预言家，2号说3号是我的查杀，今天建议投3号。",
            ):
                store.ingest("villager", "discuss", "4号", speech, 4)
            row = analyze(observed(store), "2号")
            assert [e.target for e in row["unified"].evidence if e.kind=="check_claim"]==["2号"]
        """)

    def test_cutoff_role_and_game_epoch_isolation(self):
        self.run_child("""
            store = four()
            store.ingest("seer", "start", "2号")
            store.ingest("seer", "skill_result", "3号", "3号是狼人", 4)
            store.ingest("villager", "vote", "2号", "1号", 4)
            store.ingest("villager", "discuss", "3号", "我是女巫", 5)
            snapshot = observed(store)
            assert store.freeze_vote("villager", 4, "3号") is None
            store.ingest("villager", "discuss", "3号", "我是女巫", 4)
            assert all(e.status not in {"skill_result"} and e.round <= 4
                       and not (e.round==4 and e.status=="vote") for e in snapshot.journal.events)
            assert all(e.speaker!="3号" for e in analyze(snapshot,"2号")["unified"].evidence)
            store.ingest("villager", "start", "1号")
            assert not store.is_current(snapshot.journal)
        """)

    def test_bounded_prefix_keeps_unique_event_provenance(self):
        self.run_child("""
            store = four()
            for i in range(405):
                store.ingest("villager","discuss","2号",f"公开发言{i}",4)
            indices = [e.index for e in observed(store).journal.events]
            assert len(indices) == len(set(indices)) == 400
            assert indices == sorted(indices)
        """)

    def test_vote_settlement_boundary_survives_journal_limit(self):
        self.run_child("""
            store = four()
            assert store.freeze_vote("villager",4) is not None
            store.ingest("villager","vote_result","3号","3号被投票出局",4)
            store.ingest("villager","discuss","3号",MIXED,4)
            assert store.freeze_vote("villager",4) is None
            for i in range(400):
                store.ingest("villager","discuss","2号",f"第5轮公开发言{i}",5)
            assert not any(e.status == "vote_result"
                           for e in store.freeze_vote("villager",5).events)
            assert store.freeze_vote("villager",4) is None
            store.ingest("villager","start","1号")
            assert store.freeze_vote("villager",1) is not None
        """)

    def test_private_receipts_must_be_both_accepted_and_in_prefix(self):
        self.run_child("""
            store = four("seer")
            store.ingest("seer","skill_result",None,"3号是狼人",2)
            store.ingest("seer","skill_result","5号","5号是好人",3)
            store.ingest("seer","skill_result","2号","2号是狼人",5)
            snapshot = observed(store,"seer")
            known = replace(snapshot, verified_by_round=(("2",("3号","狼人")),
                        ("4",("4号","狼人")),("5",("2号","狼人"))))
            parsed = analyze(known,"2号")
            assert parsed["constraint"].hard_checks == (("3号","狼人"),)
            assert parsed["unified"].marginals("posterior")["3号"]["wolf"] > 0.99999
            assert analyze(snapshot,"2号")["constraint"].hard_checks == ()
        """)

    def test_conflicting_same_round_receipts_skip_all_inference(self):
        self.run_child("""
            store = four("seer")
            store.ingest("seer","skill_result","3号","3号是狼人",2)
            store.ingest("seer","skill_result","3号","3号是好人",2)
            obs = replace(observed(store,"seer"), verified_by_round=(("2",("3号","狼人")),))
            row = analyze(obs,"2号",rules=Rules(True))
            assert row["value_status"] == "conflicting_verified_receipts"
            assert not row["unified"].worlds and row["constraint"] is None
        """)

    def test_only_closed_noncontradictory_ballots_reach_unified_belief(self):
        self.run_child("""
            store = four()
            for voter, target, day in [
                ("2号","4号",3), ("2号","4号",3), ("3号","4号",3),
                ("3号","2号",3), ("4号","3号",4),
            ]:
                store.ingest("villager","vote",voter,target,day)
            row = analyze(observed(store),"2号")
            assert [(e.speaker,e.target) for e in row["unified"].evidence
                    if e.kind=="ballot"] == [("2号","4号")]
        """)

    def test_terminal_values_require_confirmed_census_and_never_guess_final(self):
        self.run_child("""
            store = four()
            obs = observed(store)
            row = analyze(obs,"2号",rules=Rules(False))
            assert row["value"]["robust"]["vote"]=="2号"
            assert row["value_status"]=="unverified_terminal_day"
            assert any(v["continuation"]>0 for v in row["value"]["expected"]["independent"].values())
            assert analyze(replace(obs,choices=("2号","4号")),"2号",rules=Rules(False))["value_status"] \
                   == "unconfirmed_four_seat_census"
        """)

    def test_correlation_reversal_without_marginal_change(self):
        self.run_child("""
            store = four(speech="我是预言家，昨晚验了2号，结果是狼人。")
            store.ingest("villager","discuss","1号","我投2号。",4)
            store.ingest("villager","discuss","2号","我投4号。",4)
            row = analyze(observed(store),"2号",rules=Rules(True))
            out = row["value"]["expected"]
            assert max(out["independent"],key=lambda a: out["independent"][a]["good"]) == "4号"
            assert max(out["shared_anchor"],key=lambda a: out["shared_anchor"][a]["good"]) == "2号"
            assert row["value"]["robust"]["reason"]=="model_ranking_reversal"
            alive=("1号","2号","3号","4号")
            args=(alive,alive[1:],{"1号":"2号","2号":"4号"},{"2号"})
            independent=ballot_law(*args,Behavior("i",.8,.7,0,-.12),Rules(True))
            shared=ballot_law(*args,Behavior("s",.8,.7,1,-.12),Rules(True))
            for law in (independent,shared):
                assert abs(fsum(law.values())-1) < 1e-12
            for i in range(3):
                for target in alive:
                    x=fsum(p for profile,p in independent.items() if profile[i]==target)
                    y=fsum(p for profile,p in shared.items() if profile[i]==target)
                    assert abs(x-y)<1e-12
        """)

    def test_backpressure_and_reset_during_analysis(self):
        self.run_child("""
            store = four()
            observer = VoteShadow(store,Mock(),value_enabled=True)
            entered, release = Event(), Event()
            original = analyze
            def controlled(*args,**kwargs):
                entered.set()
                assert release.wait(5)
                return original(*args,**kwargs)
            with patch("core_vote_shadow.analyze",side_effect=controlled) as call:
                obs=observed(store)
                observer.submit(obs,"2号")
                assert entered.wait(4)
                observer.submit(obs,"3号")
                store.reset()
                release.set()
                assert observer._slot.acquire(timeout=4)
                observer._slot.release()
                assert call.call_count==1
            observer._logger.info.assert_not_called()
        """)

    def test_reset_after_analysis_before_publication_allows_new_sample(self):
        self.run_child("""
            store = four()
            logger = Mock()
            observer = VoteShadow(store,logger,value_enabled=True)
            formatting, release = Event(), Event()

            def gated_dump(*args, **kwargs):
                formatting.set()
                assert release.wait(5)
                return json.dumps(*args, **kwargs)

            with patch("core_vote_shadow.json",SimpleNamespace(dumps=gated_dump)):
                observer.submit(observed(store),"2号",request_id=10)
                try:
                    assert formatting.wait(4)
                    store.reset()
                    store.ingest("villager","start","1号")
                finally:
                    release.set()
                assert observer._slot.acquire(timeout=4)
                observer._slot.release()
                logger.info.assert_not_called()

            observer.submit(observed(store),"2号",request_id=11)
            assert observer._slot.acquire(timeout=4)
            observer._slot.release()
            logger.info.assert_called_once()
            assert json.loads(logger.info.call_args.args[1])["request_id"] == 11
        """)

    def test_capture_does_not_wait_for_busy_public_journal(self):
        self.run_child("""
            store = four()
            entered, release = Event(), Event()
            def locked():
                with store._lock:
                    entered.set()
                    assert release.wait(5)
            with ThreadPoolExecutor(max_workers=1) as worker:
                future=worker.submit(locked)
                assert entered.wait(4)
                try:
                    assert store.freeze_vote("villager",4) is None
                finally:
                    release.set()
                    future.result(timeout=4)
        """)

    def test_telemetry_does_not_print_private_fields_and_retries_deduplicate(self):
        self.run_child("""
            store=four()
            logger=Mock()
            observer=VoteShadow(store,logger,value_enabled=True)
            obs=observed(store)
            observer.submit(obs,"2号",request_id=10)
            assert observer._slot.acquire(timeout=5)
            observer._slot.release()
            observer.submit(obs,"2号")
            assert observer._slot.acquire(timeout=5)
            observer._slot.release()
            logger.info.assert_called_once()
            payload=json.loads(logger.info.call_args.args[1])
            assert payload["request_id"]==10
            assert payload["value_status"]=="unverified_terminal_day"
            assert payload["model_count"]==5
            assert payload["world_count"]==60
            readable=json.dumps(payload,ensure_ascii=False)
            assert "号" not in readable
            assert "查杀" not in readable
        """)

    def test_sdk_wire_and_prompt_identical_with_shadow_off_and_on(self):
        off = self.run_child("", prelude=HTTP, mode="off", value="1")
        on = self.run_child("", prelude=HTTP, mode="shadow", value="1")
        a, b = [json.loads(run.stdout.splitlines()[-1]) for run in (off, on)]
        self.assertEqual(a, b)
        self.assertEqual(a["wire"], '{"success":true,"result":"4号"}')

    def test_cached_vote_after_last_words_has_no_new_shadow_sample(self):
        code = HTTP.replace(
            "        shadow_patch.stop()",
            "        send('vote_result', 4, '3号', '3号被投票出局')\n"
            "        send('discuss', 4, '3号', '我是预言家，4号是我的查杀。')\n"
            "        retry = client.post('/agent/interact', json=vote)\n"
            "        assert retry.status_code == 200 and retry.content == body.content\n"
            "        assert app._CORE_VOTE_SHADOW._slot.acquire(timeout=4)\n"
            "        app._CORE_VOTE_SHADOW._slot.release()\n"
            "        assert status == [('unverified_terminal_day', 60)]\n"
            "        assert len(prompts) == 1\n"
            "        shadow_patch.stop()"
        )
        self.run_child("", prelude=code, mode="shadow", value="1")

    def test_real_sdk_all_roles_and_skill_retries_with_shadow(self):
        result = self.run_child("", prelude=SDK_ROLES, mode="shadow", value="1")
        payload = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(set(payload["receipts"]), {"villager","seer","witch","wolf"})
        self.assertGreater(sum(payload["model_calls"].values()), 0)
        self.assertEqual(result.stderr.count("[CORE-VOTE-SHADOW]"), 4)

    def test_shadow_starts_only_after_asgi_body(self):
        code = HTTP.replace(
            "prompts = []",
            "prompts = []\n"
            "real_asgi = app.app\n"
            "end_of_vote = threading.Event()\n"
            "async def recording_asgi(scope, receive, send):\n"
            "    async def wrapped_send(message):\n"
            "        await send(message)\n"
            "        if scope.get('path')=='/agent/interact' and message['type']=='http.response.body':\n"
            "            end_of_vote.set()\n"
            "    await real_asgi(scope, receive, wrapped_send)"
        ).replace(
            "def traced(*args, **kwargs):",
            "def traced(*args, **kwargs):\n        assert end_of_vote.is_set()"
        ).replace("TestClient(app.app)", "TestClient(recording_asgi)")
        output = self.run_child("", prelude=code, mode="shadow", value="1")
        self.assertIn("[CORE-VOTE-SHADOW]", output.stderr)

    def test_guarded_exceptions_in_observer_do_not_affect_wire(self):
        code = HTTP.replace(
            "    body = client.post",
            "    app._CORE_VOTE_SHADOW.capture = lambda *a: (_ for _ in ()).throw(RuntimeError())\n"
            "    body = client.post"
        ).replace(
            "assert completed.wait(4), \"shadow did not run\"",
            "assert not completed.is_set()"
        ).replace(
            'assert status == [("unverified_terminal_day", 60)]', "assert status == []"
        )
        output = self.run_child("", prelude=code, mode="shadow", value="1")
        self.assertIn("CORE-VOTE-CAPTURE-SKIP", output.stderr)


if __name__ == "__main__":
    unittest.main()
