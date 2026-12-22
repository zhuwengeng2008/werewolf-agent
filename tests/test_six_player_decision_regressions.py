"""Exercise the real ASGI routes and role code using a fake SDK and model."""
import asyncio
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import types
import unittest
from dataclasses import dataclass
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]


class TestSixPlayerDecisionRegressions(unittest.TestCase):
    def test_role_scenarios(self):
        env = dict(os.environ, PYTHONPATH=str(PROJECT / "werewolf"), DIAG_STATIC_ACTIONS="0",
                   WEREWOLF_IFLOW_TRANSPORT_MODE="off", WEREWOLF_SHARED_INTEL="1",
                   WEREWOLF_BAYES_MODE="on", WEREWOLF_CSP_MODE="on",
                   VILLAGER_COHERENT_SEER_VOTE="1", VILLAGER_RESPECT_SINGLE_CHECK="1")
        run = subprocess.run([sys.executable, __file__, "RoleScenarios", "-v"],
                             env=env, cwd=PROJECT, capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


def install_fake_sdk():
    def module(name):
        value = types.ModuleType(name)
        sys.modules[name] = value
        if "." in name:
            parent, attr = name.rsplit(".", 1)
            setattr(sys.modules[parent], attr, value)
        return value

    module("agent_build_sdk")
    module("agent_build_sdk.model")
    roles = module("agent_build_sdk.model.roles")
    messages = module("agent_build_sdk.model.werewolf_model")
    module("agent_build_sdk.sdk")
    sdk = module("agent_build_sdk.sdk.werewolf_agent")
    role_sdk = module("agent_build_sdk.sdk.role_agent")
    templates = module("agent_build_sdk.sdk.agent")
    module("agent_build_sdk.utils")
    log_module = module("agent_build_sdk.utils.logger")

    for role in ("villager", "seer", "witch", "wolf"):
        setattr(roles, "ROLE_" + role.upper(), role)
    for status in ("start", "night", "night_info", "skill", "skill_result", "wolf_speech",
                   "discuss", "vote", "vote_result", "result"):
        setattr(messages, "STATUS_" + status.upper(), status)

    @dataclass
    class Req:
        status: str
        name: str = None
        message: str = None
        round: int = None
        role: str = None

    @dataclass
    class Resp:
        success: bool
        result: str = None
        errMsg: str = None
        skillTargetPlayer: str = None

    class Memory:
        def __init__(self):
            self.clear()

        def clear(self):
            self.values, self.history = {}, []

        def has_variable(self, key):
            return key in self.values

        def load_variable(self, key):
            return self.values[key]

        def set_variable(self, key, value):
            self.values[key] = value

        def append_history(self, value):
            self.history.append(value)

        def load_history(self):
            return list(self.history)

    class FakeRole:
        def __init__(self, role, model_name):
            self.memory = Memory()
            self.model_reply = lambda _: ""

        def llm_caller(self, prompt):
            return self.model_reply(prompt)

    class FakeWerewolf:
        def __init__(self, name, model_name):
            self.role_agent_map = {}

        def register_role_agent(self, role, instance):
            self.role_agent_map[role] = instance

        def perceive(self, req):
            return self.role_agent_map[req.role].perceive(req)

        def interact(self, req):
            return self.role_agent_map[req.role].interact(req)

    messages.AgentReq, messages.AgentResp = Req, Resp
    sdk.WerewolfAgent = FakeWerewolf
    role_sdk.BasicRoleAgent = FakeRole
    templates.format_prompt = lambda template, values: template.format(**values)
    log_module.logger = logging.getLogger("agent.builder")


if __name__ == "__main__":
    install_fake_sdk()

    import app
    from vote_utils import public_vote_intent

    class RoleScenarios(unittest.IsolatedAsyncioTestCase):
        async def post(self, path, **payload):
            body = json.dumps(payload, ensure_ascii=False).encode()
            parts = []

            async def receive():
                return {"type": "http.request", "body": body, "more_body": False}

            async def send(event):
                parts.append(event)

            await app.app({
                "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                "method": "POST", "scheme": "http", "path": "/agent/" + path,
                "query_string": b"", "headers": [(b"content-type", b"application/json")],
                "client": ("127.0.0.1", 12345), "server": ("localhost", 80),
            }, receive, send)
            self.assertEqual(parts[0]["status"], 200, parts)
            return json.loads(b"".join(p["body"] for p in parts if p["type"] == "http.response.body"))

        async def perceive(self, status, name=None, message=None, round_no=1):
            return await self.post("perceive", role=self.role, status=status, name=name,
                                   message=message, round=round_no)

        async def act(self, status, message=None, round_no=1):
            return await self.post("interact", role=self.role, status=status,
                                   message=message, round=round_no)

        async def start(self, role, seat, message=None):
            self.role = role
            self.assertEqual(await self.post("init"), {"success": True})
            await self.perceive("start", name=seat, message=message)
            self.player = app.agent.role_agent_map[role]
            self.player.model_reply = lambda _: ""
            await self.perceive("night")

        def short_deadline(self):
            async def wait_for(task, timeout):
                return await asyncio.wait_for(task, timeout=0.12)

            return patch.object(app, "asyncio", types.SimpleNamespace(
                wait_for=wait_for, to_thread=asyncio.to_thread, TimeoutError=asyncio.TimeoutError,
            ))

        async def prepare_seer(self, receipt="2号是好人"):
            await self.start("seer", "5号")
            self.assertEqual(await self.act("skill", "2号"), {"success": True, "result": "2号"})
            await self.perceive("skill_result", message=receipt)
            await self.perceive("night_info", message="平安夜")

        async def rescue(self, receipt=None, name=None):
            await self.start("witch", "2号")
            request = "今晚3号被杀，解药可用，毒药可用"
            expected = {"success": True, "result": "救3号"}
            self.assertEqual(await self.act("skill", request), expected)
            self.assertEqual(await self.act("skill", request), expected)
            if receipt is not None:
                await self.perceive("skill_result", name=name, message=receipt)
            await self.perceive("night_info", message="平安夜")

        async def test_perceive_logs_success_failed_processing_and_journal_status(self):
            await self.start("villager", "2号")
            text = "synthetic-private-message-canary"
            with self.assertLogs("pku_agent", level="INFO") as capture:
                with patch.object(app.agent, "perceive", side_effect=RuntimeError(text)):
                    failed = await self.perceive("discuss", "4号", text)
                stored = await self.perceive("discuss", "4号", text)
                duplicate = await self.perceive("discuss", "4号", text)
                with patch.object(app._SHARED_STORE, "ingest", side_effect=ValueError(text)):
                    journal_failed = await self.perceive("discuss", "4号", text)
            self.assertEqual([failed, stored, duplicate, journal_failed], [{"success": True}] * 4)
            journal = app._SHARED_STORE._states["villager"]
            self.assertEqual(sum(event.text == text for event in journal.events), 1)
            arrivals = [line for line in capture.output if "[PERCEIVE-IN]" in line]
            outcomes = [line for line in capture.output if "[PERCEIVE-OUT]" in line]
            self.assertEqual(len(arrivals), 4)
            self.assertEqual(len(outcomes), 4)
            for arrival, outcome, status in zip(arrivals, outcomes, (
                "delivery=failed journal=skipped", "delivery=ok journal=recorded",
                "delivery=ok journal=duplicate", "delivery=ok journal=failed",
            )):
                tag = arrival.split("[req=", 1)[1].split("]", 1)[0]
                self.assertIn(f"[req={tag}]", outcome)
                self.assertIn(status, outcome)
                self.assertIn("elapsed_ms=", outcome)
            self.assertNotIn(text, "\n".join(capture.output))

        async def test_action_logs_correlate_role_and_model_without_reply_text(self):
            await self.prepare_seer()
            with self.assertLogs("pku_agent", level="INFO") as route, self.assertLogs("agent.builder") as role:
                with patch("seer.seer_agent.secrets.choice", side_effect=lambda choices: choices[0]):
                    self.assertEqual(await self.act("vote", "3号,4号,2号", 1), {"success": True, "result": "3号"})
            arrival = next(line for line in route.output if "[ACTION-IN]" in line)
            response = next(line for line in route.output if "[WIRE-OUT]" in line)
            trace_tag = arrival.split("[req=", 1)[1].split("]", 1)[0]
            self.assertIn(f"[req={trace_tag}]", response)
            self.assertIn("model=not_called", response)
            self.assertIn("target='3号'", response)
            self.assertTrue(any(f"[req={trace_tag}]" in line and "[Seer-VOTE-FAST]" in line for line in role.output))

            await self.start("wolf", "2号", "你的队友是6号")
            text = "请核对公开发言 synthetic-model-reply-canary。"
            self.player.model_reply = lambda _: text
            with self.assertLogs("pku_agent", level="INFO") as route:
                self.assertEqual(await self.act("discuss"), {"success": True, "result": text})
                self.assertEqual(await self.act("discuss"), {"success": True, "result": text})
            self.assertEqual(sum("[LLM-START]" in line for line in route.output), 1)
            self.assertTrue(any("[WIRE-OUT]" in line and "model=answered" in line for line in route.output))
            self.assertTrue(any("[WOLF-ACTION-CACHE-HIT]" in line and "[req=" in line for line in route.output))
            self.assertNotIn(text, "\n".join(route.output))

        async def test_room_371090_real_timeout_keeps_wire_speech(self):
            await self.start("villager", "4号")
            speech = "暂定主票：1号。请1号解释发言，出现新证据我会调整。"
            self.player.model_reply = lambda _: speech
            self.assertEqual(await self.act("discuss"), {"success": True, "result": speech})
            started, release = threading.Event(), threading.Event()
            calls = []

            def late_vote(prompt):
                calls.append(prompt)
                started.set()
                release.wait(2)
                return "3号"

            self.player.model_reply = late_vote
            try:
                with self.short_deadline(), self.assertLogs("pku_agent", level="WARNING") as captured:
                    result = await self.act("vote", "1号,2号,3号,5号,6号")
                self.assertTrue(started.is_set())
                self.assertIn("VILLAGER-VOTE-TIMEOUT", "\n".join(captured.output))
                self.assertIn("暂定主票", calls[0])
                self.assertEqual(result, {"success": True, "result": "1号"})
            finally:
                release.set()
            await asyncio.sleep(0.04)
            self.assertEqual(await self.act("vote", "6号,3号,1号,2号,5号"), result)
            self.assertEqual(len(calls), 1)

        async def test_villager_new_coherent_public_check_can_override_plan(self):
            await self.start("villager", "4号")
            self.player.model_reply = lambda _: "暂定主票：1号。"
            await self.act("discuss")
            await self.perceive("discuss", "6号", "我是预言家，昨晚验3号是狼人。今天必须投3号。")
            self.assertEqual((await self.act("vote", "1号,2号,3号,6号"))["result"], "3号")

        async def test_villager_does_not_abandon_a_public_plan_on_an_unsupported_model_vote(self):
            await self.start("villager", "2号")
            self.player.model_reply = lambda _: "暂定主票：3号。"
            await self.act("discuss")
            self.player.model_reply = lambda _: "4号"
            reply = await self.act("vote", "1号,3号,4号")
            self.assertEqual(reply["result"], "3号")

        async def test_simulation_371092_own_gold_and_divided_ballot(self):
            await self.start("villager", "2号")
            for voter, target in enumerate((4, 4, 4, 3, 3, 3), 1):
                await self.perceive("vote", f"{voter}号", f"{target}号")
            await self.perceive("vote_result", message="平票，无人出局")
            await self.perceive("night_info", message="昨晚5号出局", round_no=2)
            await self.perceive("discuss", "6号", "第2天我倾向投3号，请补充能核对的发言和票型。", 2)
            self.player.model_reply = lambda _: "我今天投1号。"
            self.assertIn("投1号", (await self.act("discuss", round_no=2))["result"])
            await self.perceive("discuss", "1号", "第2天我倾向投4号。", 2)
            with patch.object(self.player, "llm_caller", return_value="") as model:
                speech = (await self.act("discuss", round_no=2))["result"]
                self.assertIn("3号 3票、4号 3票", speech)
                self.assertIsNone(public_vote_intent(speech))
                model.assert_not_called()
            self.player.remember_speech_plan(2, "我今天投1号。", self.player.game_epoch)
            await self.perceive("discuss", "3号", "第2天我倾向投4号。", 2)
            await self.perceive("discuss", "4号", "我是预言家，昨晚查验2号，结果2号是好人。今天建议投3号。", 2)
            _, evidence, _ = self.player._state(2, ["1号", "3号", "4号", "6号"])
            self.assertEqual(evidence["seer_tiebreak_target"], "3号")
            with patch.object(self.player, "llm_caller", return_value="1号") as model:
                self.assertEqual((await self.act("vote", "1号,3号,4号,6号", 2))["result"], "3号")
                model.assert_not_called()
            self.assertIn("我今天暂投3号", (await self.act("discuss", round_no=2))["result"])
            await self.perceive("discuss", "1号", "我才是预言家。昨晚验3号是好人。", 2)
            _, evidence, _ = self.player._state(2, ["1号", "3号", "4号", "6号"])
            self.assertIsNone(evidence["seer_tiebreak_target"])

        async def test_villager_plan_expires_and_cannot_escape_official_candidates(self):
            await self.start("villager", "4号")
            self.player.model_reply = lambda _: "暂定主票：1号。"
            await self.act("discuss")
            self.player.model_reply = lambda _: ""
            self.assertIn((await self.act("vote", "2号,3号"))["result"], ("2号", "3号"))
            self.assertEqual(self.player._speech_plan(2, ["1号", "2号"]), (None, ""))
            await self.perceive("start", "4号")
            self.assertEqual(self.player._speech_plan(1, ["1号", "2号"]), (None, ""))

        async def test_villager_late_unsent_speech_never_creates_a_vote_plan(self):
            await self.start("villager", "4号")
            release = threading.Event()

            def late_speech(_):
                release.wait(2)
                return "暂定主票：1号。"

            self.player.model_reply = late_speech
            try:
                with self.short_deadline():
                    result = await self.act("discuss")
                self.assertTrue(result["success"])
                self.assertIsNone(public_vote_intent(result["result"]))
            finally:
                release.set()
            await asyncio.sleep(0.04)
            self.assertEqual(self.player._speech_plan(1, ["1号", "2号"]), (None, ""))

        def test_speech_plan_parser_requires_a_direct_unique_current_target(self):
            self.assertEqual(public_vote_intent("暂定主票：１号，备选2号。"), "1号")
            self.assertEqual(public_vote_intent("昨天我投3号，今天我投2号。"), "2号")
            for text in (
                "2号说：暂定主票1号。", "「我今天投1号」是2号的原话。",
                "如果3号是狼，我会投1号。", "我昨天投1号。",
                "我不要投1号。", "暂定主票：1号或2号。", "我想听3号的发言。",
                "我否认主票1号。", "4号的主票是1号。",
            ):
                with self.subTest(text=text):
                    self.assertIsNone(public_vote_intent(text))

        async def test_room_371080_counterclaim_releases_only_verified_check(self):
            await self.prepare_seer()
            await self.perceive("discuss", "4号", "我是4号，真预言家。昨晚验3号是好人。")
            response = await self.act("discuss")
            self.assertIn("2号是好人", response["result"])
            self.assertIn("4号也自称预言家", response["result"])
            self.assertNotIn("3号是好人", response["result"])
            self.assertEqual((await self.act("vote", "2号,3号,4号"))["result"], "4号")

        async def test_seer_quoted_retracted_and_future_claims_do_not_trigger_reveal(self):
            with patch.dict(os.environ, {"SEER_FIRST_DAY_GOLD_MODE": "hold"}):
                await self.prepare_seer()
                self.player.model_reply = lambda _: "先问清各人的投票理由。"
                await self.perceive("discuss", "3号", "4号说：我是预言家，验2号是狼。")
                await self.perceive("discuss", "4号", "我就是预言家。")
                await self.perceive("discuss", "4号", "我不是预言家，我退水。")
                await self.perceive("discuss", "6号", "我是预言家。", round_no=2)
                result = await self.act("discuss")
                self.assertEqual(result["result"], "先问清各人的投票理由。")

        async def test_seer_day_one_vote_pressure_can_release_verified_good(self):
            await self.prepare_seer()
            await self.perceive("discuss", "4号", "我今天投2号。")
            self.assertIn("2号是好人", (await self.act("discuss"))["result"])

        async def test_seer_vote_ignores_later_checks_speech_and_eliminations(self):
            with patch("seer.seer_agent.secrets.choice", side_effect=lambda choices: choices[0]):
                for later in ("speech", "check", "night_info", "vote_result"):
                    with self.subTest(later=later):
                        await self.prepare_seer()
                        if later == "speech":
                            await self.perceive("discuss", "4号", "我是预言家。", round_no=2)
                        elif later == "check":
                            await self.perceive("night", round_no=2)
                            await self.act("skill", "4号", 2)
                            await self.perceive("skill_result", "4号", "4号是狼人", 2)
                        elif later == "night_info":
                            await self.perceive("night_info", message="3号出局", round_no=2)
                        else:
                            await self.perceive("vote_result", "3号", "3号被投票出局", 1)
                        self.assertEqual(await self.act("vote", "3号,4号,2号", 1),
                                         {"success": True, "result": "3号"})

        async def test_seer_vote_respects_settlement_and_conflicting_ballots(self):
            cases = [
                (1, False, ("2号",), "3号"),
                (2, True, ("2号",), "3号"),
                (1, True, ("2号", "2号"), "4号"),
                (1, True, ("1号", "2号"), "3号"),
            ]
            with patch("seer.seer_agent.secrets.choice", side_effect=lambda choices: choices[0]):
                for day, settled, ballots, expected in cases:
                    with self.subTest(day=day, settled=settled, ballots=ballots):
                        await self.prepare_seer()
                        for target in ballots:
                            await self.perceive("vote", "4号", target, day)
                        if settled:
                            await self.perceive("vote_result", message="平票，无人出局", round_no=day)
                        self.assertEqual(await self.act("vote", "3号,4号,2号", 2),
                                         {"success": True, "result": expected})

        async def test_seer_wire_vote_fallback_uses_the_explicit_round(self):
            await self.prepare_seer()
            await self.perceive("night", round_no=2)
            await self.act("skill", "4号", 2)
            await self.perceive("skill_result", "4号", "4号是狼人", 2)

            with patch.object(app.agent, "interact", side_effect=RuntimeError("injected SDK failure")):
                with patch("seer.seer_agent.secrets.choice", side_effect=lambda choices: choices[0]):
                    self.assertEqual(await self.act("vote", "3号,4号,2号", 1),
                                     {"success": True, "result": "3号"})
                    self.assertEqual(await self.act("vote", "3号,4号,2号", None),
                                     {"success": True, "result": "4号"})
                    self.assertEqual(await self.act("vote", "4号,3号,2号", 1),
                                     {"success": True, "result": "3号"})

        async def test_seer_timeout_respects_counterclaim_received_while_model_waits(self):
            with patch.dict(os.environ, {"SEER_FIRST_DAY_GOLD_MODE": "hold"}):
                await self.prepare_seer()
                started, release = threading.Event(), threading.Event()

                def slow_speech(_):
                    started.set()
                    release.wait(2)
                    return "这是超时后才生成的发言。"

                self.player.model_reply = slow_speech
                try:
                    with self.short_deadline(), self.assertLogs("pku_agent", level="WARNING") as captured:
                        pending = asyncio.create_task(self.act("discuss"))
                        self.assertTrue(await asyncio.to_thread(started.wait, 1))
                        await self.perceive("discuss", "4号", "我是预言家，验3号是好人。")
                        result = await pending
                    self.assertIn("SEER-DISCUSS-TIMEOUT", "\n".join(captured.output))
                    self.assertIn("2号是好人", result["result"])
                finally:
                    release.set()

        async def test_seer_does_not_report_a_null_check_under_counterclaim(self):
            await self.prepare_seer("null是好人")
            await self.perceive("discuss", "4号", "我是预言家，验3号是好人。")
            result = await self.act("discuss")
            self.assertTrue(result["success"])
            self.assertNotIn("2号是好人", result["result"])
            self.assertNotIn("我是5号预言家", result["result"])
            self.assertNotIn("null", result["result"])

        async def test_seer_skill_retry_keeps_the_first_target_and_receipt(self):
            await self.start("seer", "2号")
            self.assertEqual(await self.act("skill", "3号"), {"success": True, "result": "3号"})
            for choices in ("3号", "3号,4号", "4号,3号"):
                self.assertEqual(await self.act("skill", choices), {"success": True, "result": "3号"})

            conflict = await self.act("skill", "4号")
            self.assertEqual(conflict, {"success": False, "errMsg": "Inconsistent retry candidate set"})
            await self.perceive("skill_result", name="4号", message="4号是好人")
            self.assertEqual(self.player.memory.load_variable("checked_players"), {})

            await self.perceive("night", round_no=2)
            await self.perceive("skill_result", name="3号", message="3号是狼人", round_no=1)
            await self.perceive("skill_result", name="3号", message="3号是好人", round_no=1)
            self.assertEqual(self.player.memory.load_variable("seer_verified_by_round"), {"1": ("3号", "狼人")})
            self.assertEqual(await self.act("skill", "4号", 2), {"success": True, "result": "4号"})

            await self.start("seer", "2号")
            self.assertEqual(self.player.memory.load_variable("seer_verified_by_round"), {})
            self.assertEqual(await self.act("skill", "4号"), {"success": True, "result": "4号"})

        async def test_simulation_seer_reports_latest_check_and_explains_vote(self):
            await self.start("seer", "2号")
            await self.act("skill", "5号")
            await self.perceive("skill_result", message="5号是狼人")
            await self.perceive("night_info", message="平安夜")
            for voter, target in enumerate((5, 5, 5, 1, 1, 5), 1):
                await self.perceive("vote", f"{voter}号", f"{target}号")
            await self.perceive("vote_result", "5号", "5号被投票出局")
            await self.perceive("night", round_no=2)
            await self.act("skill", "6号", 2)
            await self.perceive("skill_result", message="6号是好人", round_no=2)
            await self.perceive("night_info", message="昨晚1号出局", round_no=2)
            speech = (await self.act("discuss", round_no=2))["result"]
            self.assertTrue(speech.startswith("我是预言家，昨晚查验6号，结果6号是好人。"), speech)
            self.assertIn("5号是狼人（已出局）", speech)
            self.assertIn("4号和已验为狼的5号都投了1号", speech)
            self.assertEqual(public_vote_intent(speech), "4号")
            self.assertEqual((await self.act("vote", "3号,4号,6号", 2))["result"], "4号")

        async def test_room_371132_confirmed_rescue_outweighs_weak_accusation(self):
            await self.rescue("女巫救了【3号】", name="2号")
            self.assertEqual(self.player._confirmed_rescues, {"3号"})
            await self.perceive("discuss", "4号", "我建议投3号。")
            self.player.model_reply = lambda _: "我今天投3号。"
            await self.act("discuss")
            self.assertIn((await self.act("vote", "1号,3号,4号"))["result"], ("1号", "4号"))

        async def test_witch_strong_role_contradiction_can_override_rescue(self):
            await self.rescue("解药使用成功")
            await self.perceive("discuss", "3号", "我是3号，真女巫。")
            self.assertEqual((await self.act("vote", "1号,3号,4号"))["result"], "3号")

        async def test_witch_pending_wrong_and_spent_only_receipts_do_not_confirm_rescue(self):
            await self.rescue()
            for receipt, name in (("", None), ("女巫救了4号", None), ("解药使用成功", "4号"),
                                  ("没有成功使用解药", None),
                                  ("解药已消耗", None)):
                with self.subTest(receipt=receipt, name=name):
                    await self.perceive("skill_result", name=name, message=receipt)
                    self.assertEqual(self.player._confirmed_rescues, set())
            await self.perceive("skill_result", message="女巫救了3号")
            self.assertEqual(self.player._confirmed_rescues, {"3号"})
            await self.perceive("start", "2号")
            self.assertEqual(self.player._confirmed_rescues, set())

        async def test_simulation_371100_witch_speech_deadline_preserves_public_plan(self):
            await self.rescue("女巫救了3号")
            await self.perceive("discuss", "1号", "我是预言家，昨晚查验6号，结果6号是狼人。今天建议投6号。")
            for voter, target in enumerate((6, 6, 6, 6, 4, 4), 1):
                await self.perceive("vote", f"{voter}号", f"{target}号")
            await self.perceive("vote_result", "6号", "6号被投票出局")
            await self.perceive("night_info", message="昨晚4号出局", round_no=2)
            await self.perceive("discuss", "5号", "第2天我倾向投2号。", 2)
            await self.perceive("discuss", "1号", "我是预言家，昨晚查验4号，结果4号是好人。今天建议投5号。", 2)
            started, release, finished = threading.Event(), threading.Event(), threading.Event()

            def late_speech(_):
                started.set()
                release.wait(2)
                finished.set()
                return "我今天投1号。"

            self.player.model_reply = late_speech
            try:
                with patch.object(app, "_WITCH_DISCUSS_TIMEOUT_S", 0.06), \
                        self.assertLogs("pku_agent", level="WARNING") as captured:
                    response = await self.act("discuss", round_no=2)
                self.assertTrue(started.is_set())
                self.assertFalse(finished.is_set())
                self.assertIn("WITCH-DISCUSS-TIMEOUT", "\n".join(captured.output))
                self.assertTrue(response["success"])
                self.assertIn("6号都投了4号", response["result"])
                self.assertNotIn("救了3号", response["result"])
                self.assertEqual(self.player._speech_plans[2]["target"], "5号")
                self.assertEqual((await self.act("vote", "1号,3号,5号", 2))["result"], "5号")
            finally:
                release.set()
                await asyncio.to_thread(finished.wait, 1)
            self.assertEqual(self.player._speech_plans[2]["target"], "5号")
            self.assertEqual((await self.act("vote", "5号,3号,1号", 2))["result"], "5号")

        async def test_witch_uses_poison_after_corroborated_tie(self):
            for case, expected in (
                ("confirmed_tie", "毒5号"),
                ("rival_seer", "不使用"),
                ("no_tie_notice", "不使用"),
                ("missing_older_ballot", "不使用"),
                ("target_already_cut", "不使用"),
            ):
                with self.subTest(case=case):
                    await self.rescue("女巫救了3号")
                    await self.perceive("discuss", "1号", "我是预言家，昨晚验6号是狼人。今天建议投6号。")
                    for voter, target in enumerate((6, 6, 6, 6, 4, 4), 1):
                        if case != "missing_older_ballot" or voter != 5:
                            await self.perceive("vote", f"{voter}号", f"{target}号")
                    await self.perceive("vote_result", "6号", "6号被投票出局")
                    await self.perceive("night_info", message="昨晚4号出局", round_no=2)
                    await self.perceive("discuss", "1号", "我是预言家，昨晚验4号是好人。今天建议投5号。", 2)
                    if case == "rival_seer":
                        await self.perceive("discuss", "3号", "我是预言家，昨晚验5号是好人。", 2)
                    for voter, target in ((1, 5), (2, 5), (3, 2), (5, 2)):
                        await self.perceive("vote", f"{voter}号", f"{target}号", 2)
                    if case != "no_tie_notice":
                        await self.perceive("vote_result", message="平票，无人出局", round_no=2)
                    await self.perceive("night", round_no=3)
                    message = "今晚5号被杀，毒药可用" if case == "target_already_cut" else "毒药可用"
                    self.assertEqual((await self.act("skill", message, 3))["result"], expected)
                    self.assertEqual((await self.act("skill", message, 3))["result"], expected)
                    if case in {"confirmed_tie", "rival_seer"}:
                        if case == "confirmed_tie":
                            await self.perceive("skill_result", message="毒药未消耗", round_no=3)
                        await self.perceive("night_info", message="昨晚1号出局", round_no=3)
                        with patch.object(self.player, "llm_caller", return_value="我会再听发言。") as model:
                            speech = (await self.act("discuss", round_no=3))["result"]
                            if case == "confirmed_tie":
                                self.assertIn("结果2比2平票", speech)
                                self.assertIn("我今天先投5号", speech)
                                model.assert_not_called()
                                self.assertEqual((await self.act("vote", "3号,5号", 3))["result"], "5号")
                            else:
                                self.assertEqual(speech, "我会再听发言。")
                                model.assert_called_once()

        async def test_online_371854_late_report_and_timeout(self):
            await self.start("villager", "6号")
            self.player.model_reply = lambda _: "我今天先投1号。"
            await self.act("discuss")
            await self.perceive("discuss", "3号", "我是3号，这里报预言家身份。昨晚查验1号，结果是好人。")
            await self.perceive("discuss", "5号", "我是女巫，昨晚我救了1号。今天请大家集中归票4号。若票型无法集中，备选退票6号。")
            release = threading.Event()

            def late_vote(_):
                release.wait(2)
                return "1号"

            self.player.model_reply = late_vote
            try:
                with patch.object(app, "_VILLAGER_VOTE_TIMEOUT_S", 0.02):
                    vote = await self.act("vote", "1号,2号,3号,4号,5号")
                self.assertEqual(vote["result"], "4号")
            finally:
                release.set()
            self.assertEqual(await self.act("vote", "5号,4号,3号,2号,1号"), vote)

        async def test_online_371950_implicit_check_and_settled_ballots(self):
            await self.start("witch", "5号")
            self.assertEqual((await self.act("skill", "今晚1号被袭击"))["result"], "救1号")
            await self.perceive("night_info", message="昨晚平安夜")
            self.assertEqual(self.player._medicine_status["antidote"], "unconfirmed")
            self.assertFalse(self.player._confirmed_rescues)
            await self.perceive("discuss", "1号", "2号我查验过，是好人，暂给金水。")
            self.assertNotIn((await self.act("vote", "1号,2号,3号,4号,6号"))["result"], ("1号", "2号"))
            await self.perceive("vote", "6号", "1号")
            scores = self.player._score_targets(["3号", "4号", "6号"], 2)[0]
            self.assertEqual(scores["6号"], 0)
            await self.perceive("vote_result", message="投票结果：平票，无人出局")
            await self.perceive("night_info", message="昨晚1号出局了", round_no=2)
            self.assertEqual((await self.act("vote", "2号,3号,4号,6号", 2))["result"], "6号")
            await self.perceive("vote", "4号", "2号", 2)
            await self.perceive("vote_result", message="投票结果：6号被投票出局", round_no=2)
            await self.perceive("night_info", message="昨晚平安夜", round_no=3)
            speech = (await self.act("discuss", round_no=3))["result"]
            self.assertIn("4号投了2号", speech)
            self.assertEqual((await self.act("vote", "2号,3号,4号", 3))["result"], "4号")

        async def test_witch_later_host_inventory_can_release_unknown_reservation(self):
            await self.rescue()
            await self.perceive("night_info", message="昨晚平安夜")
            await self.perceive("night", round_no=2)
            self.assertEqual((await self.act("skill", "今晚4号被袭击，解药可用", 2))["result"], "救4号")
            await self.perceive("skill_result", message="女巫救了3号")
            self.assertEqual(self.player._medicine_status["antidote"], "reserved")
            self.assertFalse(self.player._confirmed_rescues)
            await self.perceive("skill_result", message="女巫救了4号", round_no=2)
            self.assertEqual(self.player._confirmed_rescues, {"4号"})

        async def test_tournament_seer_first_day_policy(self):
            await self.prepare_seer()
            for output in ("3号发言比较平稳，暂时倾向好人。", "我是5号平民。"):
                with patch.dict(os.environ, {"SEER_FIRST_DAY_GOLD_MODE": "hold"}):
                    self.player.model_reply = lambda _: output
                    result = (await self.act("discuss"))["result"]
                    self.assertNotIn(output, result)
                    self.assertNotIn("2号是好人", result)
            with patch.dict(os.environ, {"SEER_FIRST_DAY_GOLD_MODE": "brief"}):
                result = (await self.act("discuss"))["result"]
                self.assertIn("昨晚查验2号，结果2号是好人", result)

        async def test_wolf_perceptions_and_deadline_finish_while_model_waits(self):
            await self.start("wolf", "2号", "你的队友是6号")
            entered, release, answer_ready = threading.Event(), threading.Event(), threading.Event()

            def slow_skill(_):
                entered.set()
                release.wait(2)
                answer_ready.set()
                return "4号"

            self.player.model_reply = slow_skill
            watchdog = threading.Timer(1, release.set)
            with patch.object(app, "_WOLF_ACTION_TIMEOUT_S", 0.15):
                pending = asyncio.create_task(self.act("skill", "3号,4号,5号"))
                watchdog.start()
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 0.8))
                    retry = asyncio.create_task(self.act("skill", "3号,4号,5号"))
                    self.assertEqual(await self.perceive("discuss", "6号", "我今天投4号。"), {"success": True})
                    self.assertEqual(await self.perceive("discuss", "6号", "我今天改投5号。"), {"success": True})
                    self.assertEqual(await self.post("checkHealth"), {"success": True, "result": "healthy"})
                    self.assertFalse(release.is_set())
                    self.assertEqual(self.player._public_vote_intents[(1, "6号")], "5号")
                    if app._SHARED_ENABLED:
                        journal = app._SHARED_STORE._states["wolf"]
                        self.assertEqual([event.text for event in journal.events if event.status == "discuss"],
                                         ["我今天投4号。", "我今天改投5号。"])
                    expected = {"success": True, "result": "3号"}
                    self.assertEqual(await pending, expected)
                    self.assertEqual(await retry, expected)
                    self.assertFalse(release.is_set())
                finally:
                    release.set()
                    watchdog.cancel()
            self.assertTrue(await asyncio.to_thread(answer_ready.wait, 0.8))
            self.assertEqual(await self.act("skill", "4号,3号,5号"), expected)
            self.assertEqual(await self.act("skill", "4号,5号"),
                             {"success": False, "errMsg": "Inconsistent retry candidate set"})

        async def test_wolf_late_private_speech_cannot_enter_the_new_game(self):
            await self.start("wolf", "2号", "你的队友是6号")
            entered, release = threading.Event(), threading.Event()

            def old_model(_):
                entered.set()
                release.wait(2)
                return "4号"

            self.player.model_reply = old_model
            old = asyncio.create_task(self.act("wolf_speech", "1号,3号,4号,5号"))
            watchdog = threading.Timer(1, release.set)
            watchdog.start()
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 0.8))
                await self.start("wolf", "3号", "你的队友是5号")
                self.assertFalse(release.is_set())
                release.set()
                self.assertEqual(await old, {"success": False, "errMsg": "Game changed while processing action"})
                self.assertEqual(self.player._our_suggestions, {})
                self.player.model_reply = lambda _: "1号"
                self.assertEqual(await self.act("wolf_speech", "1号,2号,4号"),
                                 {"success": True, "result": "今晚刀1号。"})
            finally:
                release.set()
                watchdog.cancel()

        async def test_wolf_worker_delayed_before_sdk_dispatch_cannot_enter_the_new_game(self):
            await self.start("wolf", "2号", "你的队友是6号")
            entered, release = threading.Event(), threading.Event()
            original = app.agent.interact

            def delayed_dispatch(req):
                entered.set()
                release.wait(2)
                return original(req)

            with patch.object(app.agent, "interact", delayed_dispatch):
                old = asyncio.create_task(self.act("vote", "1号,4号,5号"))
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 0.8))
                    await self.start("wolf", "3号", "你的队友是5号")
                    with patch.object(self.player, "llm_caller", side_effect=AssertionError("stale model call")) as model:
                        release.set()
                        self.assertEqual(await old, {"success": False, "errMsg": "Game changed while processing action"})
                        model.assert_not_called()
                finally:
                    release.set()

        async def test_wolf_unlabelled_night_timeout_does_not_commit_to_the_next_night(self):
            await self.start("wolf", "2号", "你的队友是6号")
            entered, release = threading.Event(), threading.Event()

            def old_model(_):
                entered.set()
                release.wait(2)
                return "3号"

            self.player.model_reply = old_model
            with patch.object(app, "_WOLF_ACTION_TIMEOUT_S", 0.15):
                old = asyncio.create_task(self.act("skill", "3号,4号", None))
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 0.8))
                    await self.perceive("night_info", message="平安夜")
                    await self.perceive("night", round_no=2)
                    self.assertEqual(await old, {"success": False, "errMsg": "Night changed while processing action"})
                    self.assertEqual(self.player._night_choices, {})
                    self.player.model_reply = lambda _: "4号"
                    self.assertEqual(await self.act("skill", "3号,4号", None), {"success": True, "result": "4号"})
                finally:
                    release.set()

        async def test_wolf_stale_prompt_does_not_call_model_after_restart(self):
            await self.start("wolf", "2号", "你的队友是6号")
            entered, release = threading.Event(), threading.Event()

            def delayed_prompt(*args):
                entered.set()
                release.wait(2)
                return "旧局提示词"

            with patch("wolf.wolf_agent.format_prompt", side_effect=delayed_prompt):
                old = asyncio.create_task(self.act("discuss"))
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 0.8))
                    await self.start("wolf", "3号", "你的队友是5号")
                    with patch.object(self.player, "model_reply") as model:
                        release.set()
                        self.assertEqual(await old, {"success": False, "errMsg": "Game changed while processing action"})
                        model.assert_not_called()
                finally:
                    release.set()

        async def test_online_wolf_public_coordination_and_language(self):
            await self.start("wolf", "6号", "你的队友是4号")
            await self.perceive("discuss", "4号", "我今天先投3号。")
            await self.perceive("discuss", "2号", "我今天投3号。")
            self.player.model_reply = lambda _: "我的队友是4号。"
            self.assertNotIn("队友", (await self.act("discuss"))["result"])
            self.player.model_reply = lambda _: ""
            self.assertEqual((await self.act("vote", "1号,2号,3号,4号,5号,6号"))["result"], "3号")

        def test_check_confidence_and_statement_boundaries(self):
            from public_evidence import _extract_seer_claims, closed_ballots
            from speech_utils import complete_speech

            explicit = _extract_seer_claims("3号", "这里报预言家身份。昨晚查验1号，结果是好人。", 1)
            implicit = _extract_seer_claims("3号", "1号我查验过，是好人。", 1)
            self.assertEqual((explicit[0]["confidence"], implicit[0]["confidence"]),
                             ("explicit", "implicit"))
            for text in ("2号说：1号我查验过，是好人。", "若1号我查验过，是好人就保他。",
                         "我查验1号，结果没出来，但感觉是好人。", "“1号我查验过，是好人”。"):
                self.assertFalse(_extract_seer_claims("3号", text, 1), text)
            rows = [(1, "4号", "1号"), (1, "4号", "2号"), (1, "5号", "2号"), (2, "6号", "2号")]
            self.assertEqual(closed_ballots(rows, {1, 2}, 2), [(1, "5号", "2号")])
            speech = complete_speech("我先看之前的公开发言。" + "很长" * 50 + "。我今天投4号。", 30)
            self.assertLessEqual(len(speech), 30)
            self.assertTrue(speech.endswith("我今天投4号。"))

        async def test_simulation_371093_wolf_replies_to_initiator_and_commits_own_target(self):
            await self.start("wolf", "2号", "你的队友是6号")
            await self.perceive("wolf_speech", "6号", "今晚刀3号。")
            self.player.model_reply = lambda _: "4号"
            self.assertEqual((await self.act("wolf_speech"))["result"], "今晚刀3号。")
            self.assertEqual((await self.act("skill", "1号,2号,3号,4号,5号,6号"))["result"], "3号")
            await self.perceive("night_info", message="平安夜")
            await self.perceive("vote_result", "1号", "1号被投票出局")
            await self.perceive("night", round_no=2)
            self.player.model_reply = lambda _: "没有明确目标，请队友建议。"
            plan = await self.act("wolf_speech", round_no=2)
            self.assertEqual(plan["result"], "今晚刀3号。")
            await self.perceive("wolf_speech", "6号", "今晚刀5号。", 2)
            self.assertEqual(await self.act("wolf_speech", round_no=2), plan)
            self.assertEqual((await self.act("skill", "2号,3号,4号,5号,6号", 2))["result"], "3号")

    unittest.main()
