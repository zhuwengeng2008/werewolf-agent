# -*- coding: utf-8 -*-
"""Offline, dependency-free regression checks for Villager Phase 1.

Run next to the unzipped `werewolf` directory:
  python -m unittest discover -s tests -v

SDK/ModelScope are intentionally mocked. These tests do not verify live platform acceptance.
"""
import dataclasses
import importlib
import logging
import pathlib
import sys
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1] / "werewolf"
sys.path.insert(0, str(ROOT))


def _stub(name):
    module = types.ModuleType(name)
    sys.modules[name] = module
    if "." in name:
        parent, attr = name.rsplit(".", 1)
        setattr(sys.modules[parent], attr, module)
    return module


for name in ("agent_build_sdk", "agent_build_sdk.model", "agent_build_sdk.model.roles",
             "agent_build_sdk.model.werewolf_model", "agent_build_sdk.utils",
             "agent_build_sdk.utils.logger", "agent_build_sdk.sdk",
             "agent_build_sdk.sdk.role_agent", "agent_build_sdk.sdk.agent"):
    _stub(name)

sys.modules["agent_build_sdk.model.roles"].ROLE_VILLAGER = "villager"


@dataclasses.dataclass
class FakeReq:
    status: str
    name: str = ""
    message: str = ""
    round: int = 1
    role: str = "villager"


@dataclasses.dataclass
class FakeResp:
    success: bool
    result: str = None
    errMsg: str = None


wm = sys.modules["agent_build_sdk.model.werewolf_model"]
wm.AgentReq, wm.AgentResp = FakeReq, FakeResp
for status in ("START", "VOTE_RESULT", "NIGHT_INFO", "DISCUSS", "VOTE", "RESULT", "NIGHT"):
    setattr(wm, "STATUS_" + status, status.lower())
sys.modules["agent_build_sdk.utils.logger"].logger = logging.getLogger("phase1")


class FakeMemory:
    def __init__(self):
        self.clear()

    def clear(self):
        self.values, self.history = {}, []

    def has_variable(self, key):
        return key in self.values

    def load_variable(self, key):
        return self.values.get(key)

    def set_variable(self, key, value):
        self.values[key] = value

    def append_history(self, message):
        self.history.append(message)

    def load_history(self):
        return list(self.history)


class FakeBasic:
    def __init__(self, role, model_name):
        self.role, self.model_name = role, model_name
        self.memory = FakeMemory()

    def llm_caller(self, prompt):
        return "5号"


sys.modules["agent_build_sdk.sdk.role_agent"].BasicRoleAgent = FakeBasic
sys.modules["agent_build_sdk.sdk.agent"].format_prompt = lambda template, ctx: template.format(**ctx)
from villager import villager_agent as v
from villager import prompt as p


def villager(seat="2号"):
    agent = v.VillagerAgent("mock")
    agent.perceive(FakeReq("start", seat, round=1))
    return agent


class TestVillagerEvidence(unittest.TestCase):
    def test_reporting_is_not_self_claim(self):
        for message in ("3号说：我是预言家，昨晚验2号是狼人",
                        "3号说他是预言家，查杀2号",
                        "“我是预言家，昨晚验3号是狼人”",
                        "如果我是预言家，我会查3号"):
            with self.subTest(message=message):
                a = villager()
                a.perceive(FakeReq("discuss", "4号", message))
                self.assertEqual(a.memory.load_variable("seer_role_claims"), [])
                self.assertEqual(a.memory.load_variable("public_seer_claims"), [])

    def test_cross_delivery_check(self):
        a = villager()
        a.perceive(FakeReq("discuss", "4号", "我是预言家"))
        a.perceive(FakeReq("discuss", "4号", "昨晚验的是3号，结果是狼人"))
        self.assertEqual([(r["speaker"], r["target"], r["verdict"]) for r in
                          a.memory.load_variable("public_seer_claims")],
                         [("4号", "3号", "狼人")])

    def test_role_is_seat_scoped(self):
        a = villager()
        a.perceive(FakeReq("discuss", "4号", "我是预言家"))
        a.perceive(FakeReq("discuss", "5号", "昨晚验的是3号，结果是狼人"))
        self.assertEqual(a.memory.load_variable("public_seer_claims"), [])

    def test_direct_check_not_vote_proposal(self):
        a = villager()
        a.perceive(FakeReq("discuss", "4号",
                           "我是预言家，验的是1号，结果是好人；今天必须投2号"))
        checks = a.memory.load_variable("public_seer_claims")
        self.assertEqual([(r["target"], r["verdict"]) for r in checks],
                         [("1号", "好人")])

    def test_null_is_not_a_check(self):
        a = villager()
        a.perceive(FakeReq("discuss", "4号", "我是预言家"))
        a.perceive(FakeReq("discuss", "4号",
                           "昨晚验3号，回执是null，我猜3号是好人"))
        self.assertEqual(a.memory.load_variable("public_seer_claims"), [])

    def test_future_plan_not_a_check(self):
        a = villager()
        a.perceive(FakeReq("discuss", "4号", "我是预言家"))
        a.perceive(FakeReq("discuss", "4号", "我打算明晚验3号，他可能是狼人"))
        self.assertEqual(a.memory.load_variable("public_seer_claims"), [])

    def test_attributed_check_after_role_declaration(self):
        a = villager()
        a.perceive(FakeReq("discuss", "4号", "我是预言家"))
        a.perceive(FakeReq("discuss", "4号", "3号说他是预言家，查杀2号"))
        self.assertEqual(a.memory.load_variable("public_seer_claims"), [])

    def test_explicit_retraction(self):
        a = villager()
        a.perceive(FakeReq("discuss", "4号", "我是预言家"))
        a.perceive(FakeReq("discuss", "4号", "我不是预言家"))
        a.perceive(FakeReq("discuss", "4号", "昨晚验3号，结果是狼人"))
        self.assertEqual(a.memory.load_variable("public_seer_claims"), [])

    def test_no_false_witch_role_from_quote(self):
        a = villager()
        a.perceive(FakeReq("discuss", "4号", "3号说：我是女巫"))
        self.assertEqual(a.memory.load_variable("witch_role_claims"), [])

    def test_provenance_and_duplicate_delivery(self):
        a = villager()
        message = "我是预言家，验3号，结果是狼人"
        a.perceive(FakeReq("discuss", "4号", message))
        a.perceive(FakeReq("discuss", "4号", message))
        checks = a.memory.load_variable("public_seer_claims")
        self.assertEqual(len(checks), 1)
        self.assertEqual(len(checks[0]["source"]), 12)

    def test_self_known_good_refutes_claimed_wolf_check(self):
        a = villager("2号")
        a.perceive(FakeReq("discuss", "4号", "我是预言家，昨晚验2号是狼人"))
        _, evidence, _ = a._state(1, ["3号","4号","5号","6号"])
        self.assertIn("4号", evidence["contradictions"])
        self.assertIsNone(evidence["lone_plausible_seer"])

    def test_default_uses_model_not_forced_unverified_check(self):
        a = villager()
        a.perceive(FakeReq("discuss", "4号", "我是预言家"))
        a.perceive(FakeReq("discuss", "4号", "昨晚验3号，结果是狼人"))
        prompts = []
        a.llm_caller = lambda prompt: prompts.append(prompt) or "5号"
        first = a.interact(FakeReq("vote", "2号", "3号,4号,5号,6号"))
        second = a.interact(FakeReq("vote", "2号", "3号,4号,5号,6号"))
        self.assertTrue(first.success)
        self.assertEqual(first.result, "5号")
        self.assertEqual(second.result, "5号")
        self.assertEqual(len(prompts), 1)
        self.assertIn("3号", prompts[0])

    def test_model_failure_retains_evidence_based_fallback(self):
        a = villager()
        a.perceive(FakeReq("discuss", "4号", "我是预言家"))
        a.perceive(FakeReq("discuss", "4号", "昨晚验3号，结果是狼人"))
        a.llm_caller = lambda prompt: None
        result = a.interact(FakeReq("vote", "2号", "3号,4号,5号,6号"))
        self.assertEqual(result.result, "3号")

    def test_formatted_prompts_without_new_placeholders(self):
        a = villager()
        context, _, _ = a._state(1, ["3号","4号","5号","6号"])
        for template in (p.DESC_PROMPT, p.VOTE_PROMPT):
            rendered = template.format(**context)
            self.assertIn("2号", rendered)
            self.assertIn("玩家声明", rendered)
            self.assertNotIn("{choices}", rendered)

    def test_final_vote_cannot_include_self(self):
        a = villager()
        a.llm_caller = lambda prompt: "2号"
        result = a.interact(FakeReq("vote", "2号", "2号,3号,4号,5号,6号"))
        self.assertTrue(result.success)
        self.assertIn(result.result, {"3号","4号","5号","6号"})


if __name__ == "__main__":
    unittest.main()
