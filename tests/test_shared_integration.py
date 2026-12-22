# -*- coding: utf-8 -*-
"""End-to-end FastAPI adapter smoke test with a fake SDK, no network or API key."""
import os
import pathlib
import subprocess
import sys
import textwrap
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1] / 'werewolf'

SCRIPT = r'''
import asyncio
import json
import sys
import types
import dataclasses


def mod(name):
    m = types.ModuleType(name)
    sys.modules[name] = m
    if '.' in name:
        parent, attr = name.rsplit('.', 1)
        setattr(sys.modules[parent], attr, m)
    return m

for name in (
    'agent_build_sdk', 'agent_build_sdk.model', 'agent_build_sdk.model.roles',
    'agent_build_sdk.model.werewolf_model', 'agent_build_sdk.sdk',
    'agent_build_sdk.sdk.werewolf_agent',
):
    mod(name)
roles = sys.modules['agent_build_sdk.model.roles']
for key in ('VILLAGER', 'WOLF', 'SEER', 'WITCH'):
    setattr(roles, 'ROLE_' + key, key.lower())

@dataclasses.dataclass
class FakeReq:
    status: str
    name: str = None
    message: str = None
    round: int = None
    role: str = None

sys.modules['agent_build_sdk.model.werewolf_model'].AgentReq = FakeReq

class Memory:
    def clear(self): pass
    def load_variable(self, key): return '1号' if key == 'name' else []

class FakeRole:
    def __init__(self, model_name):
        self.memory = Memory()
        self.last_prompt = None
    def llm_caller(self, prompt):
        self.last_prompt = prompt
        return '2号'

for package in ('seer','villager','witch','wolf'):
    pkg = mod(package)
    pkg.__path__ = []

for name,klass in (('seer.seer_agent','SeerAgent'),('villager.villager_agent','VillagerAgent'),
                   ('witch.witch_agent','WitchAgent'),('wolf.wolf_agent','WolfAgent')):
    m = mod(name)
    setattr(m, klass, FakeRole)

class FakeResponse:
    success = True
    result = '2号'
    errMsg = None
    skillTargetPlayer = None

class FakeWerewolfAgent:
    def __init__(self, *a, **kw): self.role_agent_map = {}
    def register_role_agent(self, role, agent): self.role_agent_map[role] = agent
    def perceive(self, req): pass
    def interact(self, req):
        role = self.role_agent_map[req.role]
        role.llm_caller('原角色任务：只返回官方合法候选中的一个编号。')
        return FakeResponse()

sys.modules['agent_build_sdk.sdk.werewolf_agent'].WerewolfAgent = FakeWerewolfAgent
import app
assert app._SHARED_ENABLED is True

async def exercise():
    await app.perceive(app.PerceiveRequest(status='start', role='villager', name='1号', round=1))
    await app.perceive(app.PerceiveRequest(status='night_info', role='villager', message='平安夜', round=1))
    await app.perceive(app.PerceiveRequest(status='discuss', role='villager', name='4号',
                                           message='3号说：我是预言家，验2号是狼人', round=1))
    response = await app.interact(app.InteractRequest(status='vote', role='villager', round=1,
                                                       name='1号', message='2号,3号,4号,5号,6号'))
    payload = json.loads(response.body.decode('utf-8'))
    assert payload == {'success': True, 'result': '2号'}, payload
    prompt = app.agent.role_agent_map['villager'].last_prompt
    assert '4号/R1' in prompt, prompt
    assert '3号说：我是预言家' in prompt, prompt
    assert '【原角色任务与输出格式：优先执行】' in prompt, prompt
    assert prompt.endswith('原角色任务：只返回官方合法候选中的一个编号。')
    assert app._CURRENT_INTERACTION.get() is None

asyncio.run(exercise())
print('MOCK-INTEGRATION-OK')
'''


class TestHttpIntegration(unittest.TestCase):
    def test_shared_prompt_and_minimal_http_wire(self):
        env = dict(os.environ)
        env['WEREWOLF_SHARED_INTEL'] = '1'
        env['PYTHONPATH'] = str(ROOT)
        output = subprocess.run([sys.executable, '-c', SCRIPT], cwd=str(ROOT),
                                env=env, capture_output=True, text=True, timeout=25)
        self.assertEqual(output.returncode, 0, output.stdout + '\n' + output.stderr)
        self.assertIn('MOCK-INTEGRATION-OK', output.stdout)

    def test_disabled_opt_out_keeps_original_prompt(self):
        script = SCRIPT.replace("assert app._SHARED_ENABLED is True", "assert app._SHARED_ENABLED is False")
        script = script.replace("assert '4号/R1' in prompt, prompt", "assert '4号/R1' not in prompt, prompt")
        script = script.replace("assert '3号说：我是预言家' in prompt, prompt", "assert '3号说：我是预言家' not in prompt, prompt")
        script = script.replace("assert '【原角色任务与输出格式：优先执行】' in prompt, prompt", "assert '【原角色任务与输出格式：优先执行】' not in prompt, prompt")
        env = dict(os.environ)
        env['WEREWOLF_SHARED_INTEL'] = '0'
        env['PYTHONPATH'] = str(ROOT)
        output = subprocess.run([sys.executable, '-c', script], cwd=str(ROOT),
                                env=env, capture_output=True, text=True, timeout=25)
        self.assertEqual(output.returncode, 0, output.stdout + '\n' + output.stderr)
        self.assertIn('MOCK-INTEGRATION-OK', output.stdout)


if __name__ == '__main__':
    unittest.main()
