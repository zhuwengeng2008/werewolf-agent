# -*- coding: utf-8 -*-
"""FastAPI wire & feature-flag smoke without SDK or third-party installs.

Mocks only the HTTP transport and SDK. It does not make a model request.
"""
import os
import pathlib
import re
import subprocess
import sys
import textwrap
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1] / 'werewolf'

SCRIPT = r'''
import asyncio, hashlib, json, os, sys, types

def mod(name):
    m = types.ModuleType(name)
    sys.modules[name] = m
    if '.' in name:
        parent, attr = name.rsplit('.',1)
        setattr(sys.modules[parent], attr, m)
    return m

# Transport and image packages are stubbed: this tests the HTTP schema, not PIL.
for name in ('fastapi','fastapi.responses','starlette','starlette.concurrency',
             'pydantic','uvicorn','numpy','joblib','PIL','PIL.Image',
             'agent_build_sdk','agent_build_sdk.model','agent_build_sdk.model.roles',
             'agent_build_sdk.model.werewolf_model','agent_build_sdk.sdk',
             'agent_build_sdk.sdk.werewolf_agent'):
    mod(name)

class FakeFastAPI:
    def __init__(self, *a, **k): pass
    def get(self, *a, **k): return lambda fn: fn
    def post(self, *a, **k): return lambda fn: fn
sys.modules['fastapi'].FastAPI = FakeFastAPI
class Response:
    def __init__(self, content, media_type): self.body = content
sys.modules['fastapi.responses'].Response = Response
async def run_in_threadpool(fn, *a, **kw): return fn(*a, **kw)
sys.modules['starlette.concurrency'].run_in_threadpool = run_in_threadpool
class BaseModel:
    def __init__(self, **kw):
        for key in type(self).__annotations__:
            setattr(self,key,kw.get(key, getattr(type(self),key,None)))
sys.modules['pydantic'].BaseModel = BaseModel
sys.modules['joblib'].load = lambda _: None

roles = sys.modules['agent_build_sdk.model.roles']
for name in ('VILLAGER','WOLF','SEER','WITCH'):
    setattr(roles, 'ROLE_'+name, name.lower())
class Req:
    def __init__(self, **kw): self.__dict__.update(kw)
sys.modules['agent_build_sdk.model.werewolf_model'].AgentReq = Req

class Memory:
    def clear(self): pass
    def load_variable(self,key): return '1号' if key == 'name' else {}
class Role:
    def __init__(self, model_name):
        self.memory = Memory()
        self.last_prompt = ''
    def llm_caller(self, prompt):
        self.last_prompt = prompt
        return '2号'

for package in ('seer','villager','witch','wolf'):
    pkg = mod(package)
    pkg.__path__ = []
for name, klass in (('seer.seer_agent','SeerAgent'),('villager.villager_agent','VillagerAgent'),
                    ('witch.witch_agent','WitchAgent'),('wolf.wolf_agent','WolfAgent')):
    setattr(mod(name), klass, Role)

class Resp:
    success=True
    result='2号'
    errMsg=None
    skillTargetPlayer=None
class FakeWerewolf:
    def __init__(self,*args,**kw): self.role_agent_map={}
    def register_role_agent(self,role,agent): self.role_agent_map[role]=agent
    def perceive(self,req): pass
    def interact(self,req):
        agent=self.role_agent_map[req.role]
        agent.llm_caller('原角色任务：只输出当前候选中的一个座位。')
        return Resp()
sys.modules['agent_build_sdk.sdk.werewolf_agent'].WerewolfAgent=FakeWerewolf

import app

async def check():
    await app.perceive(app.PerceiveRequest(status='start',role='villager',name='1号',round=1))
    await app.perceive(app.PerceiveRequest(status='night_info',role='villager',message='平安夜',round=1))
    await app.perceive(app.PerceiveRequest(status='discuss',role='villager',name='4号',
                                          message='我是预言家，昨晚我验了3号，结果是狼人',round=1))
    rsp=await app.interact(app.InteractRequest(status='vote',role='villager',name='1号',
                                               round=1,message='2号,3号,4号,5号,6号'))
    assert json.loads(rsp.body.decode('utf-8')) == {'success':True,'result':'2号'}
    prompt=app.agent.role_agent_map['villager'].last_prompt
    if app._SHARED_ENABLED:
        assert '【原角色任务与输出格式：优先执行】' in prompt
        assert '4号/R1' in prompt
    else:
        assert '【原角色任务与输出格式：优先执行】' not in prompt
        assert '4号/R1' not in prompt
    assert prompt.endswith('原角色任务：只输出当前候选中的一个座位。')
    if app._BAYES_MODE=='on' and app._SHARED_ENABLED:
        assert '【试验性贝叶斯信念' in prompt
        assert '3号: 基线' in prompt
    else:
        assert '【试验性贝叶斯信念' not in prompt
    assert app._CURRENT_INTERACTION.get() is None
    print('PROMPT_SHA='+hashlib.sha256(prompt.encode('utf-8')).hexdigest())
    print('SUCCESS-HTTP-AND-ROLE-PROMPT')

asyncio.run(check())
'''


class TestBayesianAdapter(unittest.TestCase):
    def _run(self, mode, shared='1'):
        env = dict(os.environ)
        env['WEREWOLF_SHARED_INTEL'] = shared
        env['WEREWOLF_BAYES_MODE'] = mode
        env['PYTHONPATH'] = str(ROOT)
        out = subprocess.run([sys.executable,'-c',SCRIPT],env=env,cwd=str(ROOT),
                             text=True,capture_output=True,timeout=25)
        self.assertEqual(out.returncode,0,out.stdout+'\n'+out.stderr)
        self.assertIn('SUCCESS-HTTP-AND-ROLE-PROMPT',out.stdout)
        result = re.search(r'PROMPT_SHA=([0-9a-f]{64})',out.stdout)
        self.assertIsNotNone(result,out.stdout)
        return result.group(1)

    def test_on_injects_without_changing_http(self):
        off=self._run('off')
        on=self._run('on')
        self.assertNotEqual(off,on)

    def test_shadow_does_not_change_model_prompt(self):
        self.assertEqual(self._run('off'),self._run('shadow'))

    def test_switch_off_shared_disables_bayes_injection(self):
        self.assertEqual(self._run('off','0'),self._run('on','0'))


if __name__=='__main__':
    unittest.main()
