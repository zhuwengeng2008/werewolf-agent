# -*- coding: utf-8 -*-
"""Wolf action deadline, singleflight, and compact wire, without network/SDK."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1] / "werewolf"

SCRIPT = r'''
import asyncio, json, os, sys, time, types
from collections import defaultdict


def mod(name):
    if name in sys.modules:
        return sys.modules[name]
    m = types.ModuleType(name)
    sys.modules[name] = m
    if '.' in name:
        parent, attr = name.rsplit('.', 1)
        setattr(sys.modules[parent], attr, m)
    return m

# Stub HTTP/image libraries too, so the test works without pip install.
for name in ('fastapi','fastapi.responses','starlette','starlette.concurrency',
             'pydantic','uvicorn','numpy','joblib','PIL','PIL.Image'):
    mod(name)
class FastAPI:
    def __init__(self,*a,**kw): pass
    def get(self,*a,**kw): return lambda f:f
    def post(self,*a,**kw): return lambda f:f
sys.modules['fastapi'].FastAPI=FastAPI
class Response:
    def __init__(self,content,media_type): self.body=content
sys.modules['fastapi.responses'].Response=Response
async def run_in_threadpool(fn,*a,**kw): return fn(*a,**kw)
sys.modules['starlette.concurrency'].run_in_threadpool=run_in_threadpool
class BaseModel:
    def __init__(self,**values):
        for name in type(self).__annotations__:
            setattr(self,name,values.get(name,getattr(type(self),name,None)))
sys.modules['pydantic'].BaseModel=BaseModel
sys.modules['joblib'].load=lambda path:None

for name in (
    'agent_build_sdk','agent_build_sdk.model','agent_build_sdk.model.roles',
    'agent_build_sdk.model.werewolf_model','agent_build_sdk.sdk',
    'agent_build_sdk.sdk.werewolf_agent',
):
    mod(name)
roles = sys.modules['agent_build_sdk.model.roles']
for role in ('VILLAGER', 'WOLF', 'SEER', 'WITCH'):
    setattr(roles, 'ROLE_' + role, role.lower())

class Req:
    def __init__(self, **kw): self.__dict__.update(kw)
sys.modules['agent_build_sdk.model.werewolf_model'].AgentReq = Req

class Memory:
    def __init__(self): self.state = {'name': '5号'}
    def clear(self): self.state.clear()
    def load_variable(self,k): return self.state.get(k)
    def set_variable(self,k,v): self.state[k]=v

class Role:
    def __init__(self, model_name):
        self.memory = Memory()
        self.calls = 0
        self.slow = 0
        self.last_prompt = ''
        self._our_suggestions = {('round','2'): '4号'}
    def llm_caller(self, prompt):
        self.calls += 1
        self.last_prompt = prompt
        if self.slow: time.sleep(self.slow)
        return '6号'
    def safe_night_skill(self, req):
        from vote_utils import parse_vote_choices, filter_vote_choices
        choices = filter_vote_choices(parse_vote_choices(req.message), self.memory.load_variable('name'), ['3号'])
        planned = self._our_suggestions.get(('round', str(req.round)))
        target = planned if planned in choices else next(iter(choices), None)
        return types.SimpleNamespace(success=target is not None, result=target, errMsg=None, skillTargetPlayer=None)

for pkg in ('seer','villager','witch','wolf'):
    mod(pkg).__path__=[]
for path,name in (
    ('seer.seer_agent','SeerAgent'),('villager.villager_agent','VillagerAgent'),
    ('witch.witch_agent','WitchAgent'),('wolf.wolf_agent','WolfAgent')):
    setattr(mod(path), name, Role)

class Resp:
    def __init__(self, value):
        self.success=True
        self.result=value
        self.errMsg=None
        self.skillTargetPlayer=None

class Werewolf:
    def __init__(self,*a,**k):
        self.role_agent_map = {}
        self.calls = defaultdict(int)
        self.delay_after = 0
    def register_role_agent(self, key, role): self.role_agent_map[key]=role
    def perceive(self, req):
        if req.status == 'start':
            self.role_agent_map[req.role].memory.set_variable('name',req.name)
    def interact(self, req):
        self.calls[(req.role,req.status,req.round)] += 1
        value = self.role_agent_map[req.role].llm_caller('原角色任务：只输出玩家号。')
        if self.delay_after: time.sleep(self.delay_after)
        return Resp(value if value is not None else '2号')
sys.modules['agent_build_sdk.sdk.werewolf_agent'].WerewolfAgent = Werewolf

import app
assert app._SHARED_ENABLED is False
assert app._CSP_MODE == 'off'
assert app._BAYES_MODE == 'off'

def decoded(response):
    return json.loads(response.body.decode('utf-8'))

async def main():
    await app.init_agent()
    await app.perceive(app.PerceiveRequest(status='start',role='wolf',name='5号',message='3号',round=1))
    wolf = app.agent.role_agent_map['wolf']
    # LLM timeout: SDK's slow call is discarded; its role-level fallback is quick.
    app._WOLF_LLM_TIMEOUT_S = .055
    app._WOLF_ACTION_TIMEOUT_S = .5
    wolf.slow = .19
    vote = app.InteractRequest(status='vote',role='wolf',round=1,name='5号',
                               message='2号,3号,4号,5号,6号')
    start = time.monotonic()
    one, two = await asyncio.gather(app.interact(vote), app.interact(vote))
    assert time.monotonic() - start < .17
    assert decoded(one) == decoded(two) == {'success':True,'result':'2号'}
    assert app.agent.calls[('wolf','vote',1)] == 1, app.agent.calls
    assert wolf.calls == 1
    await asyncio.sleep(.22)  # original vendor answer comes in too late; ignored
    assert decoded(await app.interact(vote)) == {'success':True,'result':'2号'}
    assert wolf.calls == 1

    # Outer timeout: even if SDK itself stalls beyond bounded LLM, return a
    # deterministic skill plan and never replace it with a late SDK answer.
    wolf.slow = .02
    app.agent.delay_after = .24
    app._WOLF_LLM_TIMEOUT_S = .35
    app._WOLF_ACTION_TIMEOUT_S = .065
    skill = app.InteractRequest(status='skill', role='wolf', round=2,name='5号',
                                message='2号,3号,4号,5号,6号')
    start = time.monotonic()
    a, b = await asyncio.gather(app.interact(skill),app.interact(skill))
    assert time.monotonic() - start < .16
    assert decoded(a) == decoded(b) == {'success':True,'result':'4号'}
    assert app.agent.calls[('wolf','skill',2)] == 1, app.agent.calls
    await asyncio.sleep(.30)
    assert decoded(await app.interact(skill)) == {'success':True,'result':'4号'}
    assert app.agent.calls[('wolf','skill',2)] == 1

    # A canceled HTTP waiter cannot cancel the underlying single-flight SDK.
    app.agent.delay_after = .15
    app._WOLF_ACTION_TIMEOUT_S = .40
    cancel_req = app.InteractRequest(status='vote',role='wolf',round=3,name='5号',
                                     message='2号,3号,4号,5号,6号')
    task = asyncio.create_task(app.interact(cancel_req))
    await asyncio.sleep(.015)
    task.cancel()
    try: await task
    except asyncio.CancelledError: pass
    completed = decoded(await app.interact(cancel_req))
    assert completed == {'success':True,'result':'6号'},completed
    assert app.agent.calls[('wolf','vote',3)] == 1

    # Other roles retain the old (unbounded here, but independently protected)
    # llm wrapper, no new prompt or output protocol.
    app.agent.delay_after = 0
    good = app.agent.role_agent_map['seer']
    good.slow = 0
    assert good.llm_caller('hello') == '6号'

    # Empty official candidate set: fail explicitly, never return an ally.
    bad = app.InteractRequest(status='skill',role='wolf',round=4,name='5号',
                              message='3号,5号')
    app.agent.delay_after=.20
    app._WOLF_ACTION_TIMEOUT_S=.05
    assert decoded(await app.interact(bad))['success'] is False

    # A new game start invalidates old action responses even without /agent/init.
    app.agent.delay_after=0
    wolf.slow=0
    app._WOLF_LLM_TIMEOUT_S=.3
    app._WOLF_ACTION_TIMEOUT_S=.4
    count_before=app.agent.calls[('wolf','vote',1)]
    await app.perceive(app.PerceiveRequest(status='start',role='wolf',
                                          name='5号',message='3号',round=1))
    assert decoded(await app.interact(vote)) == {'success':True,'result':'6号'}
    assert app.agent.calls[('wolf','vote',1)] == count_before+1

    # API/model exception must not turn into missing action when legal targets exist.
    role_llm=wolf.llm_caller
    def broken_model(_): raise RuntimeError('simulated provider 429')
    wolf.llm_caller=broken_model
    err_vote=app.InteractRequest(status='vote',role='wolf',round=8,name='5号',
                                 message='2号,3号,4号,5号,6号')
    assert decoded(await app.interact(err_vote)) == {'success':True,'result':'2号'}
    wolf.llm_caller=role_llm
    print('WOLF-DEADLINE-SMOKE-OK')

asyncio.run(main())
'''

class TestWolfDeadline(unittest.TestCase):
    def test_wolf_deadline_and_singleflight(self):
        env = dict(os.environ)
        env['WEREWOLF_SHARED_INTEL'] = '0'
        env['WEREWOLF_BAYES_MODE'] = 'off'
        env['WEREWOLF_CSP_MODE'] = 'off'
        env['PYTHONPATH'] = str(ROOT)
        out = subprocess.run([sys.executable, '-c', SCRIPT],cwd=ROOT,env=env,
                             capture_output=True,text=True,timeout=20)
        self.assertEqual(out.returncode, 0, out.stdout + '\n' + out.stderr)
        self.assertIn('WOLF-DEADLINE-SMOKE-OK',out.stdout)

if __name__ == '__main__':
    unittest.main()
