"""Exercise the opt-in direct transport through app's compact HTTP wire.

Reuses the existing fake-SDK bootstrap; no network and no external API keys.
"""
import os
from pathlib import Path
import subprocess
import sys
import unittest

from test_wolf_deadline import SCRIPT as WOLF_SCRIPT

ROOT = Path(__file__).resolve().parents[1] / 'werewolf'
BOOTSTRAP = WOLF_SCRIPT.split('\nimport app\n', 1)[0]
CASE = r'''
import app
from iflow_transport import IFlowTransport
from types import SimpleNamespace

class FakeClient:
    def __init__(self, **opts):
        self.options=opts
        self.calls=[]
        self.chat=self.completions=self
    def create(self, **opts):
        self.calls.append(opts)
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason='stop',message=SimpleNamespace(content='我暂先讨论3号的具体推票依据，欢迎他说明原话。'))])
clients=[]
def factory(**opts):
    c=FakeClient(**opts)
    clients.append(c)
    return c

app._IFLOW_TRANSPORT=IFlowTransport(mode='speech',thinking='off',
                                   client_factory=factory)

def wire(response):
    return json.loads(response.body.decode('utf-8'))

async def test():
    await app.init_agent()
    await app.perceive(app.PerceiveRequest(status='start', role='villager', name='4号',round=1))
    req=app.InteractRequest(status='discuss',role='villager',name='4号',round=1)
    response=wire(await app.interact(req))
    assert response == {'success':True,'result':'我暂先讨论3号的具体推票依据，欢迎他说明原话。'}, response
    assert len(clients)==1 and len(clients[0].calls)==1
    assert clients[0].calls[0]['extra_body']=={'enable_thinking':False}
    assert clients[0].options['max_retries']==0
    # Vote is SDK-backed when mode=speech; it must not route through direct client.
    vote=app.InteractRequest(status='vote',role='villager',name='4号',round=1,
                             message='2号,3号,5号,6号')
    result=wire(await app.interact(vote))
    assert result=={'success':True,'result':'6号'}, result
    assert len(clients[0].calls)==1, clients[0].calls
    print('IFLOW-INTEGRATION-SMOKE-OK')
asyncio.run(test())
'''

class TestDistilledTransportIntegration(unittest.TestCase):
    def test_opt_in_speech_and_vote_stays_sdk(self):
        env=dict(os.environ)
        env['WEREWOLF_SHARED_INTEL']='0'
        env['WEREWOLF_BAYES_MODE']='off'
        env['WEREWOLF_CSP_MODE']='off'
        env['WEREWOLF_IFLOW_TRANSPORT_MODE']='off'  # override after import
        env['BASE_URL']='https://apis.iflow.cn/v1'
        env['MODEL_NAME']='iflow/qwen3.8-flash'
        env['API_KEY']='mock-only'
        env['PYTHONPATH']=str(ROOT)
        test=subprocess.run([sys.executable,'-c',BOOTSTRAP+'\n'+CASE],env=env,cwd=ROOT,
                            capture_output=True,text=True,timeout=20)
        self.assertEqual(test.returncode,0,test.stdout+'\n'+test.stderr)
        self.assertIn('IFLOW-INTEGRATION-SMOKE-OK',test.stdout)

if __name__ == '__main__':
    unittest.main()
