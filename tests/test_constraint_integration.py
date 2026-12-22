"""HTTP adapter opt-in/opt-out smoke tests using existing fake SDK integration harness.

No model request, provider credentials, or image classifier is loaded.
"""
import os
import pathlib
import re
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TESTS = pathlib.Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))
from test_bayesian_integration import SCRIPT as BASE_SCRIPT

PATCH_FROM = "prompt=app.agent.role_agent_map['villager'].last_prompt\n"
PATCH_TO = PATCH_FROM + r'''
    if app._CSP_MODE == 'on' and app._SHARED_ENABLED:
        assert '【硬约束与软证据' in prompt, prompt
        assert '4号/R1/e' in prompt, prompt
        assert '4号若真是预言家' in prompt, prompt
    else:
        assert '【硬约束与软证据' not in prompt, prompt
'''
assert PATCH_FROM in BASE_SCRIPT
SCRIPT = BASE_SCRIPT.replace(PATCH_FROM, PATCH_TO)


class TestConstraintAdapter(unittest.TestCase):
    def _run(self, csp, *, bayes="off", shared="1"):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "werewolf")
        env["WEREWOLF_CSP_MODE"] = csp
        env["WEREWOLF_BAYES_MODE"] = bayes
        env["WEREWOLF_SHARED_INTEL"] = shared
        env["DIAG_STATIC_ACTIONS"] = "0"
        out = subprocess.run([sys.executable, "-c", SCRIPT], cwd=str(ROOT / "werewolf"),
                             env=env, text=True, capture_output=True, timeout=25)
        self.assertEqual(out.returncode, 0, out.stdout + "\n" + out.stderr)
        self.assertIn("SUCCESS-HTTP-AND-ROLE-PROMPT", out.stdout)
        result = re.search(r"PROMPT_SHA=([0-9a-f]{64})", out.stdout)
        self.assertIsNotNone(result, out.stdout)
        return result.group(1), out.stderr

    def test_default_csp_off_original_prompt(self):
        off, _ = self._run("off")
        shadow, logs = self._run("shadow")
        self.assertEqual(off, shadow)
        self.assertIn("CSP-SHADOW", logs)

    def test_csp_on_changes_prompt_not_http(self):
        off, _ = self._run("off")
        on, logs = self._run("on")
        self.assertNotEqual(off, on)
        self.assertIn("CSP-ON", logs)

    def test_csp_shadow_preserves_bayesian_on_prompt(self):
        before, _ = self._run("off", bayes="on")
        after, _ = self._run("shadow", bayes="on")
        self.assertEqual(before, after)

    def test_bayesian_shadow_with_csp_off_is_noop(self):
        a, _ = self._run("off", bayes="off")
        b, _ = self._run("off", bayes="shadow")
        self.assertEqual(a, b)

    def test_csp_on_but_shared_disabled_is_noop(self):
        off, _ = self._run("off", shared="0")
        on, _ = self._run("on", shared="0")
        self.assertEqual(off, on)

    def test_both_on_changes_prompt_but_wire_stays_minimal(self):
        baseline, _ = self._run("on", bayes="off")
        both, _ = self._run("on", bayes="on")
        self.assertNotEqual(baseline, both)


if __name__ == "__main__":
    unittest.main()
