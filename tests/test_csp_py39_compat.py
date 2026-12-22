"""Regression for the production Python-3.9 CSP import TypeError.

Our Dockerfile uses python:3.9, where evaluated `int | None` annotations
raise TypeError during module import.  This test verifies there are no such
runtime annotations and checks a complete CSP enabled prompt path offline.
"""
import ast
import pathlib
import shutil
import subprocess
import sys
import unittest
from typing import Optional, get_type_hints

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE = ROOT / 'werewolf' / 'constraint_reasoner.py'


class TestCSPProductionCompat(unittest.TestCase):
    def test_deployed_image_is_py39(self):
        dockerfile = (ROOT / 'Dockerfile').read_text(encoding='utf8')
        self.assertIn('python:3.9', dockerfile)

    def test_no_python310_union_runtime_annotations(self):
        source = MODULE.read_text(encoding='utf8')
        tree = ast.parse(source, feature_version=(3, 9))
        found = []
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign):
                if any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr)
                       for n in ast.walk(node.annotation)):
                    found.append(node.lineno)
            elif isinstance(node, ast.arg) and node.annotation is not None:
                if any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr)
                       for n in ast.walk(node.annotation)):
                    found.append(node.lineno)
        self.assertEqual(found, [], 'Unsupported runtime PEP604 annotations on Python 3.9')
        self.assertIn('Optional[int]', source)

    def test_csp_dataclasses_annotations_resolve(self):
        sys.path.insert(0, str(ROOT / 'werewolf'))
        from constraint_reasoner import ConstraintReport, Scenario
        self.assertEqual(get_type_hints(ConstraintReport)['min_penalty'], Optional[int])
        self.assertIn('minimum_as_claimed', get_type_hints(Scenario))

    def test_csp_prompt_injection_never_skips(self):
        # Inherits the existing fake HTTP/SDK harness; this additionally
        # rejects silent failures even if another prompt path happened to work.
        test_dir = str(ROOT / 'tests')
        if test_dir not in sys.path:
            sys.path.insert(0, test_dir)
        from test_constraint_integration import TestConstraintAdapter
        _, stderr = TestConstraintAdapter('runTest')._run('on')
        self.assertIn('[CSP-ON]', stderr)
        self.assertNotIn('[CSP-SKIP]', stderr)

    @unittest.skipUnless(shutil.which('python3.9'), 'Python 3.9 executable not installed locally')
    def test_csp_import_under_exact_python39(self):
        cmd = ['python3.9', '-c',
               'import sys;sys.path.insert(0,%r);'
               'import constraint_reasoner;print("CSP-PY39-IMPORT-OK")' % str(ROOT / 'werewolf')]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('CSP-PY39-IMPORT-OK', result.stdout)


if __name__ == '__main__':
    unittest.main()
