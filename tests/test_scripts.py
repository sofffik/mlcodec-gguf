"""Run every script-style test file in its own process; see conftest.py."""
import os, subprocess, sys
import pytest
from conftest import HERE, script_tests

ROOT = os.path.dirname(HERE)


@pytest.mark.parametrize("name", script_tests())
def test_script(name):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (ROOT, env.get("PYTHONPATH")) if p)
    r = subprocess.run([sys.executable, os.path.join(HERE, name)], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    assert r.returncode == 0, "%s exited with %d:\n%s" % (name, r.returncode, r.stdout[-4000:])
