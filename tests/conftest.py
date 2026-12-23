"""Some test files are plain scripts (`python tests/test_x.py`, exit code 0 = passed) and exit when they finish, which
would stop pytest. They are not imported here; test_scripts.py runs each one in its own process."""
import glob, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ARGS = {"test_streaming.py"}    # its test_ functions take arguments that its own run() supplies


def script_tests():
    out = []
    for path in sorted(glob.glob(os.path.join(HERE, "test_*.py"))):
        with open(path, encoding="utf-8") as f:
            if os.path.basename(path) in ARGS or not re.search(r"^def test_", f.read(), re.M):
                out.append(os.path.basename(path))
    return out


collect_ignore = script_tests()
