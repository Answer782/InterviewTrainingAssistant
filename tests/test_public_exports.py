"""Exercise every advertised name from a clean portable build source stage."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

from maintenance.build_portable import _stage_sources

PHONE_EXPORT_AUDIT = r"""
from interview_assistant import mobile, web
from interview_assistant.application import session_host
from interview_assistant.web import role_tokens, session_phone_server

assert not web.__all__
assert not hasattr(web, 'MobileWebServer')
assert not hasattr(web, 'DualPhoneWebServer')
assert not hasattr(mobile, 'MobileGatewayState')
assert not hasattr(mobile, 'ChildRuntimeBridge')
assert set(mobile.__all__) == set(mobile._EXPORTS)
namespace = {}
exec('from interview_assistant.mobile import *', namespace)
assert set(namespace) - {'__builtins__'} == set(mobile.__all__)
assert all(getattr(mobile, name) is namespace[name] for name in mobile.__all__)
assert mobile.RoleTokenSet is session_phone_server.RoleTokenSet is role_tokens.RoleTokenSet
assert session_host.SessionPhoneServer is session_phone_server.SessionPhoneServer
assert session_host.load_or_create_role_tokens is role_tokens.load_or_create_role_tokens
assert not {
    'interview_assistant.web.mobile_server',
    'interview_assistant.web.dual_phone_server',
    'interview_assistant.mobile.gateway',
    'interview_assistant.mobile.child_bridge',
    'interview_assistant.mobile.reading_transport',
} & sys.modules.keys()
"""

SWEEP = r"""
import importlib
import json
import sys
from pathlib import Path

src = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(src))
packages, advertised, named = 0, 0, 0
for initializer in sorted((src / 'interview_assistant').rglob('__init__.py')):
    name = '.'.join(initializer.parent.relative_to(src).parts)
    module = importlib.import_module(name)
    assert Path(module.__file__).resolve() == initializer, name
    public = list(getattr(module, '__all__', ()))
    declared = set(public) | set(getattr(module, '_EXPORTS', ()))
    resolved = {alias: getattr(module, alias) for alias in sorted(declared)}
    namespace = {}
    if hasattr(module, '__all__'):
        exec(f'from {name} import *', namespace)
        assert set(namespace) - {'__builtins__'} == set(public), name
        assert all(namespace[alias] is resolved[alias] for alias in public), name
    advertised += len(public)
    named += len(declared)
    packages += 1

for name, module in tuple(sys.modules.items()):
    if name == 'interview_assistant' or name.startswith('interview_assistant.'):
        file = getattr(module, '__file__', None)
        assert file and Path(file).resolve().is_relative_to(src), name

application = importlib.import_module('interview_assistant.application')
assert 'AppController' not in dir(application)
assert not hasattr(application, 'AppController')
knowledge = importlib.import_module('interview_assistant.knowledge')
library = importlib.import_module('interview_assistant.knowledge.answer_library')
assert knowledge.LocalAnswerDecision is library.LocalAnswerDecision
""" + PHONE_EXPORT_AUDIT + r"""
print(json.dumps({'packages': packages, 'star_names': advertised, 'declared_names': named}))
"""


def test_source_phone_exports_resolve_without_retired_gateway():
    source = Path(__file__).resolve().parents[1] / "src"
    setup = r"""
import sys
sys.path.insert(0, sys.argv[1])

def audit(event, _args):
    if event in {'sqlite3.connect', 'socket.connect', 'socket.bind'}:
        raise RuntimeError('import attempted I/O: ' + event)

sys.addaudithook(audit)
"""
    result = subprocess.run([sys.executable, "-B", "-c", setup + PHONE_EXPORT_AUDIT, str(source)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_staged_package_exports_resolve(tmp_path):
    stage = tmp_path / "staged-source"
    _stage_sources(stage)
    config = stage / "config"
    config.mkdir()
    shutil.copyfile(stage / "project_registry.json", config / "project_registry.json")
    result = subprocess.run([sys.executable, "-B", "-c", SWEEP, str(stage / "src")],
                            capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["packages"] > 1
    assert report["declared_names"] >= report["star_names"] > 0
