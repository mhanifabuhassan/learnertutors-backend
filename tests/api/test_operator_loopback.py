"""Offline test of the adjacent deployment operator. No HTTP or provider traffic."""
from pathlib import Path
from types import SimpleNamespace
import runpy
import json
import pytest


@pytest.mark.parametrize("script", ["lt-local/live.py", "lt-poc.py"])
def test_operator(tmp_path, client, stub_generation, monkeypatch, script, capsys):
    from app import tenants
    import app.api.admin as admin
    helper = Path(__file__).resolve().parents[3] / script
    if not helper.is_file():
        pytest.skip("workspace-only operator")
    m = runpy.run_path(str(helper))["index"].__globals__
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_EMBED_MODEL", m["embed"])
    m["root"] = tenants.STORAGE
    class FixturePath(type(tmp_path)):
        def stat(self, **kwargs):
            if self.suffix == ".key":
                return SimpleNamespace(st_mode=0o600)
            return super().stat(**kwargs)
    m["Path"] = FixturePath
    m["sys"] = SimpleNamespace(stdin=SimpleNamespace(isatty=lambda: True))
    m["input"] = lambda _: "mock-chat"
    m["getpass"] = SimpleNamespace(getpass=lambda prompt: "sk-" + prompt.split()[0]*6)
    if script == "lt-poc.py":
        fake = "sk-" + "simulated"*5 + "1234"
        inputs = iter([fake, "RUN"])
        m["getpass"] = SimpleNamespace(getpass=lambda prompt: next(inputs))
    async def mock_checks(*args):
        return {k: {"status": "pass"} for k in ("llm", "llm_structured", "embedding", "image_generation", "vision")}
    monkeypatch.setattr(admin, "run_configuration_checks", mock_checks)
    for s in m["sites"]:
        tenants.manage("create", s, tmp_path / (s+".key"))
    class Transport:
        def __init__(self, *args, **kwargs):
            pass
        def request(self, method, path, data, headers):
            if path.endswith("/chat"):
                markers = json.loads(Path("synthetic.json").read_text())[1]
                stub_generation.answer = markers[json.loads(data)["tenant_id"] == "staging" and "validation" or "staging"] + " [S1]"
            self.r = client.request(method, path, content=data, headers=headers)
        def getresponse(self):
            return SimpleNamespace(status=self.r.status_code, read=lambda: self.r.content)
        def close(self):
            pass
    m["http"] = SimpleNamespace(client=SimpleNamespace(HTTPConnection=Transport))
    m["index"]()
    m["finish"]()
    if script == "lt-poc.py":
        output = capsys.readouterr()
        assert fake not in output.out + output.err + Path("synthetic.json").read_text()
        assert "********1234" in output.out
