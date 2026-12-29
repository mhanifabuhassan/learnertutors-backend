"""Offline end-to-end contract. Real FastAPI, registry, Chroma and worker pools."""
from concurrent.futures import ThreadPoolExecutor
import os

import pytest

from app import tenants, config
from app.common import temp_files
from app.ingestion import index_jobs
from app.tools import illustrations
from helpers import chat_body
from support.jobs import JOBS, wait_done, status

CONFIG = "/api/v1/admin/config"
DOC = "/api/v1/documents/42"
CHAT = "/api/v1/chat"
KEY = "X-RAG-API-Key"


def register(tmp_path, name):
    path = tmp_path / (name + ".key")
    tenants.manage("create", name, path)
    key = path.read_text().strip()
    assert key.encode() not in tenants.REGISTRY.read_bytes()
    site, = tenants.sites(key)
    return site, {KEY: key}


def test_two_sites(client, tmp_path, stub_generation):
    a, ha = register(tmp_path, "staging")
    b, hb = register(tmp_path, "odl")
    assert ha != hb
    with pytest.raises(ValueError):
        register(tmp_path, "../staging")
    assert client.get(CONFIG, headers=[(KEY, ha[KEY]), (KEY, hb[KEY])]).status_code == 401

    def sync(site, auth):
        secret = "synthetic-key-" + site.name * 10
        response = client.post(CONFIG, headers=auth, json={
            "llm_provider": "openai", "llm_model": site.name,
            "openai_api_key": secret, "embedding_provider": "openai",
            "embedding_reuse_chat_api_key": True})
        assert response.status_code == 200
        assert secret not in (site.root / "runtime_config.json").read_text()
        assert secret not in response.text
        with tenants.bind(site):
            assert config.reload_settings().openai_api_key == secret
            return config.encrypt_provider_secret(secret)

    cipher = sync(a, ha)
    sync(b, hb)
    with tenants.bind(b), pytest.raises(RuntimeError):
        config.decrypt_provider_secret(cipher)
    assert client.get(CONFIG, headers={**hb, "X-Tenant-ID": "staging"}).json()["llm_model"] == "odl"
    assert client.get(CONFIG, headers=ha).json()["llm_model"] == "staging"

    def upload(auth, code):
        return client.post(JOBS, headers=auth,
            data={"course_id": "7", "owner_id": "10", "document_id": "42", "visibility": "course"},
            files={"file": (code + ".txt", f"The winter observatory dispatch code is {code}.".encode(), "text/plain")})

    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(upload, auth, code) for auth, code in [(ha, "LARCH4829"), (hb, "OPAL7163")]]
        ra, rb = [f.result() for f in futures]
    assert ra.status_code == rb.status_code == 202
    ja, jb = [r.json()["job_id"] for r in (ra, rb)]
    assert ja != jb
    for auth, own, other in [(ha, ja, jb), (hb, jb, ja)]:
        assert wait_done(client, auth, own, 7)["status"] == "ready"
        assert status(client, auth, other, 7).status_code == 404
        assert status(client, auth, own, 8).status_code == 404
        assert client.get("/ready", headers=auth).json()["indexed_chunks"] == 1
    assert "indexed_chunks" not in client.get("/ready").json()

    def ask(auth, course=7):
        body = chat_body("What is the winter observatory dispatch code?", course_id=course)
        body["tenant_id"] = "staging"
        r = client.post(CHAT, json=body, headers=auth)
        assert r.status_code == 200
        return r.json()

    with ThreadPoolExecutor(2) as pool:
        answers = list(pool.map(ask, [ha, hb] * 3))
    for i, answer in enumerate(answers):
        own, other = ("LARCH4829", "OPAL7163")[::1 if i % 2 == 0 else -1]
        assert own in answer["retrieved_contexts"][0] and other not in str(answer)
        citation, = answer["sources"]
        assert citation["document_id"] == "42" and citation["filename"] == own + ".txt"
        assert citation["markers"] == ["S1"]
    assert not ask(ha, 8)["sources"]
    assert (a.root / "chroma").is_dir() and (b.root / "chroma").is_dir()
    assert (a.root / "index_jobs" / (ja + ".json")).exists()
    assert not (b.root / "index_jobs" / (ja + ".json")).exists()

    with tenants.bind(a):
        image = illustrations._store_image(b"tenant-a")
        pdf = temp_files.store(b"pdf-a", course_id=7, user_id=10, filename="a", ttl_seconds=300)
    url = f"/api/v1/generated-files/{pdf.file_id}?course_id=7&user_id=10"
    assert client.get(url, headers=ha).content == b"pdf-a"
    assert client.get(url, headers=hb).status_code == 404
    assert client.get(image, headers=hb).status_code in (403, 404)
    assert client.get(image, headers=ha).content == b"tenant-a"

    for site in (a, b):
        job = site.root / "index_jobs" / ((ja if site == a else jb) + ".json")
        os.utime(job, (1, 1))
    with tenants.bind(a):
        assert index_jobs.cleanup_expired() == 1
    assert status(client, hb, jb, 7).status_code == 200
    assert status(client, ha, ja, 7).status_code == 404

    assert client.patch(DOC + "/retrieval?course_id=7", headers=ha, json={"enabled": False}).status_code == 200
    assert not ask(ha)["sources"]
    assert ask(hb)["sources"][0]["filename"] == "OPAL7163.txt"
    assert client.delete(DOC + "?course_id=7", headers=ha).status_code == 200
    assert client.get("/ready", headers=ha).json()["indexed_chunks"] == 0
    assert client.patch(DOC + "/retrieval?course_id=7", headers=ha, json={"enabled": False}).status_code == 404
    client.delete(DOC + "?course_id=7", headers={**ha, "X-Tenant-ID": "odl"})
    assert ask(hb)["sources"][0]["filename"] == "OPAL7163.txt"
    assert client.delete(DOC + "?course_id=7", headers=hb).status_code == 200
    assert not ask(hb)["sources"]


def test_request_limit_is_per_site(client, tmp_path, monkeypatch):
    import threading
    from app.api import admin

    a, first = register(tmp_path, "limited")
    _, second = register(tmp_path, "other")
    tenants.manage("limits", a.name, limit=1)
    entered, release = threading.Event(), threading.Event()
    original = admin._key_status

    def wait(settings):
        if tenants.current().name == a.name:
            entered.set()
            assert release.wait(10)
        return original(settings)

    monkeypatch.setattr(admin, "_key_status", wait)
    with ThreadPoolExecutor(1) as pool:
        request = pool.submit(client.get, CONFIG, headers=first)
        try:
            assert entered.wait(5)
            assert client.get(CONFIG, headers=first).status_code == 429
            assert client.get(CONFIG, headers=second).status_code == 200
        finally:
            release.set()
        assert request.result().status_code == 200


def test_cli_and_production_policy(client, tmp_path, monkeypatch, capsys):
    import sys
    from app.common import pending_actions

    path = tmp_path / "new-site.key"
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setattr(sys, "argv", ["tenants", "create", "new-site", "--out", str(path)])
    tenants.main()
    key = path.read_text().strip()
    assert key not in capsys.readouterr().out
    auth = {KEY: key}
    site, = tenants.sites(key)
    with tenants.bind(site):
        signed, _ = pending_actions.issue("notes", course_id=7, user_id=10, question="topic", tool_id="notes")
    with pytest.raises(pending_actions.PendingActionError):
        pending_actions.verify(signed, "notes", course_id=7, user_id=10)
    assert client.post(CONFIG, headers=auth, json={"llm_provider": "ollama", "llm_model": "local"}).status_code == 422
    assert client.post(CONFIG, headers=auth, json={"llm_provider": "openai", "llm_model": "test"}).status_code == 200
    assert client.post(CHAT, headers=auth, json=chat_body("test", provider="gemini")).status_code == 422
    with pytest.raises(FileExistsError):
        tenants.manage("rotate", site.name, path)
    assert client.get(CONFIG, headers=auth).status_code == 200
    with tenants.bind(site):
        with ThreadPoolExecutor(1) as pool, pytest.raises(LookupError):
            pool.submit(tenants.current).result()


def test_rotation_disable_and_limits(client, tmp_path):
    a, auth = register(tmp_path, "elearn")
    new = tmp_path / "new.key"
    tenants.manage("rotate", a.name, new)
    assert client.get(CONFIG, headers=auth).status_code == 401
    updated = {KEY: new.read_text().strip()}
    assert client.get(CONFIG, headers=updated).status_code == 200
    tenants.manage("limits", a.name, limit=1, queue=1)
    site, = tenants.sites(updated[KEY])
    with tenants.bind(site):
        index_jobs.create("one", 1, "a", "hash", background=True)
        with pytest.raises(index_jobs.JobQueueFull):
            index_jobs.create("two", 1, "b", "hash", background=True)
    tenants.manage("disable", a.name)
    assert client.get(CONFIG, headers=updated).status_code == 401
    tenants.manage("enable", a.name)
    assert client.get(CONFIG, headers=updated).status_code == 200


def test_moodle_sync_docx_and_reopen(client, tmp_path, stub_generation):
    from io import BytesIO
    from docx import Document
    from app.retrieval import vector_store

    sites = [register(tmp_path, name) for name in ("alpha", "beta")]
    codes = ["LARCH-4829-KT", "OPAL-7163-QV"]
    for (site, headers), code in zip(sites, codes):
        doc = Document()
        doc.add_paragraph(f"The winter observatory dispatch code for this course is {code}.")
        output = BytesIO()
        doc.save(output)
        result = client.post("/api/v1/documents/index", headers=headers,
                             files={"file": ("winter.docx", output.getvalue())},
                             data={"course_id": "7", "document_id": "42", "owner_id": "10",
                                   "visibility": "course"})
        assert result.status_code == 201
        with tenants.bind(site):
            vector_store.reset_vector_store_cache()
            config.reload_settings()
    for i, (_, headers) in enumerate(sites):
        response = client.post(CHAT, headers=headers,
                               json=chat_body("What is the winter observatory dispatch code?", course_id=7))
        assert response.status_code == 200
        body = response.json()
        assert codes[i] in body["sources"][0]["excerpt"]
        assert codes[1-i] not in response.text
        assert client.delete(DOC + "?course_id=7", headers=headers).status_code == 200
