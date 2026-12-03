"""Deterministic concurrency checks with synthetic documents, not model benchmarks."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest
from fastapi.testclient import TestClient

from evidenceforge.api import create_app
from evidenceforge.generation import GenerationResult
from evidenceforge.models import Document
from evidenceforge.retrieval import SearchService
from evidenceforge.storage import CorpusStore


class PausedGenerator:
    def __init__(self):
        self.entered = Event()
        self.resume = Event()

    def generate(self, query, sources, namespace):
        self.entered.set()
        if not self.resume.wait(30):
            raise TimeoutError("test did not release the generator")
        return GenerationResult(answer=sources[0].snippet, status="grounded_extract")


@pytest.mark.parametrize("change", ["role", "tenant", "deletion"])
@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("warm", [False, True])
def test_revocation_during_generation_withholds_stale_content(
    monkeypatch, tmp_path, durable, warm, change
):
    monkeypatch.setenv("EVIDENCEFORGE_API_KEYS", "reader=team:reader,manager=team:manager")
    monkeypatch.delenv("EVIDENCEFORGE_IMPORT_ROOT", raising=False)
    monkeypatch.setenv("EVIDENCEFORGE_REQUESTS_PER_MINUTE", "120")
    # Synthetic marker must never escape in a stale response after revocation.
    document = Document(
        "one", "Fixture", "quartz confidential-marker-739", "team", frozenset({"reader", "manager"})
    )
    path = tmp_path / "shared.sqlite3"
    generator = PausedGenerator()
    service = SearchService(
        [document], generator=generator, store=CorpusStore(path) if durable else None
    )
    with TestClient(create_app(service)) as client:
        reader = {"x-api-key": "reader"}
        request = {"query": "quartz", "mode": "bm25"}
        if warm:
            assert client.post("/query", json=request, headers=reader).json()["citations"]
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                client.post, "/query", json={**request, "generate": True}, headers=reader
            )
            try:
                assert generator.entered.wait(5), "generation did not start"
                documents = {
                    "role": [replace(document, allowed_roles=frozenset({"manager"}))],
                    "tenant": [replace(document, tenant_id="other")],
                    "deletion": [],
                }[change]
                if durable:
                    payload = [
                        {
                            "doc_id": d.doc_id,
                            "title": d.title,
                            "text": d.text,
                            "tenant_id": d.tenant_id,
                            "allowed_roles": list(d.allowed_roles),
                        }
                        for d in documents
                    ]
                    subprocess.run(
                        [
                            sys.executable,
                            "-c",
                            "import json,sys; from pathlib import Path; "
                            "from evidenceforge.storage import CorpusStore; "
                            "from evidenceforge.models import Document; "
                            "CorpusStore(Path(sys.argv[1])).replace([Document(**d) for d in json.loads(sys.argv[2])])",
                            str(path),
                            json.dumps(payload),
                        ],
                        check=True,
                        timeout=15,
                        capture_output=True,
                    )
                else:
                    service.replace_corpus(documents)
            finally:
                generator.resume.set()
            response = future.result(timeout=10)
        assert response.status_code == 409
        assert "confidential-marker-739" not in response.text
        denied = client.post("/query", json=request, headers=reader)
        assert denied.status_code == 200
        assert denied.json()["status"] == "no_evidence"
        assert denied.json()["citations"] == []
        allowed = client.post("/query", json=request, headers={"x-api-key": "manager"})
        assert allowed.status_code == 200
        if change == "role":
            assert allowed.json()["citations"][0]["doc_id"] == "one"
        else:
            assert allowed.json()["citations"] == []
            assert allowed.json()["status"] == "no_evidence"
