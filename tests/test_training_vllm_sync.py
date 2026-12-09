"""vllm_sync: the exact HTTP requests sent to vLLM's runtime LoRA endpoints (fake HTTP, no server)."""

import json

import pytest

from workflowrl.training.vllm_sync import VLLMError, VLLMLoraClient


class FakeHTTP:
    def __init__(self, models=(), fail_unload=False, status=200):
        self.calls = []
        self.models = list(models)
        self.fail_unload = fail_unload
        self.status = status

    def post(self, url, payload, timeout):
        self.calls.append(("POST", url, payload))
        if url.endswith("/unload_lora_adapter"):
            if self.fail_unload:
                return 404, "not found"
            self.models.remove(payload["lora_name"])
        elif self.status == 200:
            self.models.append(payload["lora_name"])
        return self.status, "ok"

    def get(self, url, timeout):
        self.calls.append(("GET", url, None))
        if url.endswith("/health"):
            return 200, ""
        return 200, json.dumps({"data": [{"id": m} for m in self.models]})


def client(http, url="http://localhost:8123"):
    return VLLMLoraClient(url, post=http.post, get=http.get)


def test_load_request_shape():
    http = FakeHTTP()
    client(http).load("grpo_x-it00001", "/abs/adapters/iter_00001")
    assert http.calls == [("POST", "http://localhost:8123/v1/load_lora_adapter",
                           {"lora_name": "grpo_x-it00001", "lora_path": "/abs/adapters/iter_00001"})]


def test_swap_loads_new_before_unloading_old():
    http = FakeHTTP(models=["base", "a-it00000"])
    client(http).swap("a-it00001", "/p1", "a-it00000")
    assert [c[1].rsplit("/", 1)[1] for c in http.calls] == ["load_lora_adapter", "unload_lora_adapter"]
    assert http.calls[1][2] == {"lora_name": "a-it00000"}
    assert http.models == ["base", "a-it00001"]


def test_failed_unload_is_only_a_warning(capsys):
    http = FakeHTTP(models=["old"], fail_unload=True)
    client(http).swap("new", "/p", "old")
    assert "WARNING" in capsys.readouterr().out


def test_failed_load_raises():
    with pytest.raises(VLLMError, match="HTTP 400"):
        client(FakeHTTP(status=400)).load("x", "/p")


def test_url_normalization_and_openai_base_url():
    c = client(FakeHTTP(), url="http://localhost:9000/v1/")
    assert c.server_url == "http://localhost:9000" and c.openai_base_url == "http://localhost:9000/v1"


def test_ensure_loaded_skips_when_already_served():
    http = FakeHTTP(models=["a-it00003"])
    client(http).ensure_loaded("a-it00003", "/p")
    assert [c[0] for c in http.calls] == ["GET"]
    client(http).ensure_loaded("a-it00004", "/p4")
    assert http.calls[-1][2] == {"lora_name": "a-it00004", "lora_path": "/p4"}
