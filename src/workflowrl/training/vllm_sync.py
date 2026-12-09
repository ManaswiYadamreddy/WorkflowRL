"""Keep the vLLM server's policy in sync with the trainer: hot-load each new LoRA adapter.

GRPO needs rollouts from the CURRENT policy. vLLM serves the frozen base model; a LoRA adapter can be
added or removed while the server runs, if it was started with

    VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve <base model> --enable-lora --max-lora-rank 16 ...

(the env var unlocks the two endpoints below; vLLM's docs warn it is meant for trusted, private
servers only, which a job on an SCC compute node bound to localhost is). Endpoints (vLLM docs, "LoRA
Adapters" -> "Dynamically serving LoRA Adapters"):

    POST /v1/load_lora_adapter    {"lora_name": "<name>", "lora_path": "<folder with adapter_config.json>"}
    POST /v1/unload_lora_adapter  {"lora_name": "<name>"}

A loaded adapter is used by sending its NAME as the `model` of a chat-completions request; the harness's
OpenAICompatPolicy already sends `model=...`, so rollouts just use model=<current adapter name>.

Why a NEW name every iteration (wrl-it00001, wrl-it00002, ...) instead of reloading under one name:
vLLM caches by adapter name (loaded weights, prefix-cache entries). A new name can never be served with
stale weights from the previous step; we unload the old one afterwards so memory does not grow.
The trainer and vLLM must see the same filesystem (same node), because vLLM reads the adapter from disk.

Plain urllib (no extra dependency). Tests inject a fake `post`/`get` to check the requests.
"""

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable


class VLLMError(RuntimeError):
    pass


def _http_post(url: str, payload: dict, timeout: float) -> tuple[int, str]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


def _http_get(url: str, timeout: float) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


def adapter_name(run_tag: str, iteration: int) -> str:
    """The name the adapter of `iteration` is served under, e.g. 'grpo_full-it00012'."""
    return f"{run_tag}-it{iteration:05d}"


class VLLMLoraClient:
    """server_url: the server root, e.g. http://localhost:8123 (NOT .../v1)."""

    def __init__(self, server_url: str, timeout: float = 300.0,
                 post: Callable[[str, dict, float], tuple[int, str]] | None = None,
                 get: Callable[[str, float], tuple[int, str]] | None = None):
        self.server_url = server_url.rstrip("/")
        if self.server_url.endswith("/v1"):
            self.server_url = self.server_url[: -len("/v1")]
        self.timeout = timeout
        self._post = post or _http_post
        self._get = get or _http_get

    @property
    def openai_base_url(self) -> str:
        """What the harness's OpenAICompatPolicy needs as base_url."""
        return self.server_url + "/v1"

    def healthy(self) -> bool:
        try:
            status, _ = self._get(self.server_url + "/health", 10.0)
        except OSError:
            return False
        return status == 200

    def wait_until_healthy(self, max_seconds: float = 1800, poll: float = 10.0) -> None:
        deadline = time.time() + max_seconds
        while time.time() < deadline:
            if self.healthy():
                return
            time.sleep(poll)
        raise VLLMError(f"vLLM at {self.server_url} not healthy after {max_seconds:.0f}s")

    def served_models(self) -> list[str]:
        status, body = self._get(self.server_url + "/v1/models", 30.0)
        if status != 200:
            raise VLLMError(f"GET /v1/models -> {status}: {body[:300]}")
        return [m["id"] for m in json.loads(body).get("data", [])]

    def load(self, name: str, path: str) -> None:
        status, body = self._post(self.server_url + "/v1/load_lora_adapter",
                                  {"lora_name": name, "lora_path": str(path)}, self.timeout)
        if status != 200:
            raise VLLMError(f"load_lora_adapter({name!r}, {path}) -> HTTP {status}: {body[:500]}")

    def unload(self, name: str) -> None:
        status, body = self._post(self.server_url + "/v1/unload_lora_adapter", {"lora_name": name}, self.timeout)
        if status != 200:
            raise VLLMError(f"unload_lora_adapter({name!r}) -> HTTP {status}: {body[:500]}")

    def swap(self, new_name: str, new_path: str, old_name: str | None) -> None:
        """Load the new adapter first, then unload the old one (so a model is always being served).
        A failed unload is only a warning: it costs a little memory, not correctness."""
        self.load(new_name, new_path)
        if old_name and old_name != new_name:
            try:
                self.unload(old_name)
            except VLLMError as e:
                print(f"WARNING: could not unload {old_name}: {e}")

    def ensure_loaded(self, name: str, path: str) -> None:
        """Load `name` unless the server already serves it (used after a resume: the server is new)."""
        if name not in self.served_models():
            self.load(name, path)
