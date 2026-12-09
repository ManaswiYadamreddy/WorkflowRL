"""Test doubles for the training tests (no downloads, no GPU).

FakeChatTokenizer renders conversations like Qwen's ChatML template (same structure as the real
Qwen3-4B-Instruct-2507 template: tools block in the system turn, <tool_call> JSON in assistant turns,
consecutive tool results grouped in one "user" turn with <tool_response> tags) and tokenizes
character by character, with the special tokens as single ids.
"""

import json

SPECIAL = ["<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]


class FakeChatTokenizer:
    eos_token = "<|im_end|>"
    pad_token = "<|endoftext|>"

    def __init__(self, break_prefix: bool = False):
        self.break_prefix = break_prefix  # simulate a template that rewrites earlier text

    # --- template ---
    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        out = []
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else None
        header = "<|im_start|>system\n"
        if self.break_prefix:
            header += f"[{len(messages)} messages]\n"
        if tools:
            out.append(header + (system + "\n\n" if system else "") + "# Tools\n<tools>"
                       + "".join("\n" + json.dumps(t) for t in tools) + "\n</tools><|im_end|>\n")
        elif system is not None:
            out.append(header + system + "<|im_end|>\n")
        for i, m in enumerate(messages):
            content = m.get("content") if isinstance(m.get("content"), str) else ""
            role = m["role"]
            if role == "user" or (role == "system" and i > 0):
                out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            elif role == "assistant":
                s = "<|im_start|>assistant\n" + content
                for j, call in enumerate(m.get("tool_calls") or []):
                    fn = call.get("function", call)
                    if (j == 0 and content) or j > 0:
                        s += "\n"
                    args = fn["arguments"]
                    args = args if isinstance(args, str) else json.dumps(args)
                    s += '<tool_call>\n{"name": "' + fn["name"] + '", "arguments": ' + args + "}\n</tool_call>"
                out.append(s + "<|im_end|>\n")
            elif role == "tool":
                if i == 0 or messages[i - 1]["role"] != "tool":
                    out.append("<|im_start|>user")
                out.append("\n<tool_response>\n" + content + "\n</tool_response>")
                if i == len(messages) - 1 or messages[i + 1]["role"] != "tool":
                    out.append("<|im_end|>\n")
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n")
        return "".join(out)

    # --- tokenization: special tokens -> 1..6, every other character -> 1000 + ord(c) ---
    def __call__(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            for k, tok in enumerate(SPECIAL):
                if text.startswith(tok, i):
                    ids.append(k + 1)
                    i += len(tok)
                    break
            else:
                ids.append(1000 + ord(text[i]))
                i += 1
        return {"input_ids": ids}

    def decode(self, ids):
        return "".join(SPECIAL[t - 1] if t <= len(SPECIAL) else chr(t - 1000) for t in ids)


TOOLS = [{"type": "function", "function": {"name": "search_tickets", "description": "Search.",
                                           "parameters": {"type": "object", "properties": {}}}}]


def conversation() -> list[dict]:
    """system, user, assistant(tool call), tool, assistant(2 tool calls), tool, tool, assistant(text)."""
    return [
        {"role": "system", "content": "You are an assistant."},
        {"role": "user", "content": "Email the customers."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "search_tickets", "arguments": '{"priority": "high"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"tickets": [1, 2]}'},
        {"role": "assistant", "content": "Reading both.", "tool_calls": [
            {"id": "c2", "type": "function", "function": {"name": "read_ticket", "arguments": '{"ticket_id": 1}'}},
            {"id": "c3", "type": "function", "function": {"name": "read_ticket", "arguments": "{bad json"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": '{"id": 1}'},
        {"role": "tool", "tool_call_id": "c3", "content": '{"error": "bad"}'},
        {"role": "assistant", "content": "All done."},
    ]
