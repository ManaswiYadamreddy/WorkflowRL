"""Turn one conversation (OpenAI chat format + tool list) into token ids + an "assistant mask".

Used by BOTH training methods:
  - SFT trains the model to imitate the assistant turns of good conversations;
  - GRPO raises/lowers the probability of the assistant turns of the model's own rollouts.
In both cases the loss must count ONLY the tokens the assistant itself produced. Everything else in the
conversation (system prompt, task instruction, TOOL RESULTS) was written by someone else: the model reads
it but should not be trained to write it. (Training on tool results would teach the model to predict
what the database returns, which is not its job, and in RL it would credit/blame the model for text it
did not choose.)

How the mask is computed ("render prefixes")
--------------------------------------------
A chat template (a small Jinja program that ships with the tokenizer) turns messages into one long string,
e.g. for Qwen:

    <|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<tool_call>...

We do not try to parse that string. Instead, for every assistant message number i we render:

    P_i = template(messages[:i],   add_generation_prompt=True)   # everything the model SAW before answering
    F_i = template(messages[:i+1], add_generation_prompt=False)  # ... plus the answer itself

If the template is "prefix-stable", P_i is a prefix of F_i and F_i is a prefix of the full rendering,
and the assistant's text is exactly F_i[len(P_i):]. That is the same split vLLM makes at inference time:
it renders P_i as the prompt and the model generates the rest. We check these prefix properties and raise
TemplateNotPrefixStable if a template breaks them (some "thinking" templates delete old reasoning, for
example), because then the masks would be silently wrong.

The assistant piece F_i[len(P_i):] ends with the end-of-turn token (Qwen: "<|im_end|>") followed by a
newline. The model generates the end-of-turn token (that is how it stops, so we DO train on it), but the
newline after it is added by the template, never generated, so it is not trained on.

Tokenizing piece by piece
-------------------------
The string is cut into pieces [prompt, answer, tool results + next prompt, answer, ...] and each piece is
tokenized separately, then concatenated. This mirrors inference: vLLM tokenizes the prompt, and the
model's answer is a separate run of generated tokens appended to it. (Tokenizing the whole string at once
could merge characters across a piece boundary into one token, and then a token would be half prompt,
half answer.) For Qwen the boundaries fall on special tokens, so both ways give the same ids.

The tokenizer only needs two things, so tests can use a tiny fake one (no downloads):
    tokenizer.apply_chat_template(messages, tools=..., tokenize=False, add_generation_prompt=...) -> str
    tokenizer(text, add_special_tokens=False)["input_ids"] -> list[int]
"""

import json
from dataclasses import dataclass, field

IGNORE_INDEX = -100  # the label value PyTorch's cross-entropy skips (HF convention)


class TemplateNotPrefixStable(ValueError):
    """The chat template does not render conversations as growing prefixes, so masks can't be trusted."""


@dataclass
class TokenizedConversation:
    input_ids: list[int]
    assistant_mask: list[int]  # 1 = a token the assistant generated (trained on), 0 = context
    truncated: bool = False  # cut to max_len
    n_tokens_before_truncation: int = 0
    pieces: list[tuple[str, bool]] = field(default_factory=list)  # (text, trainable), for debugging

    @property
    def labels(self) -> list[int]:
        """Labels for a standard causal-LM loss: the token id where trainable, IGNORE_INDEX elsewhere."""
        return [t if m else IGNORE_INDEX for t, m in zip(self.input_ids, self.assistant_mask)]

    @property
    def n_assistant_tokens(self) -> int:
        return sum(self.assistant_mask)


def normalize_messages(messages: list[dict]) -> list[dict]:
    """Clean copies of the messages, in the shape HF chat templates expect.

    - Only the standard keys are kept (the harness stores extras such as provider_content).
    - content None -> "" (some templates do `'\\n' + message.content`, which fails on None).
    - tool_call arguments: the OpenAI format stores them as a JSON *string*; HF templates expect a *dict*
      (Qwen2.5's template applies `| tojson` to them, which would turn a string into a quoted string).
      Valid JSON objects are parsed to dicts; anything else (the model wrote invalid JSON) stays a string,
      so the text we train on is still what the model wrote.
    """
    out = []
    for m in messages:
        role = m["role"]
        msg: dict = {"role": role, "content": m.get("content") or ""}
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = c.get("function", c)
                args = fn.get("arguments", "")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args) if args.strip() else {}
                        if isinstance(parsed, dict):
                            args = parsed
                    except json.JSONDecodeError:
                        pass
                calls.append({"id": c.get("id", ""), "type": "function",
                              "function": {"name": fn.get("name", ""), "arguments": args}})
            msg["tool_calls"] = calls
        if role == "tool":
            msg["tool_call_id"] = m.get("tool_call_id", "")
            if m.get("name"):
                msg["name"] = m["name"]
        out.append(msg)
    return out


def _render(tokenizer, messages, tools, add_generation_prompt: bool) -> str:
    text = tokenizer.apply_chat_template(messages, tools=tools or None, tokenize=False,
                                         add_generation_prompt=add_generation_prompt)
    if not isinstance(text, str):  # some versions return a list when given a batch; we never do that
        raise TypeError(f"apply_chat_template(tokenize=False) returned {type(text).__name__}, expected str")
    return text


def _end_of_turn(tokenizer) -> str | None:
    """The token that ends an assistant turn. For Qwen-family chat models the tokenizer's eos_token is
    '<|im_end|>', which is also what vLLM stops on."""
    return getattr(tokenizer, "eos_token", None) or None


def split_into_pieces(messages: list[dict], tools: list[dict] | None, tokenizer) -> list[tuple[str, bool]]:
    """The rendered conversation as consecutive (text, trainable) pieces. Joined, they equal the full
    rendering. trainable=True only for the assistant's own text (+ its end-of-turn token)."""
    msgs = normalize_messages(messages)
    full = _render(tokenizer, msgs, tools, add_generation_prompt=False)
    eot = _end_of_turn(tokenizer)
    pieces: list[tuple[str, bool]] = []
    done = 0  # characters of `full` already assigned to pieces

    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        prompt = _render(tokenizer, msgs[:i], tools, add_generation_prompt=True)
        through = _render(tokenizer, msgs[: i + 1], tools, add_generation_prompt=False)
        if not through.startswith(prompt):
            raise TemplateNotPrefixStable(
                f"Assistant message {i}: the text with the answer does not start with the prompt the model saw "
                f"(add_generation_prompt=True). The template rewrites earlier text, so masks would be wrong.")
        if not full.startswith(through):
            raise TemplateNotPrefixStable(
                f"Assistant message {i}: rendering the conversation up to this answer is not a prefix of the "
                f"whole conversation (the template changes earlier turns when later ones are added).")
        if len(prompt) < done:
            raise TemplateNotPrefixStable(f"Assistant message {i}: its prompt overlaps the previous answer.")
        answer = through[len(prompt):]
        # Keep the end-of-turn token in the trainable part; whatever the template adds after it is context.
        trained, tail = answer, ""
        if eot and eot in answer:
            cut = answer.rfind(eot) + len(eot)
            trained, tail = answer[:cut], answer[cut:]
        if prompt[done:]:
            pieces.append((prompt[done:], False))
        if trained:
            pieces.append((trained, True))
        if tail:
            pieces.append((tail, False))
        done = len(through)

    if full[done:]:
        pieces.append((full[done:], False))
    assert "".join(text for text, _ in pieces) == full  # every character is in exactly one piece
    return pieces


def _encode(tokenizer, text: str) -> list[int]:
    # add_special_tokens=False: the template already wrote every special token; the tokenizer must not
    # add another BOS/EOS. (Special tokens that appear IN the text, like <|im_end|>, still map to their ids.)
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"] if isinstance(encoded, dict) or hasattr(encoded, "keys") else encoded
    return list(ids)


def tokenize_conversation(messages: list[dict], tools: list[dict] | None, tokenizer,
                          max_len: int | None = None) -> TokenizedConversation:
    """Token ids + assistant mask for one conversation. If max_len is given and the conversation is longer,
    it is cut to the first max_len tokens and `truncated` is set (the caller decides to skip or keep it)."""
    pieces = split_into_pieces(messages, tools, tokenizer)
    ids: list[int] = []
    mask: list[int] = []
    for text, trainable in pieces:
        piece_ids = _encode(tokenizer, text)
        ids.extend(piece_ids)
        mask.extend([1 if trainable else 0] * len(piece_ids))
    n = len(ids)
    truncated = max_len is not None and n > max_len
    if truncated:
        ids, mask = ids[:max_len], mask[:max_len]
    return TokenizedConversation(input_ids=ids, assistant_mask=mask, truncated=truncated,
                                 n_tokens_before_truncation=n, pieces=pieces)
