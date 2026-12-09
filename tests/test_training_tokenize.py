"""chat_tokenize: the assistant mask covers exactly the assistant's own text + end-of-turn token."""

import os

import pytest

from _training_fakes import TOOLS, FakeChatTokenizer, conversation
from workflowrl.training.chat_tokenize import (IGNORE_INDEX, TemplateNotPrefixStable, normalize_messages,
                                               split_into_pieces, tokenize_conversation)


def trained_text(tok, tc):
    """The text of each maximal run of masked tokens."""
    runs, cur = [], []
    for t, m in zip(tc.input_ids, tc.assistant_mask):
        if m:
            cur.append(t)
        elif cur:
            runs.append(tok.decode(cur))
            cur = []
    if cur:
        runs.append(tok.decode(cur))
    return runs


def test_mask_covers_exactly_the_assistant_turns():
    tok = FakeChatTokenizer()
    tc = tokenize_conversation(conversation(), TOOLS, tok)
    runs = trained_text(tok, tc)
    assert runs == [
        '<tool_call>\n{"name": "search_tickets", "arguments": {"priority": "high"}}\n</tool_call><|im_end|>',
        ('Reading both.\n<tool_call>\n{"name": "read_ticket", "arguments": {"ticket_id": 1}}\n</tool_call>\n'
         '<tool_call>\n{"name": "read_ticket", "arguments": {bad json}\n</tool_call><|im_end|>'),
        "All done.<|im_end|>",
    ]


def test_tokens_equal_full_rendering_and_nothing_else_is_trained():
    tok = FakeChatTokenizer()
    msgs = conversation()
    tc = tokenize_conversation(msgs, TOOLS, tok)
    full = tok.apply_chat_template(normalize_messages(msgs), tools=TOOLS, tokenize=False)
    assert tok.decode(tc.input_ids) == full
    untrained = tok.decode([t for t, m in zip(tc.input_ids, tc.assistant_mask) if not m])
    # tool results, system prompt, task and the "assistant\n" headers are context, never trained on
    for context in ('{"tickets": [1, 2]}', '{"error": "bad"}', "You are an assistant.", "Email the customers.",
                    "<|im_start|>assistant\n"):
        assert context in untrained
    assert "All done." not in untrained


def test_newline_after_end_of_turn_is_not_trained():
    tok = FakeChatTokenizer()
    tc = tokenize_conversation(conversation(), TOOLS, tok)
    for i, (t, m) in enumerate(zip(tc.input_ids, tc.assistant_mask)):
        if m and t == 2:  # <|im_end|> inside an assistant run
            assert i + 1 == len(tc.input_ids) or tc.assistant_mask[i + 1] == 0


def test_labels_use_ignore_index_outside_the_mask():
    tok = FakeChatTokenizer()
    tc = tokenize_conversation(conversation(), TOOLS, tok)
    assert all((lab == IGNORE_INDEX) == (m == 0) for lab, m in zip(tc.labels, tc.assistant_mask))
    assert tc.n_assistant_tokens == sum(tc.assistant_mask) > 0


def test_arguments_strings_become_dicts_but_invalid_json_stays_text():
    msgs = normalize_messages(conversation())
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == {"priority": "high"}
    assert msgs[4]["tool_calls"][1]["function"]["arguments"] == "{bad json"
    assert "provider_content" not in normalize_messages([{"role": "assistant", "content": None,
                                                          "provider_content": [1]}])[0]


def test_truncation_flag_and_length():
    tok = FakeChatTokenizer()
    full = tokenize_conversation(conversation(), TOOLS, tok)
    cut = tokenize_conversation(conversation(), TOOLS, tok, max_len=50)
    assert not full.truncated and cut.truncated
    assert len(cut.input_ids) == len(cut.assistant_mask) == 50
    assert cut.n_tokens_before_truncation == len(full.input_ids)


def test_template_that_is_not_prefix_stable_raises():
    with pytest.raises(TemplateNotPrefixStable):
        split_into_pieces(conversation(), TOOLS, FakeChatTokenizer(break_prefix=True))


def test_conversation_ending_with_tool_message():
    tok = FakeChatTokenizer()
    msgs = conversation()[:4]  # ends with a tool result (e.g. max_steps hit)
    tc = tokenize_conversation(msgs, TOOLS, tok)
    assert trained_text(tok, tc) == [
        '<tool_call>\n{"name": "search_tickets", "arguments": {"priority": "high"}}\n</tool_call><|im_end|>']


@pytest.mark.skipif(not os.environ.get("WORKFLOWRL_TEST_TOKENIZER"),
                    reason="set WORKFLOWRL_TEST_TOKENIZER=<HF id or folder> to test a real chat template")
def test_real_tokenizer_template_is_prefix_stable():
    transformers = pytest.importorskip("transformers")
    tok = transformers.AutoTokenizer.from_pretrained(os.environ["WORKFLOWRL_TEST_TOKENIZER"])
    msgs = conversation()
    tc = tokenize_conversation(msgs, TOOLS, tok)
    runs = trained_text(tok, tc)
    assert len(runs) == 3 and all(r.endswith(tok.eos_token) for r in runs)
    assert "search_tickets" in runs[0] and runs[2].startswith("All done.")
