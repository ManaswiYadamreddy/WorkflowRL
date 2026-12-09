"""Tests for primitives, specs, instruction rendering and the task generator.

Most tests use dummy `exclude` functions; the Tier B section tests the real heldout.is_held_out.
"""

import re
from collections import Counter

import pytest

from workflowrl.tasks import primitives as P
from workflowrl.tasks.generator import choose_combinations, generate_tasks, load_tasks, save_tasks
from workflowrl.tasks.render import ACTION_PHRASES, CONSTRAINT_PHRASES, FILTER_PHRASES, day_text
from workflowrl.tasks.spec import TaskSpec
from workflowrl.world.seed import build_world

NEVER = lambda combo: False  # noqa: E731  (dummy exclude: nothing is held out)


@pytest.fixture(scope="module")
def world_db(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("w") / "world.db", seed=1)


def gen(world_db, n=60, combos=None, seed=0, exclude=NEVER):
    return generate_tasks(world_db, n, combos or P.all_combinations(), seed, exclude)


# ---------- primitives and combinations ----------

def test_thirteen_primitives():
    assert len(P.ALL_PRIMITIVES) == len(set(P.ALL_PRIMITIVES)) == 13


def test_all_combinations_are_valid_and_counted():
    combos = P.all_combinations()
    assert len(combos) == 1020
    assert len(set(combos)) == len(combos)
    for c in combos:
        kinds = Counter(P.kind_of(n) for n in c)
        assert 1 <= kinds["filter"] <= 2 and 1 <= kinds["action"] <= 2 and kinds["constraint"] <= 2
        if "no_clash" in c or "only_account_manager" in c:
            assert "book_meeting" in c


def test_invalid_combinations_are_rejected():
    assert not P.is_valid_combination({"send_email"})  # no filter
    assert not P.is_valid_combination({"tier"})  # no action
    assert not P.is_valid_combination({"tier", "age", "status", "send_email"})  # 3 filters
    assert not P.is_valid_combination({"tier", "send_email", "no_clash"})  # no_clash without a meeting
    assert not P.is_valid_combination({"tier", "add_note", "only_account_manager"})
    assert not P.is_valid_combination({"tier", "send_email", "teleport"})  # unknown name
    assert P.is_valid_combination({"tier", "book_meeting", "no_clash", "only_account_manager"})


# ---------- specs ----------

def test_spec_json_round_trip(world_db, tmp_path):
    tasks = gen(world_db, n=30)
    for t in tasks:
        assert TaskSpec.from_dict(t.to_dict()) == t
    save_tasks(tasks, tmp_path / "tasks.jsonl")
    assert load_tasks(tmp_path / "tasks.jsonl") == tasks


def test_spec_combo_and_difficulty(world_db):
    for t in gen(world_db, n=30):
        assert P.is_valid_combination(t.combo)
        assert t.difficulty == len(t.combo)


# ---------- generator ----------

def test_same_seed_same_tasks_different_seed_differs(world_db):
    a, b, c = gen(world_db, seed=0), gen(world_db, seed=0), gen(world_db, seed=1)
    assert [t.to_dict() for t in a] == [t.to_dict() for t in b]
    assert [t.instruction for t in a] != [t.instruction for t in c]


def test_exactly_n_tasks_spread_evenly(world_db):
    combos = choose_combinations(P.all_combinations(), 0.01, seed=0)  # 10 combos
    tasks = gen(world_db, n=47, combos=combos)
    assert len(tasks) == 47
    counts = Counter(t.combo for t in tasks)
    assert set(counts) == set(combos)  # every requested combo is used, no others
    assert max(counts.values()) - min(counts.values()) <= 1  # 4 or 5 each


def test_excluded_combos_never_emitted_and_raise(world_db):
    banned = P.all_combinations()[0]
    exclude = lambda combo: combo == banned  # noqa: E731
    allowed = [c for c in P.all_combinations() if not exclude(c)]
    tasks = gen(world_db, n=2000, combos=allowed, exclude=exclude)
    assert all(t.combo != banned for t in tasks)
    with pytest.raises(ValueError, match="excluded"):
        gen(world_db, n=5, combos=[banned, allowed[0]], exclude=exclude)


def test_invalid_combo_raises(world_db):
    with pytest.raises(ValueError, match="Invalid"):
        gen(world_db, n=5, combos=[frozenset({"tier", "send_email", "no_clash"})])


def test_fraction_subsets_are_nested_and_deterministic():
    allowed = P.all_combinations()
    small, medium, full = (choose_combinations(allowed, f, seed=3) for f in (0.1, 0.5, 1.0))
    assert (len(small), len(medium), len(full)) == (102, 510, 1020)
    assert set(small) < set(medium) < set(full) == set(allowed)
    assert choose_combinations(allowed, 0.1, seed=3) == small
    assert choose_combinations(allowed, 0.1, seed=4) != small


def test_value_rules(world_db):
    for t in gen(world_db, n=1020):  # one task per combo
        status = t.params("status")
        update = t.params("update_status")
        if status and update:
            assert update["status"] != status["value"]
        meeting = t.params("book_meeting")
        if meeting:
            assert (meeting["staff_name"] is None) == ("only_account_manager" in t.combo)
            assert "2026-03-03" <= meeting["date"] <= "2026-03-09"  # working days in the next week
        if limit := t.params("at_most_n"):
            assert 2 <= limit["n"] <= 5 and limit["unit"] == P.target_unit(t.combo)


def test_generator_does_not_change_the_world(world_db):
    before = world_db.read_bytes()
    gen(world_db, n=50)
    assert world_db.read_bytes() == before


# ---------- Tier B held-out split ----------

def test_heldout_pairs_use_real_primitives_and_each_pair_can_occur():
    from workflowrl.tasks.heldout import HELD_OUT_PAIRS

    combos = P.all_combinations()
    for a, b in HELD_OUT_PAIRS:
        assert a in P.ALL_PRIMITIVES and b in P.ALL_PRIMITIVES
        assert any(a in c and b in c for c in combos)  # otherwise Tier B would have no tasks for this pair


def test_is_held_out_examples():
    from workflowrl.tasks.heldout import is_held_out

    assert is_held_out(frozenset({"tier", "add_note"}))
    assert is_held_out(frozenset({"priority", "age", "book_meeting", "no_clash"}))
    assert not is_held_out(frozenset({"tier", "send_email"}))  # tier alone is fine
    assert not is_held_out(frozenset({"status", "add_note"}))  # add_note alone is fine


def test_every_primitive_still_appears_in_training():
    """Tier B tests NEW PAIRINGS of known primitives, so each primitive must still be trained on."""
    from workflowrl.tasks.heldout import is_held_out

    train = [c for c in P.all_combinations() if not is_held_out(c)]
    seen = Counter(n for c in train for n in c)
    assert set(seen) == set(P.ALL_PRIMITIVES)
    assert 0.6 < len(train) / len(P.all_combinations()) < 0.75  # about two-thirds kept for training


def test_generator_never_emits_held_out_pairs_for_training(world_db):
    from workflowrl.tasks.heldout import HELD_OUT_PAIRS, is_held_out

    train_combos = [c for c in P.all_combinations() if not is_held_out(c)]
    tasks = gen(world_db, n=1500, combos=train_combos, exclude=is_held_out)
    for t in tasks:
        assert not any(a in t.combo and b in t.combo for a, b in HELD_OUT_PAIRS)
    with pytest.raises(ValueError):  # asking for a held-out combination is refused
        gen(world_db, n=10, combos=[frozenset({"tier", "add_note"})], exclude=is_held_out)


# ---------- instructions ----------

def test_every_primitive_has_at_least_three_phrasings():
    for name in P.FILTERS:
        assert len(FILTER_PHRASES[name]) >= 3, name
    for name in P.ACTIONS:
        for slot, phrasings in ACTION_PHRASES[name].items():
            assert len(phrasings) >= 3, (name, slot)
    for name in P.CONSTRAINTS:
        variants = CONSTRAINT_PHRASES[name]
        for phrasings in variants.values() if isinstance(variants, dict) else [variants]:
            assert len(phrasings) >= 3, name


def test_instruction_mentions_key_values(world_db):
    for t in gen(world_db, n=1020):
        text = t.instruction
        for p in t.filters + t.actions + t.constraints:
            v = p["params"]
            if p["name"] in ("priority", "status", "tier"):
                assert v["value"] in text
            elif p["name"] == "age":
                assert f"{v['days']} days" in text or f"{v['days']} or more days" in text
            elif p["name"] == "account_manager":
                assert v["name"] in text
            elif p["name"] == "book_meeting":
                assert day_text(v["date"]) in text and "30-minute" in text
                assert "09:00" in text and "17:00" in text
                if v["staff_name"]:
                    assert v["staff_name"] in text
                else:
                    assert "account manager" in text
            elif p["name"] == "update_status":
                assert v["status"] in text
            elif p["name"] == "add_note":
                assert f'"{v["text"]}"' in text
            elif p["name"] == "at_most_n":
                assert str(v["n"]) in text
            elif p["name"] == "skip_contacted":
                assert "7 days" in text


def test_no_internal_ids_in_instructions(world_db):
    for t in gen(world_db, n=500):
        assert not re.search(r"\bid\b|_id|#\d", t.instruction, re.IGNORECASE)
        assert "2026-03" not in t.instruction  # dates are written as words, not ISO
        assert "None" not in t.instruction and "{" not in t.instruction
