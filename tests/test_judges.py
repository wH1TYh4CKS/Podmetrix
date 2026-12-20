"""Engine selection — a trial run must be attributable to the model that made it."""

from typing import Any, cast

import pytest

from benchmark.judges import DEFAULT_MODELS, LOCAL_KINDS, build_judge, judge_label


def test_every_local_kind_has_a_model_name_for_the_manifest():
    # llama.cpp ignores the model field, so nothing fails loudly when the name
    # is missing — the run just becomes unattributable months later.
    for kind in LOCAL_KINDS:
        assert DEFAULT_MODELS.get(kind)


def test_deepseek_resolves_to_the_local_endpoint_with_pinned_sampling():
    judge = cast(Any, build_judge("deepseek", base_url="http://127.0.0.1:8000/v1"))
    assert judge.model == DEFAULT_MODELS["deepseek"]
    assert judge.base_url == "http://127.0.0.1:8000/v1"
    assert judge.temperature == 0.0 and judge.seed == 0


def test_explicit_model_overrides_the_kind_default():
    judge = cast(Any, build_judge("deepseek", "some/other-gguf"))
    assert judge.model == "some/other-gguf"


def test_labels_separate_engines_so_arms_do_not_overwrite_each_other():
    assert judge_label("deepseek", None) != judge_label("local", None)


def test_unknown_kind_names_the_kinds_that_exist():
    with pytest.raises(ValueError) as exc:
        build_judge("llama5")
    assert "deepseek" in str(exc.value)
