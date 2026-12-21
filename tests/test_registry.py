import pytest

from systems import REGISTRY, get


def test_get_returns_the_entry_for_a_known_app():
    entry = get("ask-my-pdf")
    assert entry["app_version"]
    assert entry["dataset_path"].endswith(".jsonl")


def test_get_unknown_app_lists_the_registered_apps():
    with pytest.raises(ValueError) as error:
        get("does-not-exist")
    assert "does-not-exist" in str(error.value)
    assert "ask-my-pdf" in str(error.value)


def test_get_refuses_an_entry_without_app_version(monkeypatch):
    monkeypatch.setitem(REGISTRY, "broken", {"adapter_class": None, "description": "no version"})
    with pytest.raises(ValueError) as error:
        get("broken")
    assert "app_version" in str(error.value)