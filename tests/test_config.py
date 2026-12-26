"""Tests of judgeleague.yaml."""

import pytest

from judgeleague.config import load_config

GOOD = """
dataset: data/q.jsonl
app: my_app:answer
providers:
  judge: {id: "openai:gpt-x", api_key_env: MY_KEY, price: [1, 4.0]}
metrics:
  - exact
  - {kind: rubric, name: polite, criteria: "Is it polite?", provider: judge, critical: true,
     threshold: 0.75, min_pass_rate: 0.8}
repeats: 3
"""


def _write(folder, text):
    path = folder / "judgeleague.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_and_build_judge(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_KEY", "test-key")
    config = load_config(_write(tmp_path, GOOD))
    assert config.metric_names == ["exact", "polite"]
    assert config.critical == ["polite"]
    assert config.thresholds == {"polite": 0.75}
    assert config.min_pass_rates == {"polite": 0.8}
    assert config.dataset_path == tmp_path / "data/q.jsonl"
    metrics, providers = config.build_metrics()
    assert metrics[1].judge_id == "openai:gpt-x" and len(providers) == 1
    assert providers[0]._cache.directory == tmp_path / ".judgeleague" / "cache"


def test_prompt_app_without_cache(tmp_path):
    text = 'dataset: q.jsonl\napp: {provider: "ollama:m", prompt: "{input}"}\nmetrics: [exact]\n'
    app, providers = load_config(_write(tmp_path, text)).build_app()
    assert callable(app) and providers[0]._cache is None


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("repeats: 3\nfoo: 1", "foo: unknown key"),
        ("repeats: yes", "repeats: "),
        ("repeats: 3\nrepeats: 4", "repeated key 'repeats'"),
        ("threshold: 2", "threshold: "),
    ],
)
def test_errors_name_the_key_and_file(tmp_path, change, message):
    text = GOOD.replace("repeats: 3", change)
    if change == "threshold: 2":
        text = GOOD.replace("threshold: 0.75", change)
    with pytest.raises(ValueError, match="judgeleague.yaml") as error:
        load_config(_write(tmp_path, text))
    assert message in str(error.value)


@pytest.mark.parametrize(
    "text",
    [
        GOOD.replace("api_key_env: MY_KEY", "api_key: sk-secret-1"),
        GOOD.replace("api_key_env: MY_KEY", "api_key_env: sk-secret-1"),
        GOOD.replace("provider: judge,", "provider: judge, api_key: sk-secret-1,"),
        GOOD.replace("api_key_env: MY_KEY", 'api_key: "sk-secret-1'),  # broken YAML
    ],
)
def test_a_key_in_the_file_is_refused_and_not_echoed(tmp_path, text):
    with pytest.raises(ValueError) as error:
        load_config(_write(tmp_path, text))
    assert "sk-secret" not in str(error.value)


def test_unknown_metric_option_and_provider_name(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_KEY", "test-key")
    config = load_config(_write(tmp_path, GOOD.replace("- exact", "- {kind: exact, nope: 1}")))
    with pytest.raises(ValueError, match="metrics.0.*nope"):
        config.build_metrics()
    config = load_config(_write(tmp_path, GOOD.replace("provider: judge", "provider: other")))
    with pytest.raises(ValueError, match="'other' is not under providers"):
        config.build_metrics()


def test_dataset_encoding_and_columns(tmp_path):
    (tmp_path / "q.csv").write_bytes("soru;yanit\nİki kere iki?;dört\n".encode("cp1254"))
    (tmp_path / "judgeleague.yaml").write_text(
        "dataset: {path: q.csv, encoding: cp1254, columns: {soru: input, yanit: expected}}\n"
        "app: a:b\nmetrics: [exact]\n",
        encoding="utf-8",
    )
    (case,) = load_config(tmp_path / "judgeleague.yaml").load_cases()
    assert (case.input, case.expected) == ("İki kere iki?", "dört")
