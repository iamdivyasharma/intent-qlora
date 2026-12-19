from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from intentlab.baseline import make_baseline
from intentlab.data import label_names, load_split, per_class_sample, stratified_subset, train_val_split
from intentlab.metrics import latency_summary, score, top_confusions
from intentlab.prompting import PromptClassifier, Retriever, build_messages, parse_label, response_format
from intentlab.results import comparison_table, save_run
from intentlab.runlog import append, load_done
from tests.conftest import LABELS


def test_load_and_sample(data_dir):
    train = load_split("train", data_dir)
    assert list(train.columns) == ["text", "label"]
    assert label_names(train) == LABELS
    sub = per_class_sample(train, 2, seed=0)
    assert sub["label"].value_counts().tolist() == [2, 2, 2]
    tr, val = train_val_split(train, val_per_class=1)
    assert len(val) == 3 and len(tr) == len(train) - 3
    assert not set(val["text"]) & set(tr["text"])
    with pytest.raises(ValueError):
        load_split("dev", data_dir)


def test_stratified_subset_keeps_index(data_dir):
    test = load_split("train", data_dir)
    sub = stratified_subset(test, 6)
    assert sorted(sub["label"].value_counts().tolist()) == [2, 2, 2]
    assert (test.loc[sub.index, "text"] == sub["text"]).all()


def test_score_counts_invalid_as_wrong():
    s = score(["card_arrival", "exchange_rate"], ["card_arrival", "not_a_label"], LABELS)
    assert s["accuracy"] == 0.5 and s["invalid_rate"] == 0.5
    assert top_confusions(["a", "a", "b"], ["b", "b", "b"])[0] == {"true": "a", "pred": "b", "count": 2}
    assert latency_summary([1.0, 3.0])["ms_mean"] == 2.0


def test_baseline_learns(data_dir):
    train = load_split("train", data_dir)
    clf = make_baseline().fit(train["text"], train["label"])
    assert clf.predict(["my card was stolen"])[0] == "lost_or_stolen_card"


@pytest.mark.parametrize(
    ("raw", "expected", "exact"),
    [
        ('{"intent": "card_arrival"}', "card_arrival", True),
        ("card_arrival", "card_arrival", True),
        ("Exchange rate", "exchange_rate", True),
        ("`lost_or_stolen_card`", "lost_or_stolen_card", True),
        ("card_arival", "card_arrival", False),
        ("something else", None, False),
    ],
)
def test_parse_label(raw, expected, exact):
    assert parse_label(raw, LABELS) == (expected, exact)


def test_retriever_and_messages(data_dir):
    train = load_split("train", data_dir)
    r = Retriever(train["text"].tolist(), train["label"].tolist())
    shots = r.nearest("card stolen", 2)
    assert all(lbl == "lost_or_stolen_card" for _, lbl in shots)
    msgs = build_messages("card stolen", LABELS, shots)
    assert "Labelled examples" in msgs[1]["content"] and "exchange_rate" in msgs[1]["content"]
    assert response_format(LABELS)["json_schema"]["schema"]["properties"]["intent"]["enum"] == LABELS


class FakeClient:
    def __init__(self, reply: str, schema_fails: bool = False):
        self.reply, self.schema_fails, self.calls = reply, schema_fails, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.schema_fails and "response_format" in kwargs:
            raise RuntimeError("json_schema not supported")
        usage = SimpleNamespace(prompt_tokens=123, completion_tokens=5)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))], usage=usage)


def test_prompt_classifier_constrained(data_dir):
    train = load_split("train", data_dir)
    r = Retriever(train["text"].tolist(), train["label"].tolist())
    client = FakeClient('{"intent": "lost_or_stolen_card"}')
    clf = PromptClassifier(model="m", labels=LABELS, mode="knn", k=2, retriever=r, client=client)
    out = clf.predict_one("my card is gone")
    assert out["pred"] == "lost_or_stolen_card" and out["prompt_tokens"] == 123
    assert "response_format" in client.calls[0]
    assert clf.name == "prompt:m:knn2"


def test_prompt_classifier_falls_back_without_schema():
    client = FakeClient("exchange_rate", schema_fails=True)
    clf = PromptClassifier(model="m", labels=LABELS, mode="zero", client=client)
    assert clf.predict_one("rate?")["pred"] == "exchange_rate"
    assert clf.predict_one("rate?")["pred"] == "exchange_rate"
    assert "response_format" not in client.calls[-1]  # stops retrying the schema


def test_prompt_classifier_records_errors():
    class Broken(FakeClient):
        def _create(self, **kwargs):
            raise TimeoutError("server down")

    clf = PromptClassifier(model="m", labels=LABELS, mode="zero", constrained=False, client=Broken(""))
    out = clf.predict_one("x")
    assert out["pred"] is None and "TimeoutError" in out["error"]


def test_knn_needs_retriever():
    with pytest.raises(ValueError):
        PromptClassifier(model="m", labels=LABELS, mode="knn", client=FakeClient(""))


def test_runlog_resume(tmp_path):
    log = tmp_path / "log.jsonl"
    append(log, {"idx": 3, "pred": "a"})
    append(log, {"idx": 7, "pred": "b"})
    assert set(load_done(log)) == {3, 7}


def test_comparison_uses_common_messages(tmp_path):
    save_run("a", [0, 1, 2], LABELS, LABELS, LABELS, meta={"training": "none"}, ms=[1, 1, 1], results_dir=tmp_path)
    save_run("b", [1, 2], LABELS[1:], [LABELS[1], None], LABELS, results_dir=tmp_path)
    table, n = comparison_table(LABELS, results_dir=tmp_path)
    assert n == 2
    assert "| a | 1.000" in table and "| b | 0.500" in table
    assert json.loads((tmp_path / "b" / "metrics.json").read_text())["invalid_rate"] == 0.5
