from agentqa_lite.records import AppendOnlyJSONL


def test_append_only_store_preserves_order_and_finds_last(tmp_path) -> None:
    store = AppendOnlyJSONL(tmp_path / "records.jsonl")
    store.append({"key": "a", "value": 1})
    store.append({"key": "a", "value": 2})
    store.append({"key": "b", "value": 3})
    assert [item["value"] for item in store.read_all()] == [1, 2, 3]
    assert store.find_last(lambda item: item["key"] == "a")["value"] == 2


def test_append_many_preserves_one_logical_batch(tmp_path) -> None:
    store = AppendOnlyJSONL(tmp_path / "records.jsonl")
    store.append_many([{"value": 1}, {"value": 2}, {"value": 3}])
    assert store.read_all() == [{"value": 1}, {"value": 2}, {"value": 3}]
