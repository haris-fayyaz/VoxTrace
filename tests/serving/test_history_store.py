from datetime import UTC, datetime, timedelta

from tests.serving.conftest import VISITOR_A, VISITOR_B, make_analysis
from voxtrace.serving.database import Database
from voxtrace.serving.history import HistoryStore

NOW = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def add(store: HistoryStore, visitor: str, entry_id: str, minutes: int = 0) -> list[str]:
    _, evicted = store.add(
        entry_id=entry_id,
        visitor_id=visitor,
        filename=f"{entry_id}.wav",
        audio_key=f"uploads/{entry_id}.wav",
        analysis=make_analysis(),
        model_version="1",
        now=NOW + timedelta(minutes=minutes),
    )
    return evicted


def test_entries_are_listed_newest_first_and_per_visitor(database: Database) -> None:
    store = HistoryStore(database, retention_days=7, max_per_visitor=10)
    add(store, VISITOR_A, "a1", 0)
    add(store, VISITOR_A, "a2", 5)
    add(store, VISITOR_B, "b1", 1)

    entries, total = store.list_entries(VISITOR_A, 20, 0, NOW + timedelta(hours=1))
    assert [e.id for e in entries] == ["a2", "a1"]
    assert total == 2
    other, other_total = store.list_entries(VISITOR_B, 20, 0, NOW + timedelta(hours=1))
    assert [e.id for e in other] == ["b1"]
    assert other_total == 1


def test_result_is_stored_with_api_labels(database: Database) -> None:
    store = HistoryStore(database, retention_days=7, max_per_visitor=10)
    add(store, VISITOR_A, "a1")
    (entry,), _ = store.list_entries(VISITOR_A, 20, 0, NOW)
    assert entry.prediction == "spoof"
    assert entry.windows[0] == {
        "start_seconds": 0.0,
        "end_seconds": 4.0,
        "spoof_score": 0.9,
        "prediction": "spoof",
    }
    assert entry.expires_at == NOW + timedelta(days=7)


def test_paging(database: Database) -> None:
    store = HistoryStore(database, retention_days=7, max_per_visitor=10)
    for index in range(5):
        add(store, VISITOR_A, f"a{index}", index)
    page, total = store.list_entries(VISITOR_A, 2, 2, NOW + timedelta(hours=1))
    assert [e.id for e in page] == ["a2", "a1"]
    assert total == 5


def test_oldest_entries_are_dropped_beyond_the_cap(database: Database) -> None:
    store = HistoryStore(database, retention_days=7, max_per_visitor=2)
    add(store, VISITOR_A, "a1", 0)
    add(store, VISITOR_A, "a2", 1)
    evicted = add(store, VISITOR_A, "a3", 2)
    assert evicted == ["uploads/a1.wav"]
    entries, total = store.list_entries(VISITOR_A, 20, 0, NOW + timedelta(hours=1))
    assert [e.id for e in entries] == ["a3", "a2"]
    assert total == 2


def test_expired_entries_are_hidden_and_purged(database: Database) -> None:
    store = HistoryStore(database, retention_days=7, max_per_visitor=10)
    add(store, VISITOR_A, "a1")
    later = NOW + timedelta(days=8)
    assert store.list_entries(VISITOR_A, 20, 0, later) == ([], 0)
    assert store.purge_expired(later) == ["uploads/a1.wav"]
    assert store.purge_expired(later) == []


def test_delete_is_limited_to_the_owner(database: Database) -> None:
    store = HistoryStore(database, retention_days=7, max_per_visitor=10)
    add(store, VISITOR_A, "a1")
    assert store.delete(VISITOR_B, "a1") is None
    assert store.delete(VISITOR_A, "missing") is None
    assert store.delete(VISITOR_A, "a1") == "uploads/a1.wav"
    assert store.list_entries(VISITOR_A, 20, 0, NOW) == ([], 0)


def test_delete_all_only_touches_one_visitor(database: Database) -> None:
    store = HistoryStore(database, retention_days=7, max_per_visitor=10)
    add(store, VISITOR_A, "a1")
    add(store, VISITOR_A, "a2")
    add(store, VISITOR_B, "b1")
    assert sorted(store.delete_all(VISITOR_A)) == ["uploads/a1.wav", "uploads/a2.wav"]
    assert store.list_entries(VISITOR_B, 20, 0, NOW)[1] == 1
