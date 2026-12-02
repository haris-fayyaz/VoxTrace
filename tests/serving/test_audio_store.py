from datetime import UTC, datetime
from pathlib import Path

import boto3
import pytest
from moto import mock_aws

from voxtrace.serving.audio_store import (
    LocalAudioStore,
    S3AudioStore,
    content_type_for,
    new_audio_key,
    storage_suffix,
)


def test_suffix_keeps_only_playable_formats() -> None:
    assert storage_suffix("Voice.WAV") == ".wav"
    assert storage_suffix("clip.m4a") == ".m4a"
    assert storage_suffix("payload.exe") == ".audio"
    assert content_type_for(".mp3") == "audio/mpeg"


def test_key_is_grouped_by_day() -> None:
    key = new_audio_key("abc", ".wav", datetime(2026, 12, 1, 9, 0, tzinfo=UTC))
    assert key == "uploads/2026-12-01/abc.wav"


def test_local_store_round_trip(audio_store: LocalAudioStore) -> None:
    audio_store.put("uploads/2026-12-01/a.wav", b"data", "audio/wav")
    token = audio_store.url("uploads/2026-12-01/a.wav", 60).rsplit("/", 1)[1]
    path = audio_store.resolve(token)
    assert path is not None
    assert path.read_bytes() == b"data"
    audio_store.delete("uploads/2026-12-01/a.wav")
    assert audio_store.resolve(token) is None
    audio_store.delete("uploads/2026-12-01/a.wav")  # deleting twice is fine


def test_local_link_expires(audio_store: LocalAudioStore) -> None:
    audio_store.put("k.wav", b"x", "audio/wav")
    token = audio_store.url("k.wav", -1).rsplit("/", 1)[1]
    assert audio_store.resolve(token) is None


def test_local_link_rejects_tampering(audio_store: LocalAudioStore) -> None:
    audio_store.put("k.wav", b"x", "audio/wav")
    token = audio_store.url("k.wav", 60).rsplit("/", 1)[1]
    assert audio_store.resolve(token[:-1] + ("0" if token[-1] != "0" else "1")) is None
    assert audio_store.resolve("garbage") is None
    assert audio_store.resolve("") is None


def test_local_store_refuses_keys_outside_its_folder(audio_store: LocalAudioStore) -> None:
    with pytest.raises(ValueError):
        audio_store.put("../escape.wav", b"x", "audio/wav")


def test_s3_store_round_trip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    with mock_aws():
        client = boto3.client("s3", region_name="eu-north-1")
        client.create_bucket(
            Bucket="bucket", CreateBucketConfiguration={"LocationConstraint": "eu-north-1"}
        )
        store = S3AudioStore.create("bucket", "eu-north-1")
        store.put("uploads/a.wav", b"data", "audio/wav")

        stored = client.get_object(Bucket="bucket", Key="uploads/a.wav")
        assert stored["Body"].read() == b"data"
        assert stored["ContentType"] == "audio/wav"
        assert stored["ServerSideEncryption"] == "AES256"

        url = store.url("uploads/a.wav", 900)
        assert url.startswith("https://bucket.s3.eu-north-1.amazonaws.com/uploads/a.wav")
        assert "X-Amz-Signature=" in url
        assert "X-Amz-Expires=900" in url

        store.delete("uploads/a.wav")
        listing = client.list_objects_v2(Bucket="bucket")
        assert listing["KeyCount"] == 0
