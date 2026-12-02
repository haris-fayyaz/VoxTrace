"""The same history flow with the S3 backend, against a mocked S3."""

from collections.abc import Iterator

import boto3
import pytest
from fastapi.testclient import TestClient
from moto import mock_aws

from tests.serving.conftest import VISITOR_A, FakePredictor, wav_bytes
from voxtrace.config import load_params
from voxtrace.constants import FeatureSet, ModelFamily
from voxtrace.inference import ChampionModel
from voxtrace.serving.api import create_app
from voxtrace.serving.audio_store import S3AudioStore
from voxtrace.serving.database import Database
from voxtrace.serving.settings import ServingSettings

REGION = "eu-north-1"
BUCKET = "voxtrace-test"


@pytest.fixture
def s3_client(database: Database, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    with mock_aws():
        boto3.client("s3", region_name=REGION).create_bucket(
            Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION}
        )
        settings = ServingSettings(audio_store="s3", s3_bucket=BUCKET, s3_region=REGION)
        champion = ChampionModel("run-1", "1", ModelFamily.CNN, FeatureSet.LOG_MEL, 0.5, None)
        app = create_app(
            FakePredictor(champion, load_params(), settings),
            settings,
            database=database,
            audio_store=S3AudioStore.create(BUCKET, REGION),
        )
        with TestClient(app) as client:
            yield client


def object_count() -> int:
    listing = boto3.client("s3", region_name=REGION).list_objects_v2(Bucket=BUCKET)
    return int(listing["KeyCount"])


def test_saved_recording_lives_in_s3_until_deleted(s3_client: TestClient) -> None:
    headers = {"X-Visitor-Id": VISITOR_A}
    saved = s3_client.post(
        "/api/predict",
        files={"file": ("voice.wav", wav_bytes(), "audio/wav")},
        data={"save_history": "true"},
        headers=headers,
    )
    assert saved.status_code == 200
    assert object_count() == 1

    (item,) = s3_client.get("/api/history", headers=headers).json()["items"]
    assert item["audio_url"].startswith(f"https://{BUCKET}.s3.{REGION}.amazonaws.com/uploads/")
    assert "X-Amz-Signature=" in item["audio_url"]

    assert s3_client.delete(f"/api/history/{item['id']}", headers=headers).status_code == 204
    assert object_count() == 0
