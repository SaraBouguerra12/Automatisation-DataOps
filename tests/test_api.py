from io import BytesIO

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend_api import main as api


class FakeModel:
    def __init__(self):
        self.last_inputs = None

    def __call__(self, **inputs):
        self.last_inputs = inputs
        return {"logit": torch.tensor([0.0])}


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    fake_model = FakeModel()
    saved_analyses = []

    def fake_encode_batch(clip_model, processor, images, texts, device):
        return (
            torch.zeros((1, 50, 768)),
            torch.zeros((1, 77, 512)),
            torch.ones((1, 77), dtype=torch.bool),
        )

    def fake_create_analysis(**kwargs):
        saved_analyses.append(kwargs)
        return 123

    monkeypatch.setattr(api, "encode_batch", fake_encode_batch)
    monkeypatch.setattr(api, "pad_text", lambda tokens, mask, length: (tokens, mask))
    monkeypatch.setattr(api.storage, "create_analysis", fake_create_analysis)
    monkeypatch.setattr(api, "__file__", str(tmp_path / "main.py"))

    monkeypatch.setattr(api.app.state, "model", fake_model, raising=False)
    monkeypatch.setattr(api.app.state, "clip_model", object(), raising=False)
    monkeypatch.setattr(api.app.state, "processor", object(), raising=False)
    monkeypatch.setattr(api.app.state, "model_version", "1", raising=False)

    client = TestClient(api.app)

    return client, fake_model, saved_analyses


def make_png():
    buffer = BytesIO()
    Image.new("RGB", (32, 32), color="white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_predict_image_and_text(api_client):
    client, model, saved = api_client

    response = client.post(
        "/predict",
        files={"image": ("test.png", make_png(), "image/png")},
        data={"text": "Test de moderation"},
    )

    assert response.status_code == 200
    result = response.json()

    assert result["analysis_id"] == 123
    assert result["modalities"] == {"image": True, "text": True}
    assert result["image_url"] is not None
    assert result["model_version"] == "1"
    assert model.last_inputs["has_img"].item() is True
    assert model.last_inputs["has_txt"].item() is True
    assert len(saved) == 1


def test_predict_image_only(api_client):
    client, model, saved = api_client

    response = client.post(
        "/predict",
        files={"image": ("test.png", make_png(), "image/png")},
    )

    assert response.status_code == 200
    result = response.json()

    assert result["modalities"] == {"image": True, "text": False}
    assert model.last_inputs["has_img"].item() is True
    assert model.last_inputs["has_txt"].item() is False
    assert saved[0]["text"] == ""


def test_predict_text_only(api_client):
    client, model, saved = api_client

    response = client.post(
        "/predict",
        data={"text": "Test de moderation sans image"},
    )

    assert response.status_code == 200
    result = response.json()

    assert result["modalities"] == {"image": False, "text": True}
    assert result["image_url"] is None
    assert model.last_inputs["has_img"].item() is False
    assert model.last_inputs["has_txt"].item() is True
    assert saved[0]["image_filename"] == ""


def test_predict_without_modalities_returns_422(api_client):
    client, model, saved = api_client

    response = client.post("/predict")

    assert response.status_code == 422
    assert saved == []
    assert model.last_inputs is None


def test_predict_invalid_image_type_returns_415(api_client):
    client, model, saved = api_client

    response = client.post(
        "/predict",
        files={"image": ("test.gif", b"fake-image", "image/gif")},
    )

    assert response.status_code == 415
    assert saved == []


def test_predict_invalid_image_content_returns_400(api_client):
    client, model, saved = api_client

    response = client.post(
        "/predict",
        files={"image": ("test.png", b"not-an-image", "image/png")},
    )

    assert response.status_code == 400
    assert saved == []


def test_predict_text_too_long_returns_422(api_client):
    client, model, saved = api_client

    response = client.post(
        "/predict",
        data={"text": "a" * 2001},
    )

    assert response.status_code == 422
    assert saved == []
