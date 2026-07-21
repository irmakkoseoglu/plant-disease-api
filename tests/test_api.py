"""Automated tests for the Plant Disease Classification API."""
import io
from PIL import Image
from fastapi.testclient import TestClient

from app.main import app

# TestClient lets us call the API in-process, without running a real server
client = TestClient(app)


def make_fake_image():
    """Create a small in-memory RGB image for testing."""
    img = Image.new("RGB", (224, 224), color=(120, 180, 90))  # a green square
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG")
    buffer.seek(0)
    return buffer


def test_root():
    """The root endpoint should return a welcome message."""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health():
    """The health endpoint should report the model is loaded with 38 classes."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["num_classes"] == 38


def test_predict_valid_image():
    """Uploading a valid image should return a prediction."""
    fake_image = make_fake_image()
    response = client.post(
        "/predict",
        files={"file": ("leaf.jpg", fake_image, "image/jpeg")},
    )
    assert response.status_code == 200
    data = response.json()
    assert "predicted_class" in data
    assert "confidence" in data
    assert 0.0 <= data["confidence"] <= 1.0
    assert len(data["top_3"]) == 3


def test_predict_rejects_non_image():
    """Uploading a non-image file should return a 400 error."""
    fake_text = io.BytesIO(b"this is not an image")
    response = client.post(
        "/predict",
        files={"file": ("notanimage.txt", fake_text, "text/plain")},
    )
    assert response.status_code == 400