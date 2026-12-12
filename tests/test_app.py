"""Offline checks for the local upload demo."""
import hashlib
import json
from io import BytesIO
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest
import torch
from PIL import Image

import app
from app import load_predictor, make_server
from src.models import build_model, predict_image


def test_verified_download_and_offline_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "ROOT", tmp_path)
    monkeypatch.setattr(app, "MODEL_SHA256", hashlib.sha256(b"model").hexdigest())
    monkeypatch.setattr(app, "urlopen", lambda *a, **kw: BytesIO(b"partial"))
    with pytest.raises(ValueError, match="verification"):
        app.default_checkpoint()
    assert not (tmp_path / "weights/best.pt").exists()

    monkeypatch.setattr(app, "urlopen", lambda *a, **kw: BytesIO(b"model"))
    path = app.default_checkpoint()
    assert path.read_bytes() == b"model"
    monkeypatch.setattr(app, "urlopen", lambda *a, **kw: pytest.fail("Unexpected download"))
    assert app.default_checkpoint() == path
    path.write_bytes(b"custom")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        app.default_checkpoint()
    assert path.read_bytes() == b"custom"


def test_checkpoint_errors(tmp_path):
    path = tmp_path / "best.pt"
    with pytest.raises(ValueError, match="missing"):
        load_predictor(path)
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Cannot load"):
        load_predictor(path)


def test_local_upload(tmp_path):
    torch.set_num_threads(1)
    classes = ["Apple___healthy", "Tomato___Early_blight"]
    model = build_model(len(classes))
    path = tmp_path / "best.pt"
    torch.save({"classes": classes, "image_size": 64, "model_state": model.state_dict()}, path)
    predict = load_predictor(path)
    path.unlink()  # Subsequent requests must use the already loaded weights.
    with make_server(predict, 0) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(url, timeout=5) as response:
                page = response.read().decode()
                assert "Classify a leaf" in page and "download" in page
            samples = list((Path(__file__).parents[1] / "samples").glob("*.jpg"))
            assert len(samples) == 4
            for sample in samples:
                assert sample.stem in page
                with urlopen(url + "/samples/" + sample.name, timeout=5) as response:
                    assert response.headers.get_content_type() == "image/jpeg"
                    assert response.read() == sample.read_bytes()
            with pytest.raises(HTTPError) as missing:
                urlopen(url + "/samples/other.jpg", timeout=5)
            assert missing.value.code == 404
            for fmt in ("PNG", "JPEG"):
                buffer = BytesIO()
                Image.new("L", (48, 80), 123).save(buffer, fmt)
                with urlopen(url + "/predict", buffer.getvalue(), timeout=10) as response:
                    assert json.load(response) == predict_image(Image.open(buffer), model, classes, 64)
            with pytest.raises(HTTPError) as exc:
                urlopen(url + "/predict", b"invalid", timeout=5)
            assert exc.value.code == 400
            assert "JPEG" in json.load(exc.value)["error"]
        finally:
            server.shutdown()
            worker.join()
