"""Local PlantVillage demo. Start with python app.py --checkpoint path/to/best.pt."""
import argparse
import hashlib
import json
import pickle
import tempfile
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Lock
from urllib.request import urlopen

from PIL import Image, ImageOps

from src.models import load_model, predict_image

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 10 * 1024 * 1024
MODEL_URL = "https://github.com/Ifethecoder/plant-disease-classifier/releases/download/v1.0.0/best.pt"
MODEL_SHA256 = "ce6068c77b64032456dce6f4b0ea9331bbd52423cbef04ecc03645a13b005d89"


def default_checkpoint():
    path = ROOT / "weights/best.pt"
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError(f"Checksum mismatch at {path}. Move it aside to download v1.0.0 "
                             "or use --checkpoint for your own trusted model.")
        return path

    print("Downloading PlantVillage v1.0.0 from GitHub (43 MB)…", flush=True)
    try:
        with urlopen(MODEL_URL, timeout=60) as response:
            data = response.read(45_000_000)
    except (OSError, HTTPException) as error:
        raise ValueError(f"Download failed ({error}). Save {MODEL_URL} to {path} and retry.") from error
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError("Downloaded weights failed verification. No checkpoint was saved.")

    path.parent.mkdir(exist_ok=True)
    # Publish only the complete file, without replacing a concurrent download.
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "best.pt"
        temporary.write_bytes(data)
        path.hardlink_to(temporary)
    return path


def load_predictor(path):
    if not path.is_file():
        raise ValueError(f"Checkpoint missing at {path}. Use --checkpoint path/to/best.pt")
    try:
        model, checkpoint = load_model(path, device="cpu")
        classes, size = checkpoint["classes"], checkpoint["image_size"]
        if not isinstance(size, int) or not 32 <= size <= 1024:
            raise ValueError("Invalid input size")
        if not classes or not all(isinstance(c, str) and "___" in c for c in classes):
            raise ValueError("Invalid labels")
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError, ValueError,
            KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError(f"Cannot load {path}. Choose a PlantVillage best.pt checkpoint.") from error

    lock = Lock()

    def predict(data):
        with lock:
            try:
                with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
                    if image.width * image.height > 25_000_000:
                        raise ValueError("Image exceeds 25 megapixels. Resize it and try again.")
                    rgb = ImageOps.exif_transpose(image).convert("RGB")
            except (OSError, SyntaxError, Image.DecompressionBombError) as error:
                raise ValueError("Choose a readable JPEG or PNG image.") from error
            return predict_image(rgb, model, classes, size)

    return predict


def make_server(predict, port):
    page = (ROOT / "demo.html").read_bytes()
    samples = {f"/samples/{path.name}": path.read_bytes()
               for path in (ROOT / "samples").glob("*.jpg")}

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, content_type="application/json"):
            if content_type == "application/json":
                body = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send(200, page, "text/html; charset=utf-8")
            elif self.path in samples:
                self.send(200, samples[self.path], "image/jpeg")
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/predict":
                return self.send_error(404)
            length = self.headers.get("Content-Length", "")
            if not length.isdecimal() or len(length) > 8 or not 0 < int(length) <= MAX_BYTES:
                return self.send(413, {"error": "Choose a nonempty image up to 10 MB."})
            try:
                result = predict(self.rfile.read(int(length)))
            except ValueError as error:
                return self.send(400, {"error": str(error)})
            self.send(200, result)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Use a trusted local model instead of v1.0.0")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    try:
        checkpoint = args.checkpoint or default_checkpoint()
        with make_server(load_predictor(checkpoint), args.port) as server:
            print(f"Open http://127.0.0.1:{server.server_port}  •  Ctrl+C to stop", flush=True)
            server.serve_forever()
    except (ValueError, OSError, OverflowError) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        pass
