"""Read-only, local AnimalCLEF photo atlas. Run with python dataset_browser/server.py."""

import argparse
import csv
import gzip
import io
import json
import mimetypes
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import BoundedSemaphore
from urllib.parse import parse_qs, urlsplit

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
DATA = Path("/data/animal-clef-26-zcu-fav")
EXPERIMENTS = ROOT / "experiments"
SOURCES = {
    "LynxID2025": ROOT
    / "outputs/animal_sam_ablation/LynxID2025/processed/048dc86fc28e3743",
    "SalamanderID2025": ROOT / "outputs/salamander_ablation/processed/c2f9213b56caba0e",
    "SeaTurtleID2022": ROOT
    / "outputs/animal_sam_ablation/SeaTurtleID2022/processed/de51cf46060cada1",
    "TexasHornedLizards": EXPERIMENTS / "results/07_lizard_hsu_graph/crops",
}
SAL = "SalamanderID2025"
LIZ = "TexasHornedLizards"
DECODE_SLOTS = BoundedSemaphore(4)


class Atlas:
    def __init__(self):
        labels_path = EXPERIMENTS / "salamander_unordered/submission_unordered_spots.csv"
        clusters = {}
        if labels_path.is_file():
            with labels_path.open() as file:
                clusters = {r["image_id"]: r["cluster"] for r in csv.DictReader(file)}
        self.valid_masks = {}
        for dataset, folder in SOURCES.items():
            records_file = folder / ("manifest.json" if dataset == LIZ else "records.json")
            if not records_file.is_file():
                continue
            if dataset == LIZ:
                records = json.loads((folder / "manifest.json").read_text())[
                    "images"
                ].items()
            else:
                records = (
                    (r["image_id"], r)
                    for r in json.loads((folder / "records.json").read_text())
                )
            self.valid_masks.update(
                {int(i): rec["status"] == "sam_mask" for i, rec in records}
            )
        heads = ROOT / "outputs/salamander_heads/crops.json"
        self.heads = json.loads(heads.read_text()) if heads.is_file() else {}
        self.rows = {}
        with (DATA / "metadata.csv").open() as file:
            for r in csv.DictReader(file):
                i = int(r["image_id"])
                layers = ["original"]
                if self.valid_masks.get(i):
                    layers.extend(("body", "mask"))
                if r["dataset"] == SAL and i in self.valid_masks:
                    layers.append("spots")
                    if str(i) in self.heads:
                        layers.append("head")
                self.rows[i] = {
                    "id": i,
                    "dataset": r["dataset"],
                    "identity": r["identity"],
                    "split": r["split"],
                    "view": r["orientation"] or "unknown",
                    "date": r["date"],
                    "cluster": clusters.get(str(i), ""),
                    "path": r["path"],
                    "layers": layers,
                }
        self.manifest = json.dumps(
            list(self.rows.values()), ensure_ascii=False, separators=(",", ":")
        ).encode()
        self.packed = gzip.compress(self.manifest, compresslevel=4, mtime=0)

        self.jpeg = lru_cache(maxsize=260)(self._make_jpeg)

    def _make_jpeg(self, i, layer, size):
        row = self.rows[i]
        folder = SOURCES[row["dataset"]]
        with DECODE_SLOTS:
            if layer == "original":
                source = DATA / row["path"]
            elif layer == "mask":
                source = (
                    folder
                    / ("body_mask" if row["dataset"] == LIZ else "masks")
                    / f"{i}.png"
                )
            elif layer == "spots":
                source = folder / "spots" / f"{i}.png"
            else:
                source = (
                    folder / ("body" if row["dataset"] == LIZ else "rgb") / f"{i}.png"
                )
            with Image.open(source) as raw:
                if layer == "original":
                    raw.draft("RGB", (size, size))
                    img = ImageOps.exif_transpose(raw)
                elif layer == "head":
                    img = raw.crop(self.heads[str(i)]["box_in_body"])
                else:
                    img = raw
                img.thumbnail((size, size), Image.Resampling.LANCZOS)
                img = img.convert("L" if layer in ("spots", "mask") else "RGB")
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=86 if size == 480 else 90)
                return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, data, kind, cache="no-cache", encoding=None):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        if self.path.startswith("/api/catalog"):
            self.send_header("Vary", "Accept-Encoding")
        if encoding:
            self.send_header("Content-Encoding", encoding)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def do_GET(self):
        url = urlsplit(self.path)
        atlas = self.server.atlas
        try:
            if url.path == "/api/catalog":
                compressed = "gzip" in self.headers.get("Accept-Encoding", "")
                self.send_bytes(
                    atlas.packed if compressed else atlas.manifest,
                    "application/json",
                    encoding="gzip" if compressed else None,
                )
                return
            if url.path.startswith("/photo/"):
                key = url.path.removeprefix("/photo/")
                if (
                    not key.isascii()
                    or not key.isdecimal()
                    or len(key) > 8
                    or int(key) not in atlas.rows
                ):
                    return self.send_error(404)
                i = int(key)
                opts = parse_qs(url.query)
                layer = opts.get("layer", ["original"])[0]
                size = opts.get("size", ["480"])[0]
                if layer not in atlas.rows[i]["layers"] or size not in {
                    "480",
                    "1100",
                    "2000",
                }:
                    return self.send_error(400)
                self.send_bytes(
                    atlas.jpeg(i, layer, int(size)),
                    "image/jpeg",
                    "public, max-age=86400",
                )
                return
            if url.path.startswith("/source/"):
                key = url.path.removeprefix("/source/")
                if (
                    not key.isascii()
                    or not key.isdecimal()
                    or len(key) > 8
                    or int(key) not in atlas.rows
                ):
                    return self.send_error(404)
                file = DATA / atlas.rows[int(key)]["path"]
                self.send_bytes(
                    file.read_bytes(),
                    mimetypes.guess_type(file)[0] or "application/octet-stream",
                    "public, max-age=86400",
                )
                return
            name = "index.html" if url.path == "/" else url.path.removeprefix("/")
            if "/" in name or name.startswith(".") or not (STATIC / name).is_file():
                return self.send_error(404)
            self.send_bytes(
                (STATIC / name).read_bytes(),
                mimetypes.guess_type(name)[0] or "application/octet-stream",
            )
        except (ConnectionResetError, BrokenPipeError):
            return
        except (OSError, ValueError) as exc:
            self.log_error("Failed to serve image: %s", exc)
            self.send_error(500, "Image unavailable")

    do_HEAD = do_GET


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--bind", default="127.0.0.1")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    server.atlas = Atlas()
    print(
        f"Atlas ready on {args.bind}:{args.port} with {len(server.atlas.rows)} photos",
        flush=True,
    )
    server.serve_forever()
