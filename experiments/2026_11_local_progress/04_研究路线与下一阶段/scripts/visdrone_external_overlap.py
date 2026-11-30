"""Screen an external cohort against the complete local VisDrone DET image inventory."""

from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import struct
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
from PIL import Image, __version__ as pillow_version


ROOT = Path(__file__).resolve().parents[2]
GATE = ROOT / "03_Gate1_VisDrone验证"
PREPARED = GATE / "artifacts/gate1/20261022_preparation/prepared_v2"
BUNDLE = Path(__file__).resolve().parents[1] / "artifacts/20261107_measurement_controls/cloud_bundle"
PREPARED_MANIFEST_SHA = "e657bc24d4cdf16b868bf91111647a933bec95d90385b7fc8ceab483020f8048"
TESTDEV_TASK_SHA = "78f5896e3c241b24e497cd0bdd0a756cd93bd12df30b0d6935f2572be1225c81"
EXPECTED_COUNTS = {"train": 6471, "val": 548, "testdev": 1610}
# Descriptor algorithm is unchanged from this version, so its cached values stay valid.
FINGERPRINT_VERSION = "782cb7102455695e49850fafa31f96371b63ad67ddb8204df6deb2369f2f7a08"

sys.path.insert(0, str(GATE / "scripts"))
import audit_gate1_near_duplicates as near


def _reference_images():
    metadata = (PREPARED / "image_manifest.jsonl").read_bytes()
    if sha256(metadata).hexdigest() != PREPARED_MANIFEST_SHA:
        raise ValueError("VisDrone train/val image inventory differs from its frozen digest")
    for line in metadata.splitlines():
        row = json.loads(line)
        yield row["source_split"], row, (PREPARED / row["image_path"]).read_bytes()

    task = (BUNDLE / "task.json").read_bytes()
    if sha256(task).hexdigest() != TESTDEV_TASK_SHA:
        raise ValueError("VisDrone test-dev inventory differs from its frozen digest")
    with ZipFile(BUNDLE / "assets/testdev.zip") as archive:
        for row in json.loads(task)["members"]:
            yield "testdev", row, archive.read(row["image"])


@dataclass(frozen=True)
class Fingerprint:
    image_id: str
    sha: str
    pixels: str
    dhash: int
    phash: int


def _fingerprint(db, method, data, expected_sha, image_id, width, height):
    if sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"Image byte digest differs for {image_id}")
    row = db.execute(
        "SELECT width,height,pixels,dhash,phash FROM descriptors WHERE method=? AND sha=?",
        (method, expected_sha),
    ).fetchone()
    if row is None:
        with Image.open(BytesIO(data)) as image:
            if image.size != (width, height):
                raise ValueError(f"Image dimensions differ for {image_id}")
            rgb = image.convert("RGB")
            digest = sha256(struct.pack(">II", width, height))
            digest.update(rgb.tobytes())
            descriptor, _, _ = near.describe_image(rgb)
        row = (width, height, digest.hexdigest(), descriptor["dhash64"], descriptor["phash64"])
        db.execute("INSERT OR IGNORE INTO descriptors VALUES(?,?,?,?,?,?,?)", (method, expected_sha, *row))
    if row[:2] != (width, height):
        raise ValueError(f"Cached image dimensions differ for {image_id}")
    return Fingerprint(image_id, expected_sha, row[2], int(row[3], 16), int(row[4], 16))


class ReferenceIndex:
    def __init__(self):
        self.items = []
        self.encoded = defaultdict(list)
        self.decoded = defaultdict(list)
        self.dhash = near.BKTree()
        self.phash = near.BKTree()

    def add(self, fingerprint):
        index = len(self.items)
        self.items.append(fingerprint)
        self.encoded[fingerprint.sha].append(index)
        self.decoded[fingerprint.pixels].append(index)
        self.dhash.add(fingerprint.dhash, index)
        self.phash.add(fingerprint.phash, index)

    def candidates(self, query):
        candidates = set(self.encoded.get(query.sha, ())) | set(self.decoded.get(query.pixels, ()))
        candidates.update(self.dhash.query(query.dhash, near.RADIUS))
        candidates.update(self.phash.query(query.phash, near.RADIUS))
        for index in sorted(candidates):
            ref = self.items[index]
            yield {
                "image_id": query.image_id, "reference_id": ref.image_id,
                "image_sha256": query.sha, "reference_sha256": ref.sha,
                "encoded_sha_equal": query.sha == ref.sha, "decoded_rgb_sha_equal": query.pixels == ref.pixels,
                "dhash_hamming": (query.dhash ^ ref.dhash).bit_count(),
                "phash_hamming": (query.phash ^ ref.phash).bit_count(),
            }


PAIR_FIELDS = ("image_id", "reference_id", "image_sha256", "reference_sha256", "dhash_hamming", "phash_hamming")


def review_key(pair):
    return tuple(pair[name] for name in PAIR_FIELDS)


def _write_report(output, report):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, delete=False) as handle:
        temp = Path(handle.name)
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    temp.replace(output / "overlap_report.json")


def audit_overlap(cohort, output, *, reviewed_pairs=()):
    """Keep scenes without exact duplicates or outstanding perceptual matches."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    scene_sizes = Counter()
    flagged = Counter()
    examples = defaultdict(list)
    reviews = {review_key(pair): pair["visual_evidence"] for pair in reviewed_pairs}
    if len(reviews) != len(reviewed_pairs) or not all(reviews.values()):
        raise ValueError("Empty rationale or duplicated overlap review")
    reviewed_hits = []
    outstanding_pairs = 0
    method = "|".join((FINGERPRINT_VERSION, sha256(Path(near.__file__).read_bytes()).hexdigest(),
                       pillow_version, np.__version__))
    report = {
        "status": "running", "reference_train_val_manifest_sha256": PREPARED_MANIFEST_SHA,
        "reference_testdev_task_sha256": TESTDEV_TASK_SHA, "method_versions": method,
        "review_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "rule": "Keep exact SHA-256/RGB matches flagged. Exclude a source scene for any exact match or unreviewed "
                "dHash64/pHash64 match at Hamming distance <=4. Visual reviews apply to an exact ID and SHA-256 pair.",
        "configured_visual_reviews": list(reviewed_pairs),
        "scope": "Cross-dataset frame content screen. Independent recording location and source are checked separately.",
    }
    _write_report(output, report)
    try:
        history = ReferenceIndex()
        with closing(sqlite3.connect(output / "overlap_cache.sqlite", timeout=60)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS descriptors (method TEXT,sha TEXT,width INTEGER,height INTEGER,"
                       "pixels TEXT,dhash TEXT,phash TEXT,PRIMARY KEY(method,sha))")
            seen = set()
            for split, row, data in _reference_images():
                image_id = row["image_id"]
                if image_id in seen or not image_id.startswith(split + "/"):
                    raise ValueError(f"Unexpected historical image identity {image_id}")
                seen.add(image_id)
                counts[split] += 1
                history.add(_fingerprint(db, method, data, row["image_sha256"], image_id, row["width"], row["height"]))
                if len(seen) % 200 == 0:
                    db.commit()
                if len(seen) % 1000 == 0:
                    print(f"历史查重指纹 {len(seen)}/{sum(EXPECTED_COUNTS.values())}", flush=True)
            if dict(counts) != EXPECTED_COUNTS:
                raise ValueError(f"Incomplete historical reference coverage: {dict(counts)}")
            db.commit()
            seen.clear()
            for index, row in enumerate(cohort, 1):
                image_id, scene = row["image_id"], row["scene"]
                if image_id in seen or not isinstance(scene, str) or not scene.strip():
                    raise ValueError(f"Duplicate image ID or empty scene for {image_id}")
                seen.add(image_id)
                scene_sizes[scene] += 1
                data = Path(row["image_path"]).read_bytes()
                fingerprint = _fingerprint(db, method, data, row["sha256"], image_id, row["width"], row["height"])
                unreviewed = False
                for evidence in history.candidates(fingerprint):
                    rationale = reviews.get(review_key(evidence))
                    if rationale and not (evidence["encoded_sha_equal"] or evidence["decoded_rgb_sha_equal"]):
                        reviewed_hits.append(dict(evidence, visual_evidence=rationale))
                        continue
                    outstanding_pairs += 1
                    unreviewed = True
                    if len(examples[scene]) < 10:
                        examples[scene].append(evidence)
                if unreviewed:
                    flagged[scene] += 1
                if index % 200 == 0:
                    db.commit()
                if index % 500 == 0:
                    print(f"外部帧查重 {index}/{len(cohort)}", flush=True)
            db.commit()
        kept = [row for row in cohort if row["scene"] not in flagged]
        report.update(reference_counts=dict(counts), external_frames=len(cohort), scene_frame_counts=dict(scene_sizes),
                      flagged_frame_counts=dict(flagged), examples_per_flagged_scene=dict(examples),
                      reviewed_different_pairs=reviewed_hits, unresolved_pairs=outstanding_pairs,
                      kept_frames=len(kept), kept_scenes=sorted(set(scene_sizes) - set(flagged)))
        if not kept:
            raise ValueError("图像查重后没有可用场景，请查看 overlap_report.json")
        report["status"] = "passed"
        _write_report(output, report)
        return kept
    except Exception as error:
        report.update(status="failed", error=str(error), reference_counts=dict(counts))
        _write_report(output, report)
        raise
