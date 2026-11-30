"""Download, audit and evaluate the published AU-AIR vehicle detection cohort on local CUDA."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
from zipfile import BadZipFile, ZipFile

import requests


STAGE = Path(__file__).resolve().parents[1]
CALIBRATIONS = (
    "20261123T134155Z_full_phm1ak89",
    "20261123T144128Z_full_3h7cik_a",
    "20261123T150014Z_full__t90b0wy",
)
SOURCE = "https://github.com/bozcani/bozcani.github.io/blob/master/auairdataset.html"
PAPER = "https://arxiv.org/abs/2001.11737"
VISDRONE = "https://github.com/VisDrone/VisDrone-Dataset"
BASE_URL = "https://drive.usercontent.google.com/download"
FRAMES_ID, FRAMES_BYTES = "1pJ3xfKtHiTdysX5G3dxqKTdGESOBYCxJ", 2318071652
CENTRAL_OFFSET, CENTRAL_BYTES = 2315210004, 2861626
CENTRAL_SHA = "defa41c47783152161aa63e52232f17d1948b125f37ab613c784823b4b4c95e3"
LABELS_ID, LABELS_BYTES = "1boGF0L6olGe_Nu7rd1R8N7YmQErCb0xA", 4039375
LABELS_SHA = "5cef55c2717b5fca01d2423cead29ba00913c3c12aa4590d04108d71a12b2f46"
LABEL_NAMES = ["Human", "Car", "Truck", "Van", "Motorbike", "Bicycle", "Bus", "Trailer"]
CLASS_MAP = {"Car": 4, "Van": 5, "Truck": 6, "Bus": 9}
FRAME_NAME = re.compile(r"frame_(\d{14})_(x{1,2})_(\d+)\.jpg")
COUNT = 32823
LOCATION = "Skejby intersection, Aarhus, Denmark"
CHUNK = 8 * 1024 * 1024
REVIEWED_IMAGE_PAIRS = ({
    "image_id": "auair/frame_20190829091111_x_0003057.jpg",
    "reference_id": "train/9999940_00000_d_0000072",
    "image_sha256": "ec46515b5a211b7703046148f07cb177db6cd3afe268ded34e80077e98fd203c",
    "reference_sha256": "39a75639122909a70e23f4b47611efb13ce708dbb79ee14ffe011acdcff3e1d4",
    "dhash_hamming": 4,
    "phash_hamming": 36,
    "visual_evidence": "Original frames reviewed independently. AU-AIR shows a parking lot between a hedge and a "
                       "red-and-white building. VisDrone shows a divided road bridge across water.",
},)


def write_json(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def download(session, path, file_id, total):
    if path.exists():
        if path.stat().st_size != total:
            raise ValueError(f"已有完整包大小不符，请核对文件 {path}")
        return
    partial = path.with_suffix(path.suffix + ".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > total:
        raise ValueError(f"断点文件超出发布包大小 {partial}")
    print(f"下载 {path.name}，从 {offset:,}/{total:,} 字节继续。", flush=True)
    next_notice = offset
    with partial.open("ab") as stream:
        while offset < total:
            end = min(offset + CHUNK, total) - 1
            expected_range = f"bytes {offset}-{end}/{total}"
            for attempt in range(5):
                try:
                    with session.get(
                        BASE_URL,
                        params={"id": file_id, "export": "download", "confirm": "t",
                                "range_start": offset, "range_end": end},
                        headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"},
                        stream=True, timeout=(15, 90),
                    ) as response:
                        if response.status_code != 206 or response.headers.get("Content-Range") != expected_range:
                            raise ValueError(f"未收到预期字节范围 {expected_range}，HTTP {response.status_code}")
                        # Buffer one range first so a connection failure cannot append half a chunk.
                        payload = b"".join(response.iter_content(chunk_size=1024 * 1024))
                        if len(payload) != end - offset + 1:
                            raise ValueError("字节范围不完整")
                    break
                except (requests.RequestException, OSError, ValueError) as error:
                    if attempt == 4:
                        raise RuntimeError(f"下载中断，已保存 {offset:,} 字节。重跑同一命令可继续。") from error
                    print(f"下载连接异常，正在重试第 {attempt + 1}/4 次。", flush=True)
                    time.sleep(2 ** attempt)
            stream.write(payload)
            stream.flush()
            offset += len(payload)
            if offset >= next_notice or offset == total:
                print(f"  {path.name} {offset * 100 / total:.1f}% ({offset:,}/{total:,} 字节)", flush=True)
                next_notice = offset + 128 * 1024 * 1024
        os.fsync(stream.fileno())
    partial.replace(path)


def verify_frames(path):
    with path.open("rb") as stream:
        stream.seek(CENTRAL_OFFSET)
        if sha(stream.read(CENTRAL_BYTES)) != CENTRAL_SHA:
            raise ValueError("图像包的 ZIP 目录与已核对的发布版不一致")


def verify_labels(path):
    if sha(path.read_bytes()) != LABELS_SHA:
        raise ValueError("标注包 SHA-256 与已核对的发布版不一致")


def get_release(session, path, file_id, size, verify):
    download(session, path, file_id, size)
    try:
        verify(path)
    except ValueError:
        quarantine_zip(path)
        download(session, path, file_id, size)
        verify(path)


def quarantine_zip(path):
    rejected = path.with_name(f"{path.name}.invalid-{time.time_ns()}")
    path.rename(rejected)
    print(f"校验失败的下载文件已保留在 {rejected}", flush=True)


def parse_annotations(document):
    if (document["info"]["version"] != "1.0" or document["categories"] != LABEL_NAMES
            or len(document["annotations"]) != COUNT):
        raise ValueError("AU-AIR 标注版本、类别或数量和锁定版本不同")
    rows = {}
    for label in document["annotations"]:
        name = label["image_name"]
        key = FRAME_NAME.fullmatch(name)
        if not key or name in rows:
            raise ValueError(f"重名或无法识别的帧号 {name}")
        flight, _, _ = key.groups()
        if (label["image_width:"] != 1920 or label["image_height"] != 1080
                or not 56.20 <= label["latitude"] <= 56.22 or not 10.17 <= label["longtitude"] <= 10.21):
            raise ValueError(f"帧尺寸或采集位置与 AU-AIR 发布记录不一致 {name}")
        categories, boxes = [], []
        invalid = False
        for annotation in label["bbox"]:
            category_id = annotation["class"]
            if type(category_id) is not int or not 0 <= category_id < len(LABEL_NAMES):
                raise ValueError(f"不可识别的类别 ID {name}")
            category = CLASS_MAP.get(LABEL_NAMES[category_id])
            if category is None:
                continue
            box = [annotation[field] for field in ("left", "top", "width", "height")]
            if any(type(value) is not int for value in box):
                raise ValueError(f"非整数原始标注 {name}")
            x, y, width, height = box
            if not (width > 0 and height > 0 and 0 <= x < x + width <= 1920 and 0 <= y < y + height <= 1080):
                invalid = True
            boxes.append(box)
            categories.append(category)
        timestamp = tuple(label["time"][field] for field in ("year", "month", "day", "hour", "min", "sec", "ms"))
        rows[name] = {
            "image_id": f"auair/{name}", "width": 1920, "height": 1080, "scene": LOCATION,
            "sequence": flight, "boxes": boxes, "categories": categories,
            "invalid": invalid, "frame_order": (flight, timestamp, name),
        }
    if len({row["sequence"] for row in rows.values()}) != 8:
        raise ValueError("AU-AIR 采集序列数与报告不一致")
    return rows


def prepare_cohort(image_zip, label_zip, output):
    with ZipFile(label_zip) as archive:
        labels = parse_annotations(json.loads(archive.read("annotations.json")))
    images = output / "images"
    images.mkdir(exist_ok=True)
    grouped = defaultdict(list)
    with ZipFile(image_zip) as archive:
        names = [entry.filename for entry in archive.infolist() if not entry.is_dir()]
        if len(names) != len(labels) or set(names) != {f"images/{name}" for name in labels}:
            raise ValueError("图像包未与标注逐帧对应")
        for index, name in enumerate(sorted(labels, key=lambda key: labels[key]["frame_order"]), 1):
            row = labels[name]
            payload = archive.read(f"images/{name}")  # Read verifies the ZIP member CRC.
            digest = sha(payload)
            if not row["invalid"]:
                destination = images / name
                if not destination.exists() or sha(destination.read_bytes()) != digest:
                    part = destination.with_suffix(".tmp")
                    part.write_bytes(payload)
                    part.replace(destination)
                row.update(sha256=digest, image_path=str(destination))
            grouped[digest].append(row)
            if index % 2000 == 0 or index == len(labels):
                print(f"核对图像与标注 {index:,}/{len(labels):,}", flush=True)
    selected = []
    exclusions = Counter()
    for duplicates in grouped.values():
        # The same JPEG contributes once only if its labels agree. Otherwise discard the entire duplicate group.
        if any(row["invalid"] for row in duplicates):
            exclusions["malformed_evaluated_box"] += len(duplicates)
        elif any((row["boxes"], row["categories"]) != (duplicates[0]["boxes"], duplicates[0]["categories"])
                 for row in duplicates[1:]):
            exclusions["conflicting_duplicate_label"] += len(duplicates)
        else:
            selected.append(duplicates[0])
            exclusions["repeated_exact_frame"] += len(duplicates) - 1
    selected.sort(key=lambda row: row["frame_order"])
    for row in selected:
        del row["invalid"], row["frame_order"]
    if len({row["sequence"] for row in selected}) != 8:
        raise ValueError("清理标注后未保留完整的八段采集序列")
    return selected, dict(exclusions)


def benchmark(output):
    import visdrone_mse_calibration_size as local
    from visdrone_external_eval import load_calibrations, output_lock, run_external
    from visdrone_external_overlap import audit_overlap

    data = output / "source"
    data.mkdir(exist_ok=True)
    status_file = output / "pipeline_status.json"
    calibration_root = STAGE / "artifacts" / "visdrone_mse_calibration_size"
    calibrations = [calibration_root / name for name in CALIBRATIONS]

    with output_lock(output):
        stage = "preflight"
        try:
            write_json(status_file, {"status": "running", "stage": stage})
            load_calibrations(calibrations, local.verify_bundle())
            if (str(local.torch.__version__) != "2.10.0+cu128" or local.torchvision.__version__ != "0.25.0+cu128"
                    or local.core.ultralytics.__version__ != "8.4.142"):
                raise RuntimeError("本机 PyTorch、torchvision 或 Ultralytics 版本与冻结实验不符")
            if not local.torch.cuda.is_available() or "RTX 5060" not in local.torch.cuda.get_device_name(0):
                raise RuntimeError("未找到现有实验使用的 RTX 5060 CUDA 环境")
            if not any(data.iterdir()) and shutil.disk_usage(output).free < 20 * (1024 ** 3):
                raise ValueError("首次运行需要至少 20 GiB 可用空间，用于下载、解压和预测缓存")
            stage = "download"
            write_json(status_file, {"status": "running", "stage": stage})
            image_zip, label_zip = data / "auair2019data.zip", data / "auair2019annotations.zip"
            with requests.Session() as session:
                get_release(session, label_zip, LABELS_ID, LABELS_BYTES, verify_labels)
                get_release(session, image_zip, FRAMES_ID, FRAMES_BYTES, verify_frames)
            stage = "cohort"
            write_json(status_file, {"status": "running", "stage": stage})
            try:
                cohort, exclusions = prepare_cohort(image_zip, label_zip, data)
            except BadZipFile:
                quarantine_zip(image_zip)
                raise
            source = {
                "dataset": "AU-AIR 2019 v1.0", "release_page": SOURCE, "paper": PAPER,
                "labels_sha256": LABELS_SHA, "frames_zip_central_directory_sha256": CENTRAL_SHA,
                "location": LOCATION, "visdrone_source": VISDRONE,
                "scene_scope": "One external road intersection, eight repeated recording sequences.",
                "policy": "All published labeled frames after malformed-box and exact-duplicate handling. Other classes out of scope.",
                "source_frames": COUNT, "cohort_frames": len(cohort), "exclusions": exclusions,
                "sequences": dict(Counter(row["sequence"] for row in cohort)), "visdrone_ids": CLASS_MAP,
            }
            write_json(output / "source_report.json", source)
            stage = "overlap"
            write_json(status_file, {"status": "running", "stage": stage})
            overlap_report = output / "overlap_report.json"
            initial_report = output / "overlap_report.before_pair_review.json"
            if overlap_report.is_file() and not initial_report.exists():
                previous = json.loads(overlap_report.read_bytes())
                if previous.get("status") == "failed" and "review_code_sha256" not in previous:
                    write_json(initial_report, previous)
            cohort = audit_overlap(cohort, output, reviewed_pairs=REVIEWED_IMAGE_PAIRS)
            write_json(output / "cohort.json", cohort)
            stage = "evaluation"
            write_json(status_file, {"status": "running", "stage": stage, "images": len(cohort)})
            print(f"外部测试集通过筛查，{len(cohort):,} 张图，开始在本地运行 7 个配置。", flush=True)
            report = run_external(cohort, calibrations, output / "evaluation",
                                  evaluated_categories=tuple(CLASS_MAP.values()))
            write_json(status_file, {"status": "completed", "images": report["images"],
                                    "result": str(output / "evaluation" / "result.json")})
            print(f"实验完成。结果：{output / 'evaluation' / 'result.json'}", flush=True)
        except BaseException as error:
            write_json(status_file, {"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                    "stage": stage, "error_type": type(error).__name__, "error": str(error)})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Directory for downloads, checks and resumable results")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"工作目录：{output}", flush=True)
    benchmark(output)


if __name__ == "__main__":
    main()
