"""Benchmark the three VisDrone detectors (+ a tracker) on the street-camera dataset ntrThanh05/clips-tests-annotations.

The dataset has 202 MOTChallenge sequences (~10 FPS, 1920x1080) with 5 classes 0 bicycle, 1 car, 2 motorcycle, 3 bus,
4 truck. Its GT was made by yolo26n + BoT-SORT; 200 clips also have a manually reviewed gt.txt in reviewed-tracks/.

The detectors predict VisDrone ids 1-10, mapped to the dataset classes (pedestrian, people and both tricycles dropped):
    3 bicycle -> 0, 4 car -> 1, 5 van -> 1, 10 motor -> 2, 9 bus -> 3, 6 truck -> 4

Steps (from the project root):
    python -m src.evaluation.clips_bench desktop --data /path/to/clips-tests-annotations --out results/new_run
        runs the three COCO ONNX detectors with ByteTrack and DeepSORT on reviewed sequences, then evaluates.
    python -m src.evaluation.clips_bench detect --det yolo11m --data /path/to/clips-tests-annotations
    python -m src.evaluation.clips_bench track  --det yolo11m --tracker bytetrack --data ...
    python -m src.evaluation.clips_bench eval   --data ... [--gt reviewed|auto]

Outputs under --out (default results/clips):
    dets/<det>/<seq>.txt + timing.json          frame,-1,x,y,w,h,score,class (class 0-4)
    tracks/<det>/<tracker>/<seq>.txt + run_meta.json
    tables/det_<gt>.csv, tables/track_<gt>.csv, tables/track_<gt>_per_class.csv
"""
from __future__ import annotations

import argparse
import configparser
import json
import os
import shutil
import sys
import time
from contextlib import ExitStack, closing
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CLASSES = ["bicycle", "car", "motorcycle", "bus", "truck"]
VISDRONE_TO_CLIPS = {3: 0, 4: 1, 5: 1, 10: 2, 9: 3, 6: 4}


def log(msg: str, level: int = 0) -> None:
    print("    " * level + ("[+] " if level == 0 else "[-] ") + msg, flush=True)


# ----------------------------------------------------------------------------------------------- dataset
class Seq:
    def __init__(self, root: Path, directory: Path):
        p = configparser.ConfigParser()
        p.read(directory / "seqinfo.ini")
        s = p["Sequence"]
        self.name = directory.name
        self.dir = directory
        self.width, self.height = int(s["imWidth"]), int(s["imHeight"])
        self.frame_rate = int(float(s.get("frameRate", 10)))
        self.images = sorted((directory / s.get("imDir", "img1")).glob("*" + s.get("imExt", ".jpg")))
        self.length = len(self.images)
        self.expected_length = int(s["seqLength"])
        if self.length != self.expected_length:
            log(f"{self.name}: seqLength={s['seqLength']} but {self.length} images", 1)
        reviewed = root / "reviewed-tracks" / "sequences" / self.name / "gt" / "gt.txt"
        self.reviewed_gt = reviewed if reviewed.is_file() else None
        self.auto_gt = directory / "gt" / "gt.txt"

    def gt_path(self, mode: str) -> Path | None:
        return self.auto_gt if mode == "auto" else self.reviewed_gt


def load_sequences(root: Path, names: list[str] | None) -> list[Seq]:
    dirs = sorted(p for p in (root / "sequences").iterdir() if p.is_dir())
    if names:
        dirs = [d for d in dirs if d.name in names]
    return [Seq(root, d) for d in dirs]


def load_table(path: Path, cols: int) -> np.ndarray:
    if path is None or not path.is_file() or path.stat().st_size == 0:
        return np.zeros((0, cols))
    t = np.loadtxt(path, delimiter=",", ndmin=2)
    return t[:, :cols]


def write_atomic(path: Path, lines: list[str]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(lines))
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------- detect
def map_classes(dets: np.ndarray) -> np.ndarray:
    """(N, 6) with VisDrone class -> same layout with class 0-4; unmapped classes dropped."""
    cls = dets[:, 5].astype(int)
    keep = np.isin(cls, list(VISDRONE_TO_CLIPS))
    out = dets[keep].copy()
    out[:, 5] = [VISDRONE_TO_CLIPS[c] for c in cls[keep]]
    return out


def cmd_detect(args) -> None:
    import torch
    from src.detectors import build_detector

    seqs = load_sequences(args.data, args.seqs)
    out_dir = args.out / "dets" / args.det
    out_dir.mkdir(parents=True, exist_ok=True)
    detector = build_detector(args.det, weights=args.weights, device=args.device, conf=args.conf)
    cuda = args.device.startswith("cuda")
    total = sum(s.length for s in seqs)
    log(f"{args.det}: {len(seqs)} sequences, {total} frames -> {out_dir}")

    warm = [img for s in seqs for img in s.images][:args.warmup]
    for img in warm:
        detector.predict(cv2.imread(str(img)))

    t_start = time.perf_counter()
    per_seq, all_ms, decode_s = {}, [], 0.0
    for s in seqs:
        cache = out_dir / f"{s.name}.txt"
        if cache.is_file() and not args.force:
            log(f"{s.name}: cached, skipped", 1)
            continue
        lines, ms = [], []
        for frame, img_path in enumerate(s.images, 1):
            t0 = time.perf_counter()
            image = cv2.imread(str(img_path))
            decode_s += time.perf_counter() - t0
            if image is None:
                raise FileNotFoundError(img_path)
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            dets = detector.predict(image)
            if cuda:
                torch.cuda.synchronize()
            ms.append(1000 * (time.perf_counter() - t0))
            for x1, y1, x2, y2, sc, c in map_classes(dets):
                lines.append(f"{frame},-1,{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{sc:.5f},{int(c)}\n")
        write_atomic(cache, lines)
        all_ms += ms
        per_seq[s.name] = {"frames": s.length, "boxes": len(lines), "ms_per_frame": float(np.mean(ms)) if ms else None}
        log(f"{s.name}: {s.length} frames, {len(lines)} boxes, {per_seq[s.name]['ms_per_frame']:.1f} ms/frame", 1)

    wall = time.perf_counter() - t_start
    ms = np.asarray(all_ms) if all_ms else np.zeros(1)
    meta = {"det": args.det, **detector.describe(), "batch": 1, "warmup_frames": len(warm), "frames": len(all_ms),
            "ms_per_frame": float(ms.mean()), "ms_per_frame_median": float(np.median(ms)),
            "ms_per_frame_p95": float(np.percentile(ms, 95)), "fps_model": float(1000 / ms.mean()),
            "decode_seconds": decode_s, "wall_seconds": wall,
            "fps_wall": len(all_ms) / wall if wall else None,
            "gpu": torch.cuda.get_device_name(torch.device(args.device)) if cuda else "cpu",
            "torch": torch.__version__, "sequences": per_seq}
    (out_dir / "timing.json").write_text(json.dumps(meta, indent=2))
    log(f"Done {args.det}: {meta['ms_per_frame']:.1f} ms/frame model ({meta['fps_model']:.1f} FPS), "
        f"wall {wall / 60:.1f} min for {len(all_ms)} frames")


# ----------------------------------------------------------------------------------------------- track
def read_cache(path: Path) -> dict[int, np.ndarray]:
    t = load_table(path, 8)
    if not len(t):
        return {}
    f = t[:, 0].astype(int)
    d = np.c_[t[:, 2], t[:, 3], t[:, 2] + t[:, 4], t[:, 3] + t[:, 5], t[:, 6], t[:, 7] + 1]   # class 1-5 inside
    return {int(k): d[f == k] for k in np.unique(f)}


def cmd_track(args) -> None:
    from src.trackers import Tracker, load_config

    seqs = load_sequences(args.data, args.seqs)
    dets_dir = args.out / "dets" / args.det
    out_dir = args.out / "tracks" / args.det / args.tracker
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"{args.tracker} on {args.det}: {len(seqs)} sequences -> {out_dir}")
    empty = np.zeros((0, 6))
    meta, encoder = {"det": args.det, "tracker": args.tracker, "sequences": {}}, None
    for s in seqs:
        dets = read_cache(dets_dir / f"{s.name}.txt")
        cfg = load_config(args.tracker, frame_rate=s.frame_rate)
        tracker = Tracker(args.tracker, cfg, classes=(1, 2, 3, 4, 5), encoder=encoder)
        encoder = tracker.front_end.encoder
        lines, t0 = [], time.perf_counter()
        for frame in range(1, s.length + 1):
            image = cv2.imread(str(s.images[frame - 1])) if tracker.requires_image else None
            for x1, y1, x2, y2, tid, sc, c in tracker.update(dets.get(frame, empty), image):
                lines.append(f"{frame},{int(tid)},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{sc:.4f},{int(c) - 1},-1,-1\n")
        write_atomic(out_dir / f"{s.name}.txt", lines)
        meta["sequences"][s.name] = {"frames": s.length, "rows": len(lines), "wall_seconds": time.perf_counter() - t0,
                                     **{f"{k}_seconds": v for k, v in tracker.seconds.items()}}
        meta["config"] = tracker.config_dict()
    runs = meta["sequences"].values()
    frames = sum(r["frames"] for r in runs)
    meta["fps_tracker"] = frames / max(sum(r["association_seconds"] + r["front_end_seconds"] for r in runs), 1e-9)
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    log(f"Done: {meta['fps_tracker']:.1f} FPS tracker")


def cmd_desktop(args) -> None:
    """Use identical detections for both desktop trackers. Reset tracking state at each clip."""
    from importlib.util import find_spec

    from tracking_app.check import check
    from tracking_app.config import CCTV_MODELS, CCTV_TRACKERS, Settings
    from tracking_app.engine.schema import Frame, FrameMetadata
    from tracking_app.tracking import create_tracker
    from tracking_app.vehicle import create_detector

    issues = check(cctv=True)
    for package in ("pycocotools", "trackeval"):
        if find_spec(package) is None:
            issues.append(f"Missing evaluation package: {package}")
    if issues:
        raise SystemExit("\n".join(issues))
    seqs = [s for s in load_sequences(args.data, args.seqs) if s.reviewed_gt]
    if not seqs or (args.seqs and set(args.seqs) != {s.name for s in seqs}):
        raise SystemExit("No reviewed clips found or a requested clip is missing reviewed labels.")
    for s in seqs:
        if not s.length or s.length != s.expected_length or s.frame_rate <= 0:
            raise SystemExit(f"Missing frames or invalid frame rate in {s.name}")
    if args.out.exists():
        raise SystemExit(f"Choose a new output directory to avoid mixing runs: {args.out}")
    args.out.mkdir(parents=True)
    total = sum(s.length for s in seqs)
    log(f"Desktop COCO: {len(seqs)} reviewed clips, {total} frames per detector")

    for model_id in CCTV_MODELS:
        settings = Settings.from_dict({"vehicle_model": model_id})
        det_dir = args.out / "dets" / model_id
        det_dir.mkdir(parents=True)
        track_dirs = {key: args.out / "tracks" / model_id / key for key in CCTV_TRACKERS}
        for directory in track_dirs.values():
            directory.mkdir(parents=True)
        elapsed = dict.fromkeys(CCTV_TRACKERS, 0.)
        detection_ms = 0.
        with closing(create_detector(settings)) as detector:
            for seq in seqs:
                det_rows = []
                track_rows = {name: [] for name in CCTV_TRACKERS}
                with ExitStack() as stack:
                    trackers = {}
                    for name in CCTV_TRACKERS:
                        cfg = replace(settings, tracker=name, frame_rate=seq.frame_rate)
                        trackers[name] = stack.enter_context(closing(create_tracker(cfg)))
                    for index, path in enumerate(seq.images, 1):
                        image = cv2.imread(str(path))
                        if image is None:
                            raise ValueError(f"Unreadable frame: {path}")
                        frame = Frame(image, FrameMetadata(seq.name, index, (index - 1) / seq.frame_rate,
                                                           seq.width, seq.height))
                        result = detector.detect(frame)
                        detection_ms += result.latency_ms
                        for box in result.detections:
                            x, y, x2, y2 = box.bbox
                            det_rows.append(f"{index},-1,{x:.2f},{y:.2f},{x2-x:.2f},{y2-y:.2f},"
                                            f"{box.confidence:.5f},{box.class_id}\n")
                        for name, tracker in trackers.items():
                            start = time.perf_counter()
                            tracks = tracker.update(frame, result)
                            elapsed[name] += time.perf_counter() - start
                            for track in tracks.tracks:
                                x, y, x2, y2 = track.bbox
                                track_rows[name].append(f"{index},{track.track_id},{x:.2f},{y:.2f},{x2-x:.2f},"
                                                        f"{y2-y:.2f},{track.confidence:.4f},{track.class_id},-1,-1\n")
                write_atomic(det_dir / f"{seq.name}.txt", det_rows)
                for name, rows in track_rows.items():
                    write_atomic(track_dirs[name] / f"{seq.name}.txt", rows)
                log(f"{model_id}: {seq.name}, {seq.length} frames", 1)
        timing = {"frames": total, "conf": settings.confidence, "ms_per_frame": detection_ms / total,
                  "fps_model": 1000 * total / max(detection_ms, 1e-9)}
        write_atomic(det_dir / "timing.json", [json.dumps(timing, indent=2)])
        for name, directory in track_dirs.items():
            meta = {"det": model_id, "tracker": name, "track_threshold": settings.track_threshold,
                    "fps_tracker": total / max(elapsed[name], 1e-9)}
            write_atomic(directory / "run_meta.json", [json.dumps(meta, indent=2)])
    cmd_eval(args)


# ----------------------------------------------------------------------------------------------- eval
def det_metrics(seqs: list[Seq], mode: str, dets_dir: Path) -> dict:
    """COCO mAP over all frames of the sequences; each (sequence, frame) is one image."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images, anns, results = [], [], []
    for s in seqs:
        gt = load_table(s.gt_path(mode), 9)
        dt = load_table(dets_dir / f"{s.name}.txt", 8)
        base = len(images)
        images += [{"id": base + f, "width": s.width, "height": s.height} for f in range(1, s.length + 1)]
        for f, _, x, y, w, h, _, c, *_ in gt:
            anns.append({"id": len(anns) + 1, "image_id": base + int(f), "category_id": int(c), "bbox": [x, y, w, h],
                         "area": w * h, "iscrowd": 0})
        for f, _, x, y, w, h, sc, c in dt:
            results.append({"image_id": base + int(f), "category_id": int(c), "bbox": [x, y, w, h], "score": sc})
    coco = COCO()
    coco.dataset = {"images": images, "annotations": anns,
                    "categories": [{"id": i, "name": n} for i, n in enumerate(CLASSES)]}
    coco.createIndex()
    if not results:
        return {"mAP50": 0.0, "mAP50_95": 0.0}
    ev = COCOeval(coco, coco.loadRes(results), "bbox")
    ev.params.maxDets = [1, 10, 300]
    ev.evaluate(); ev.accumulate()
    # summarize() hard-codes maxDets=100 for AP, so read the arrays at maxDets=300 (last index) directly
    p = ev.eval["precision"]                     # T x R x K x A x M
    r = ev.eval["recall"]                        # T x K x A x M

    def mean_valid(a):
        return 100 * float(a[a > -1].mean()) if (a > -1).any() else 0.0

    row = {"mAP50_95": mean_valid(p[:, :, :, 0, -1]), "mAP50": mean_valid(p[0, :, :, 0, -1]),
           "AR300": mean_valid(r[:, :, 0, -1])}
    for k, name in enumerate(CLASSES):
        pk = p[0, :, k, 0, -1]
        row[f"AP50_{name}"] = 100 * float(pk[pk > -1].mean()) if (pk > -1).any() else None
    return row


def cmd_eval(args) -> None:
    from src.evaluation.eval_track import class_row, mean_row, run_trackeval, write_mot, write_csv

    seqs = [s for s in load_sequences(args.data, args.seqs) if s.gt_path(args.gt) is not None]
    log(f"Eval on {len(seqs)} sequences with {args.gt} GT")
    tables = args.out / "tables"
    det_rows = []
    for det_dir in sorted(p for p in (args.out / "dets").iterdir() if p.is_dir()):
        if args.det and det_dir.name not in args.det:
            continue
        timing = json.loads((det_dir / "timing.json").read_text()) if (det_dir / "timing.json").is_file() else {}
        row = {"det": det_dir.name, **det_metrics(seqs, args.gt, det_dir),
               "ms_per_frame": timing.get("ms_per_frame"), "fps_model": timing.get("fps_model"),
               "wall_min": timing["wall_seconds"] / 60 if timing.get("wall_seconds") is not None else None}
        det_rows.append(row)
        log(f"{det_dir.name}: mAP50 {row['mAP50']:.2f}  mAP50-95 {row['mAP50_95']:.2f}", 1)
    det_cols = ["det", "mAP50", "mAP50_95", "AR300"] + [f"AP50_{c}" for c in CLASSES] + ["ms_per_frame", "fps_model", "wall_min"]
    write_csv(tables / f"det_{args.gt}.csv", det_rows, det_cols)

    runs = [p for p in sorted((args.out / "tracks").glob("*/*")) if (p / "run_meta.json").is_file()
            and (not args.det or p.parent.name in args.det)]
    if not runs:
        return
    labels = [f"{p.parent.name}__{p.name}" for p in runs]
    work = args.out / "trackeval_work"
    shutil.rmtree(work, ignore_errors=True)
    lengths = {}
    for s in seqs:
        lengths[s.name] = s.length
        gt = load_table(s.gt_path(args.gt), 9)
        gt = gt[gt[:, 1] >= 0]                                  # rows with id -1 are not tracks
        # TrackEval requires a track ID to occur at most once per frame and class.
        # Keep the first annotation when reviewed GT contains a duplicate ID;
        # detection metrics above still use every original annotation.
        if len(gt):
            _, first = np.unique(gt[:, [0, 1, 7]], axis=0, return_index=True)
            if len(first) < len(gt):
                log(f"{s.name}: skipped {len(gt) - len(first)} duplicate frame/ID/class row(s) for tracking", 1)
                gt = gt[np.sort(first)]
        for k, name in enumerate(CLASSES):
            write_mot(work / "gt" / name / f"{s.name}.txt", gt[gt[:, 7] == k])
        for run, label in zip(runs, labels):
            res = load_table(run / f"{s.name}.txt", 10)
            for k, name in enumerate(CLASSES):
                write_mot(work / "trackers" / name / label / "data" / f"{s.name}.txt", res[res[:, 7] == k])
    per_class = {l: [] for l in labels}
    for name in CLASSES:
        results = run_trackeval(work, name, labels, lengths, args.cores)
        for run, label in zip(runs, labels):
            per_class[label].append({"det": run.parent.name, "tracker": run.name, "class": name,
                                     **class_row(results[label])})
    mean_rows = []
    for run, label in zip(runs, labels):
        meta = json.loads((run / "run_meta.json").read_text())
        m = {"det": run.parent.name, "tracker": run.name, **mean_row(per_class[label]),
             "fps_tracker": meta.get("fps_tracker")}
        mean_rows.append(m)
        log(f"{label}: HOTA {m['HOTA']:.2f}  MOTA {m['MOTA']:.2f}  IDF1 {m['IDF1']:.2f}  IDSW {m['IDSW']}", 1)
    pct = ["HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1", "IDP", "IDR", "MT%", "ML%"]
    cnt = ["IDSW", "Frag", "FP", "FN", "GT_Dets", "GT_IDs"]
    write_csv(tables / f"track_{args.gt}.csv", mean_rows, ["det", "tracker"] + pct + cnt + ["classes", "fps_tracker"])
    write_csv(tables / f"track_{args.gt}_per_class.csv", [r for l in labels for r in per_class[l]],
              ["det", "tracker", "class"] + pct + cnt)
    shutil.rmtree(work, ignore_errors=True)
    log(f"Tables in {tables}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["detect", "track", "eval", "desktop"]:
        p = sub.add_parser(name)
        p.add_argument("--data", type=Path, required=True, help="root of clips-tests-annotations")
        p.add_argument("--out", type=Path, required=name == "desktop", default=ROOT / "results" / "clips")
        p.add_argument("--seqs", nargs="+", help="only these sequences")
        if name == "desktop":
            p.set_defaults(gt="reviewed", cores=1, det=None)
        elif name == "detect":
            p.add_argument("--det", required=True)
            p.add_argument("--weights")
            p.add_argument("--conf", type=float, default=0.05)
            p.add_argument("--device", default="cuda:0")
            p.add_argument("--warmup", type=int, default=30)
            p.add_argument("--force", action="store_true", help="recompute existing caches")
        elif name == "track":
            p.add_argument("--det", required=True)
            p.add_argument("--tracker", default="bytetrack")
        else:
            p.add_argument("--gt", choices=["reviewed", "auto"], default="reviewed")
            p.add_argument("--det", nargs="+")
            p.add_argument("--cores", type=int, default=8)
    args = ap.parse_args()
    {"detect": cmd_detect, "track": cmd_track, "eval": cmd_eval, "desktop": cmd_desktop}[args.cmd](args)


if __name__ == "__main__":
    main()
