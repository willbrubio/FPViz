#!/usr/bin/env python3
"""Build a Traces Please label pack from a folder of RWD fiber photometry recordings.

The pack is a folder of pre-cut 5-minute windows plus a manifest. Lab members open it
in the Traces Please game, and the game writes their labels into the pack's labels/ folder.
Keep the pack in Box so labels from everyone sync to one place.

    python make_label_pack.py SOURCE_FOLDER PACK_FOLDER [options]

Example (PowerShell):

    python game\\make_label_pack.py `
        "C:\\Users\\william.b\\Box\\Kravitz Lab Box Drive\\Photometry_QC_Data" `
        "C:\\Users\\william.b\\Box\\Kravitz Lab Box Drive\\Photometry_QC_Data\\Photometry_QC_LabelPack\\v1"

SOURCE_FOLDER has one subfolder per sensor (GCaMP8f, GrabDA3m, ...). Every file named
Fluorescence.csv below it is used. Processed, unaligned and video files are ignored.
Reading a Box Drive folder downloads the files it reads (only the Fluorescence.csv files).

Requires Python 3.8+ and numpy.
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BUILDER_VERSION = "1.0"
MANIFEST_COLUMNS = ["window_id", "path", "sensor", "recording", "channel", "signal_nm",
                    "t_start_s", "t_end_s", "fs_hz", "n_samples", "overlap"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", type=Path, help="folder with one subfolder per sensor")
    p.add_argument("pack", type=Path, help="new folder to write the pack into, e.g. ...\\Photometry_QC_LabelPack\\v1")
    p.add_argument("--per-sensor", type=int, default=250, help="windows to sample from each sensor folder (default 250)")
    p.add_argument("--overlap", type=int, default=100, help="windows every rater labels, for agreement (default 100)")
    p.add_argument("--window", type=float, default=300, help="window length in seconds (default 300)")
    p.add_argument("--fs", type=float, default=20, help="downsample to about this rate in Hz (default 20)")
    p.add_argument("--min-coverage", type=float, default=0.8, help="skip windows with less of their expected samples (default 0.8)")
    p.add_argument("--name", default="Fluorescence.csv", help="recording file name to look for (default Fluorescence.csv)")
    p.add_argument("--seed", type=int, default=1, help="random seed, so the same inputs give the same pack (default 1)")
    p.add_argument("--version", help="pack version label (default: the pack folder's name)")
    p.add_argument("--dry-run", action="store_true", help="count windows only; write nothing")
    return p.parse_args()


# ---------- reading recordings ----------

def read_table(path):
    """Return (header, rows) for an RWD export (JSON settings line, then a CSV header) or a plain CSV."""
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        line = f.readline()
        while line and (not line.strip() or line.lstrip().startswith("{")):
            line = f.readline()
        header = [h.strip() for h in line.strip().split(",")]
        rows = list(csv.reader(f))
    return header, rows


def column(rows, i):
    out = np.full(len(rows), np.nan)
    for k, r in enumerate(rows):
        if i < len(r):
            v = r[i].strip()
            if v:
                try:
                    out[k] = float(v)
                except ValueError:
                    pass
    return out


def find_channels(header):
    """RWD: CHn-410 is each fiber's reference; every other CHn-xxx column is a signal.
    Plain CSV: Time, Fluorescence, Isosbestic."""
    lower = [h.lower() for h in header]
    fibers = defaultdict(dict)
    for i, h in enumerate(header):
        m = re.fullmatch(r"CH(\d+)-(\d{3})", h, re.I)
        if m:
            fibers[m.group(1)][m.group(2)] = i
    channels = []
    if fibers:
        if "timestamp" not in lower:
            return None, []
        for num in sorted(fibers, key=int):
            waves = fibers[num]
            if "410" not in waves:
                continue
            signals = sorted(w for w in waves if w != "410")
            for w in signals:
                name = f"CH{num}-{w}" if len(signals) > 1 else f"CH{num}"
                channels.append((name, w, waves[w], waves["410"]))
        return lower.index("timestamp"), channels
    if "time" in lower and "fluorescence" in lower:
        ref = "isosbestic" if "isosbestic" in lower else "isobestic" if "isobestic" in lower else None
        if ref:
            return lower.index("time"), [("CH1", "", lower.index("fluorescence"), lower.index(ref))]
    return None, []


def load_channels(path):
    """Yield (channel, signal_nm, t_seconds, signal, reference, fs) for each channel of a recording."""
    header, rows = read_table(path)
    ti, channels = find_channels(header)
    if ti is None or not channels:
        raise ValueError("no photometry columns (expected CHn-410 / CHn-470, or Time, Fluorescence, Isosbestic)")
    t_all = column(rows, ti)
    for name, wave, si, ri in channels:
        t, s, r = t_all, column(rows, si), column(rows, ri)
        ok = np.isfinite(t) & np.isfinite(s) & np.isfinite(r)
        t, s, r = t[ok], s[ok], r[ok]
        if len(t) < 100:
            continue
        dt = float(np.median(np.diff(t[:5000])))
        if dt > 1:          # RWD TimeStamp is in milliseconds
            t, dt = t / 1000.0, dt / 1000.0
        if dt <= 0:
            continue
        yield name, wave, t - t[0], s, r, 1.0 / dt


def windows_of(t, fs, length, min_coverage):
    """Start/end sample indices of each full-enough window."""
    expected = length * fs
    out = []
    for w in range(int(math.ceil(t[-1] / length)) if len(t) else 0):
        a, b = np.searchsorted(t, [w * length, (w + 1) * length])
        if b - a >= min_coverage * expected:
            out.append((w * length, int(a), int(b)))
    return out


def downsample(t, s, r, fs, target):
    k = int(round(fs / target)) if fs > target * 1.25 else 1
    if k <= 1:
        return t, s, r, fs
    n = len(t) // k * k
    mean = lambda x: x[:n].reshape(-1, k).mean(axis=1)
    return mean(t), mean(s), mean(r), fs / k


# ---------- building the pack ----------

def main():
    args = parse_args()
    src = args.source.resolve()
    pack = args.pack.resolve()
    if not src.is_dir():
        sys.exit(f"Source folder not found: {src}")
    if (pack / "manifest.csv").exists() and not args.dry_run:
        sys.exit(f"{pack} already holds a pack. Labels point at its windows, so build a new version "
                 f"(for example ...\\v2) instead of overwriting it.")
    rng = random.Random(args.seed)

    files = sorted(p for p in src.rglob("*") if p.is_file() and p.name.lower() == args.name.lower())
    print(f"Found {len(files)} {args.name} files under {src}")
    log, candidates = [], []          # candidate: (sensor, recording, channel, wave, t_start, path)
    for n, path in enumerate(files, 1):
        rel = path.relative_to(src)
        sensor = rel.parts[0] if len(rel.parts) > 1 else "unsorted"
        recording = rel.parent.as_posix()
        try:
            found = 0
            for name, wave, t, s, r, fs in load_channels(path):
                for t0, a, b in windows_of(t, fs, args.window, args.min_coverage):
                    candidates.append((sensor, recording, name, wave, t0, path))
                    found += 1
            log.append(f"ok\t{recording}\t{found} windows")
        except Exception as e:  # keep going; one bad file should not stop the pack
            log.append(f"skipped\t{recording}\t{e}")
        print(f"\r  scanned {n}/{len(files)}", end="", flush=True)
    print()

    by_sensor = defaultdict(lambda: defaultdict(list))
    for c in candidates:
        by_sensor[c[0]][c[1] + "|" + c[2]].append(c)
    chosen = []
    for sensor in sorted(by_sensor):
        groups = list(by_sensor[sensor].values())
        for g in groups:
            rng.shuffle(g)
        rng.shuffle(groups)
        picked = []
        # round-robin across recordings so no single session dominates a sensor
        while len(picked) < args.per_sensor and any(groups):
            for g in groups:
                if g and len(picked) < args.per_sensor:
                    picked.append(g.pop())
        chosen += picked
        total = sum(len(v) for v in by_sensor[sensor].values()) + len(picked)
        print(f"  {sensor:<12} {len(by_sensor[sensor]):>4} recordings/channels  {total:>6} windows  -> {len(picked)} chosen")

    # shared overlap block, split across sensors in proportion to their share of the pack
    overlap = set()
    if chosen and args.overlap > 0:
        per = defaultdict(list)
        for i, c in enumerate(chosen):
            per[c[0]].append(i)
        for sensor, idx in per.items():
            k = min(len(idx), round(args.overlap * len(idx) / len(chosen)))
            overlap.update(rng.sample(idx, k))
    print(f"{len(chosen)} windows chosen, {len(overlap)} shared by every rater")
    if args.dry_run:
        return

    (pack / "windows").mkdir(parents=True, exist_ok=True)
    (pack / "labels").mkdir(exist_ok=True)
    rows, by_file = [], defaultdict(list)
    for i, c in enumerate(chosen):
        by_file[c[5]].append((i, c))
    done = 0
    for path, items in by_file.items():
        data = {name: (wave, t, s, r, fs) for name, wave, t, s, r, fs in load_channels(path)}
        for i, (sensor, recording, name, wave, t0, _) in items:
            _, t, s, r, fs = data[name]
            a, b = np.searchsorted(t, [t0, t0 + args.window])
            tw, sw, rw, fsw = downsample(t[a:b] - t0, s[a:b], r[a:b], fs, args.fs)
            window_id = f"{recording}|{name}|{int(t0)}"
            rel = f"windows/{sensor}/{hashlib.sha1(window_id.encode()).hexdigest()[:12]}.csv"
            (pack / rel).parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(pack / rel, np.column_stack([tw, sw, rw]), fmt=["%.3f", "%.2f", "%.2f"],
                       delimiter=",", header="t,signal,reference", comments="")
            rows.append([window_id, rel, sensor, recording, name, wave or "", f"{t0:g}", f"{t0 + args.window:g}",
                         f"{fsw:.3f}", len(tw), 1 if i in overlap else 0])
            done += 1
            print(f"\r  wrote {done}/{len(chosen)} windows", end="", flush=True)
    print()
    rows.sort(key=lambda r: (r[2], r[0]))
    with open(pack / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(MANIFEST_COLUMNS)
        w.writerows(rows)

    counts = defaultdict(int)
    for r in rows:
        counts[r[2]] += 1
    meta = {
        "version": args.version or pack.name,
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "builder_version": BUILDER_VERSION,
        "source": str(src),
        "params": {k: getattr(args, k) for k in ("per_sensor", "overlap", "window", "fs", "min_coverage", "name", "seed")},
        "windows": len(rows),
        "overlap_windows": len(overlap),
        "windows_per_sensor": dict(counts),
    }
    (pack / "pack.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (pack / "build_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    (pack / "labels" / "README.txt").write_text(
        "Traces Please writes one CSV here per rater per shift (initials_date-time.csv).\n"
        "Do not edit or rename these files; merge them for analysis instead.\n", encoding="utf-8")
    print(f"Pack written to {pack}")


if __name__ == "__main__":
    main()
