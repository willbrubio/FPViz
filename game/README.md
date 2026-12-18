# Traces Please

A labeling game for fiber photometry quality control. Lab members label 5-minute windows as
**accept**, **flag** (borderline) or **reject**. The labels are for tuning the FPViz QC score
later, for example with regression and SHAP.

**Play:** [willbrubio.github.io/FPViz/game/traces-please.html](https://willbrubio.github.io/FPViz/game/traces-please.html) (preview, in Chrome or Edge)
After the pull request is merged, the game will also be at
[kravitzlab.github.io/FPViz/game/traces-please.html](https://kravitzlab.github.io/FPViz/game/traces-please.html).

Recordings and labels stay in Box. GitHub only serves the game page.

```
Box: Photometry_QC_Data/                 raw recordings (never changed)
        │  make_label_pack.py (run on a PC with Box Drive)
        ▼
Box: Photometry_QC_Data/Photometry_QC_LabelPack/v1/
        pack.json        version, settings, counts
        manifest.csv     one row per window
        windows/…        5-minute windows, downsampled to about 20 Hz
        labels/          the game writes one CSV per rater per shift here
```

## 1. Build a pack (once per version)

You need Python 3.8+ with numpy. Box Drive downloads each `Fluorescence.csv` as the script
reads it. Videos and processed files are skipped.

```powershell
python game\make_label_pack.py `
  "C:\Users\william.b\Box\Kravitz Lab Box Drive\Photometry_QC_Data" `
  "C:\Users\william.b\Box\Kravitz Lab Box Drive\Photometry_QC_Data\Photometry_QC_LabelPack\v1"
```

- Each top-level folder is a sensor (`GCaMP8f`, `GrabDA3m`, …). By default the script takes
  250 windows per sensor, spread across recordings so no single session dominates.
- 100 windows are marked `overlap`. Every rater labels these, which gives inter-rater
  agreement.
- Options: `--per-sensor`, `--overlap`, `--window`, `--fs`, `--seed`, and `--dry-run` to
  count windows without writing anything. Run with `--help` for the full list.
- The script refuses to overwrite an existing pack, because labels point at its window IDs.
  When you add recordings, build `v2` instead.

## 2. Label

1. Open the [game](https://willbrubio.github.io/FPViz/game/traces-please.html) in **Chrome
   or Edge**, or double-click `traces-please.html`.
2. Enter your initials and choose **Open label pack…**. Pick the `v1` folder in Box Drive
   and allow the browser to edit files there.
3. **Clock in.**
   - Shared windows come first. After that, you get the windows with the fewest labels from
     anyone.
   - You never get the same window twice.
   - About 1 mouse in 5 is a synthetic check with a known answer. These measure each rater's
     accuracy.
   - Each decision is saved straight away to `labels/<initials>_<date-time>.csv`, and Box
     syncs it.

With no pack open, **Clock in** starts a training shift with synthetic mice only.

## 3. Collect the labels

Every file in `labels/` has the same columns:

`pack_version, window_id, sensor, recording, channel, t_start_s, t_end_s, overlap, rater,
session, mode, source, label, rt_ms, tools, gold_label, credit, archetype, decided_at`

- Rows with `source = pack` are real windows.
- Rows with `source = synthetic` are the checks. `credit` scores them: 1 for an exact match,
  0.5 for one step off, 0 otherwise.
- `window_id` joins a label to `manifest.csv` and to the original recording.
- Initials **test** (any capitalization) are for trying things out. The game writes those
  labels to `labels/_test/`. They are left out of the merge below, don't count toward which
  windows need labels, and their windows come back for real raters.

```python
import pandas as pd, glob
labels = pd.concat(map(pd.read_csv, glob.glob(r"...\Photometry_QC_Data\Photometry_QC_LabelPack\v1\labels\*.csv")))  # skips labels\_test\
labels = labels[labels.rater.str.lower() != "test"]
```
