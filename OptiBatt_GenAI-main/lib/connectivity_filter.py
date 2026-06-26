"""Validity filter for generated designs — connectivity + battery-cell coverage.

Reuses the gen_samples_top connectivity logic (keep only the inlet->outlet-connected
component, turn floating regions black; `binary_closing(1)` to bridge hairline gaps,
matching basic_diffusion/scripts/clean_disconnected_channels.py) and adds the
battery-cell COVERAGE check from the gen_samples_top curation, with the per-type
thresholds LOWERED by 0.15 (drops degenerate dead-zone blobs that get a trivially
low ΔP, while staying more permissive than the strict gen_samples_top curation).

All masks are the diffusion CONDITION masks (demo/assets/masks/<Type>), in the design
frame (same frame as the generated samples) — NOT the CFD pressure masks.

Demo layout: condition masks at <ASSETS>/masks/<Type>/<name>.npy and the training
designs (used only for the novelty check) at <ASSETS>/training_designs/<Type>/*.png.
The notebook may override ASSETS / MASKS_DIR / DESIGNS_DIR before calling the filter.
"""
import numpy as np
from pathlib import Path
from scipy import ndimage
from PIL import Image

ASSETS = Path(__file__).resolve().parents[1] / "assets"
MASKS_DIR = ASSETS / "masks"
DESIGNS_DIR = ASSETS / "training_designs"

# gen_samples_top per-type battery-cover thresholds. COVER_DROP relaxes them slightly;
# set to 0.0 to use the exact gen_samples_top "valid" standard (recommended — lower
# values let through low-coverage dead-zone designs).
_COVER_BASE = {"Type_A": 0.82, "Type_B": 0.78, "Type_C": 0.80, "Type_D": 0.88, "Type_F": 0.75}
COVER_DROP = 0.0
COVER_LOWERED = {t: round(v - COVER_DROP, 3) for t, v in _COVER_BASE.items()}

# novelty / uniqueness thresholds (match experiments/.../novelty_and_score.py)
MEMO_L1_THRESH = 5.0     # novel: mean per-pixel L1 (uint8) to nearest training design >= this
UNIQUE_L1_THRESH = 5.0   # unique: 32x32 mean L1 to every kept survivor > this

# design-space containment: reject designs whose channel material spills outside
# (design_space | inlet | outlet) by more than this fraction of the channel area.
# Per-type, calibrated to the TRAINING leak max (A 1.5% B 0% C 6.5% D 0% F 0.3%) plus
# headroom — Type_C training genuinely leaks ~6%, so it gets a looser bound. Raise a
# type's value to admit more leak, lower it to be stricter.
LEAK_TOL = {"Type_A": 0.05, "Type_B": 0.03, "Type_C": 0.10, "Type_D": 0.03, "Type_F": 0.03}

_MASK_CACHE = {}
_TRAIN_CACHE = {}


def load_cond_masks(type_name):
    if type_name not in _MASK_CACHE:
        md = MASKS_DIR / type_name
        _MASK_CACHE[type_name] = {n: (np.load(md / f"{n}.npy") > 0.5)
                                  for n in ("battery_cells", "inlet", "outlet", "bolts", "design_space")}
    return _MASK_CACHE[type_name]


def load_training(type_name):
    if type_name not in _TRAIN_CACHE:
        pngs = sorted((DESIGNS_DIR / type_name).glob("*.png"))
        _TRAIN_CACHE[type_name] = np.stack(
            [np.array(Image.open(p).convert("L"), dtype=np.uint8) for p in pngs]).astype(np.int16)
    return _TRAIN_CACHE[type_name]


def clean_and_validate(img_u8, type_name):
    """Keep only the inlet->outlet-connected component (floating -> black) and check
    battery coverage. Returns (cleaned_u8, valid_bool, info)."""
    m = load_cond_masks(type_name)
    b = img_u8 >= 128
    bc = ndimage.binary_closing(b, iterations=1)
    lab, _ = ndimage.label(bc)
    il = set(np.unique(lab[m["inlet"]])) - {0}
    ol = set(np.unique(lab[m["outlet"]])) - {0}
    keep = il & ol
    if not keep:
        return np.zeros_like(img_u8), False, {"connected": False, "cover": 0.0}
    cleaned_bool = b & np.isin(lab, list(keep))
    cleaned = cleaned_bool.astype(np.uint8) * 255
    cover = float(cleaned_bool[m["battery_cells"]].sum() / max(1, int(m["battery_cells"].sum())))
    allowed = m["design_space"] | m["inlet"] | m["outlet"]
    leak = float((cleaned_bool & ~allowed).sum() / max(1, int(cleaned_bool.sum())))
    valid = cover >= COVER_LOWERED[type_name] and leak <= LEAK_TOL[type_name]
    return cleaned, bool(valid), {"connected": True, "cover": cover, "leak": leak}


def _small32(img_u8):
    return np.array(Image.fromarray(img_u8).resize((32, 32), Image.BOX), dtype=np.int16)


def filter_valid_unique_novel(designs_u8, type_name):
    """Run the full filter over a batch of raw designs (uint8 {0,255}).

    Returns (survivors_u8 (K,H,W) cleaned, stats dict). A survivor is:
      valid (connected + battery cover >= lowered threshold) AND novel (vs training)
      AND unique (vs already-kept survivors). Order is preserved.
    """
    training = load_training(type_name)
    survivors, kept_small = [], []
    n_conn = n_valid = n_novel = 0
    for d in designs_u8:
        cleaned, valid, info = clean_and_validate(d, type_name)
        if info["connected"]:
            n_conn += 1
        if not valid:
            continue
        n_valid += 1
        diff = np.abs(cleaned.astype(np.int16)[None] - training).reshape(len(training), -1).mean(1)
        if float(diff.min()) < MEMO_L1_THRESH:
            continue
        n_novel += 1
        s = _small32(cleaned)
        if kept_small:
            dmin = np.abs(s[None] - np.stack(kept_small)).reshape(len(kept_small), -1).mean(1).min()
            if float(dmin) <= UNIQUE_L1_THRESH:
                continue
        survivors.append(cleaned)
        kept_small.append(s)
    arr = np.stack(survivors) if survivors else np.empty((0, 256, 256), dtype=np.uint8)
    stats = {"n_raw": len(designs_u8), "n_connected": n_conn, "n_valid": n_valid,
             "n_novel": n_novel, "n_kept": len(survivors)}
    return arr, stats


def filter_incremental(designs_u8, type_name, kept_small, counts=None):
    """Stateful per-batch filter for the smart sampler. `kept_small` is a list of 32x32
    int16 fingerprints of already-accepted survivors; new survivors are appended to it so
    uniqueness is enforced ACROSS batches. Returns the list of new cleaned survivor images.
    Optional `counts` dict is incremented with n_connected/n_valid/n_novel.
    """
    training = load_training(type_name)
    new = []
    for d in designs_u8:
        cleaned, valid, info = clean_and_validate(d, type_name)
        if counts is not None and info["connected"]:
            counts["n_connected"] = counts.get("n_connected", 0) + 1
        if not valid:
            continue
        if counts is not None:
            counts["n_valid"] = counts.get("n_valid", 0) + 1
        diff = np.abs(cleaned.astype(np.int16)[None] - training).reshape(len(training), -1).mean(1)
        if float(diff.min()) < MEMO_L1_THRESH:
            continue
        if counts is not None:
            counts["n_novel"] = counts.get("n_novel", 0) + 1
        s = _small32(cleaned)
        if kept_small:
            dmin = np.abs(s[None] - np.stack(kept_small)).reshape(len(kept_small), -1).mean(1).min()
            if float(dmin) <= UNIQUE_L1_THRESH:
                continue
        new.append(cleaned)
        kept_small.append(s)
    return new
