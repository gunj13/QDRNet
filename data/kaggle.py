"""Locate the attached Kaggle datasets and link the APTOS split into data/raw/."""
import os
from pathlib import Path
import re

import pandas as pd

SPLITS = {"train": ("train.csv", "train_images", 2930),
          "val": ("valid.csv", "val_images", 366),
          "test": ("test.csv", "test_images", 366)}
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".gif", ".bmp"}

def image_dir(base):
    if not base.is_dir():
        return None
    for d, _, fs in os.walk(base):
        if any(Path(f).suffix.lower() == ".png" for f in fs):
            return Path(d)
    return None


def find_aptos(input_dir):
    found = []
    for d, dirs, fs in os.walk(input_dir):
        names = {f.lower(): f for f in fs}
        train_csv = names.get("train.csv", names.get("train_1.csv"))
        if not train_csv or "valid.csv" not in names or "test.csv" not in names:
            continue
        base = Path(d)
        csvs = {"train": base / train_csv, "val": base / names["valid.csv"],
                "test": base / names["test.csv"]}
        imgs = {s: image_dir(base / row[1]) for s, row in SPLITS.items()}
        if all(imgs.values()) and all(len(pd.read_csv(csvs[s])) == SPLITS[s][2] for s in SPLITS):
            found.append((csvs, imgs))
    # Prior notebook output may contain symlinked duplicate split paths.
    # Prefer the actual named dataset when there is exactly one such match.
    named = [pair for pair in found if "mariaherrerot" in str(pair[0]["train"])
             and "notebooks" not in pair[0]["train"].parts]
    if len(named) == 1:
        found = named
    if len(found) != 1:
        raise RuntimeError(f"Expected exactly one paper APTOS split (2930/366/366), found {len(found)}. Attach mariaherrerot/aptos2019 and remove duplicate input copies.")
    return found[0]


def link_once(src, dst):
    if dst.is_symlink():
        assert dst.resolve() == src.resolve(), f"Different source already linked: {dst}"
    elif dst.exists():
        raise RuntimeError(f"Refusing to overwrite {dst}")
    else:
        dst.symlink_to(src, target_is_directory=src.is_dir())


def prepare_aptos(input_dir, code_dir):
    csvs, image_dirs = find_aptos(input_dir)
    frames = {s: pd.read_csv(csvs[s], dtype={"id_code": str}) for s in SPLITS}
    ids = set()
    for s, df in frames.items():
        assert {"id_code", "diagnosis"}.issubset(df.columns)
        assert not df.id_code.duplicated().any() and not (set(df.id_code) & ids), f"Duplicate image IDs: {s}"
        assert set(df.diagnosis) <= set(range(5)), f"Invalid grade in {s}"
        assert all((image_dirs[s] / (i + ".png")).is_file() for i in df.id_code), f"Missing image in {s}"
        ids |= set(df.id_code)
        print(s, len(df), df.diagnosis.value_counts().sort_index().to_dict(), image_dirs[s])
    target = code_dir / "data/raw/APTOS"
    target.mkdir(parents=True, exist_ok=True)
    for s, (csv_name, folder, _) in SPLITS.items():
        link_once(csvs[s], target / csv_name)
        link_once(image_dirs[s], target / folder)
    return csvs, image_dirs, frames


def find_idrid_test(input_dir):
    ims, masks = {}, {}
    for d, _, fs in os.walk(input_dir):
        for f in fs:
            stem, ext = Path(f).stem.lower(), Path(f).suffix.lower()
            if ext not in IMG_EXT:
                continue
            m = re.fullmatch(r"idrid_(\d{1,2})(?:_(ma|he|ex|se))?", stem)
            if not m or not 55 <= int(m.group(1)) <= 81:
                continue
            n = int(m.group(1))
            kind = m.group(2)
            path = Path(d) / f
            # Segmentation masks have explicit lesion suffixes. Grading copies may contain
            # duplicate original IDs: prefer the segmentation-original-image directory.
            if kind:
                key = (n, kind)
                if key in masks and masks[key] != path:
                    raise RuntimeError(f"Duplicate IDRiD mask {key}: {masks[key]}, {path}")
                masks[key] = path
            elif "original images" in str(path).lower() or "a. segmentation" in str(path).lower():
                if n in ims and ims[n] != path:
                    raise RuntimeError(f"Duplicate IDRiD original {n}")
                ims[n] = path
    assert set(ims) == set(range(55, 82)), f"Expected 27 IDRiD segmentation test images, got {len(ims)}. Attach aaryapatel98/indian-diabetic-retinopathy-image-dataset."
    assert all(any(k[1] == les for k in masks) for les in ("ma", "he", "ex", "se")), "Missing IDRiD lesion annotations."
    return ims, masks
