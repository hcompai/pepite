"""Download ScreenSpot-v2 and ScreenSpot-Pro from the Hugging Face Hub and write the parquet
files that the clients read.

Sources:
  ScreenSpot-v2   OS-Copilot/ScreenSpot-v2: three annotation files and one zip of screenshots;
                  boxes are [x, y, width, height] in pixels.
  ScreenSpot-Pro  likaixin/ScreenSpot-Pro: one annotation file per application and the
                  screenshots; boxes are [left, top, right, bottom] in pixels.

Both downloads are pinned to a revision. For ScreenSpot-v2 it is the first release (November
2024), whose annotations the paper's numbers were measured on; the maintainers later corrected
14 desktop boxes and one instruction. For ScreenSpot-Pro it is the revision of March 2026.

The copy of ScreenSpot-v2 behind the paper's numbers stored every screenshot as a JPEG file of
quality 75, and the script does the same. --release-encoding keeps the released files instead,
which are mostly PNG; Holo-3.1-4B with PéPITE then scores 0.8 points lower.

Output: <out>/ssv2/{desktop,mobile,web}.parquet and <out>/sspro/<application>_<platform>.parquet,
one row per item, with the screenshot file's bytes and the box as [left, top, right, bottom]
in fractions of the image size. The downloads take about 1.3 GB and 6 GB.

Usage:
  python prepare_data.py --out data [--dataset ssv2|sspro] [--release-encoding]
"""

import argparse
import glob
import io
import json
import os
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

SSV2 = {"repo_id": "OS-Copilot/ScreenSpot-v2", "revision": "499bf6428289fb22fe8a2ca8d04585bfc805e435", "repo_type": "dataset"}
SSPRO = {"repo_id": "likaixin/ScreenSpot-Pro", "revision": "210e78d3844251110bff86c95835ebd37a6930fa", "repo_type": "dataset"}


def write(rows: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    print(f"wrote {path}: {len(rows)} items")


def prepare_ssv2(out: str, release_encoding: bool) -> None:
    with zipfile.ZipFile(hf_hub_download(filename="screenspotv2_image.zip", **SSV2)) as z:
        members = {os.path.basename(name): name for name in z.namelist() if not name.endswith("/")}
        for split in ("desktop", "mobile", "web"):
            with open(hf_hub_download(filename=f"screenspot_{split}_v2.json", **SSV2)) as f:
                items = json.load(f)
            rows = []
            for it in items:
                image = z.read(members[it["img_filename"]])
                img = Image.open(io.BytesIO(image))
                width, height = img.size
                if not release_encoding:
                    buf = io.BytesIO()
                    img.convert("RGB").save(buf, format="JPEG", quality=75)
                    image = buf.getvalue()
                x, y, w, h = it["bbox"]
                rows.append({"image": image, "instruction": it["instruction"],
                             "bbox": [x / width, y / height, (x + w) / width, (y + h) / height],
                             "data_type": it["data_type"], "data_source": it["data_source"],
                             "file_name": it["img_filename"]})
            write(rows, os.path.join(out, "ssv2", f"{split}.parquet"))


def prepare_sspro(out: str, release_encoding: bool) -> None:
    root = snapshot_download(allow_patterns=["annotations/*.json", "images/*"], **SSPRO)
    for path in sorted(glob.glob(os.path.join(root, "annotations", "*.json"))):
        with open(path) as f:
            items = json.load(f)
        rows = []
        for it in items:
            with open(os.path.join(root, "images", it["img_filename"]), "rb") as f:
                image = f.read()
            width, height = it["img_size"]
            left, top, right, bottom = it["bbox"]
            rows.append({"row_id": it["id"], "image": image, "instruction": it["instruction"],
                         "bbox": [left / width, top / height, right / width, bottom / height],
                         "data_type": it["ui_type"], "data_source": it["platform"], "file_name": it["img_filename"],
                         "bucket": it["application"], "group": it["group"]})
        write(rows, os.path.join(out, "sspro", os.path.basename(path).replace(".json", ".parquet")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data")
    ap.add_argument("--dataset", choices=["ssv2", "sspro"], action="append", help="default: both")
    ap.add_argument("--release-encoding", action="store_true", help="keep ScreenSpot-v2's released screenshot files")
    args = ap.parse_args()
    for dataset in args.dataset or ["ssv2", "sspro"]:
        {"ssv2": prepare_ssv2, "sspro": prepare_sspro}[dataset](args.out, args.release_encoding)


if __name__ == "__main__":
    main()
