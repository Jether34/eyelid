"""Fine-tune an offline MediaPipe-compatible detector in a Kaggle notebook.

Run this in a Kaggle Notebook with the public PASCAL VOC 2012 dataset attached.
The notebook creates a compatible Python 3.9 environment and can also download the dataset when run outside Kaggle.
"""

from __future__ import annotations

import os
import random
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"

import kagglehub
from tflite_model_maker import model_spec, object_detector


SEED = 23
EPOCHS = 5
DATASET = "gopalbhattrai/pascal-voc-2012-dataset"
random.seed(SEED)


def locate_voc(root: Path) -> tuple[Path, Path]:
    for image_dir in root.rglob("JPEGImages"):
        annotation_dir = image_dir.parent / "Annotations"
        if annotation_dir.is_dir() and any(annotation_dir.glob("*.xml")):
            return image_dir, annotation_dir
    raise FileNotFoundError(f"Could not find VOC JPEGImages/Annotations below {root}")


def normalize_voc_annotation(root: ET.Element) -> None:
    """Fill standard optional VOC fields missing from some Kaggle exports."""
    for obj in root.findall("object"):
        for tag, default in (("pose", "Unspecified"), ("truncated", "0"), ("difficult", "0")):
            if obj.find(tag) is None:
                ET.SubElement(obj, tag).text = default


def class_names(annotation_dir: Path) -> list[str]:
    names = set()
    for xml_path in annotation_dir.glob("*.xml"):
        for node in ET.parse(xml_path).findall("object/name"):
            if node.text:
                names.add(node.text.strip())
    return sorted(names)


def main() -> None:
    input_root = Path("/kaggle/input")
    try:
        image_dir, annotation_dir = locate_voc(input_root)
        print(f"Using attached Kaggle dataset: {input_root}")
    except FileNotFoundError:
        dataset_root = Path(kagglehub.dataset_download(DATASET))
        image_dir, annotation_dir = locate_voc(dataset_root)
    labels = class_names(annotation_dir)
    if not labels:
        raise RuntimeError("The Kaggle dataset contains no labeled VOC objects.")

    xml_files = sorted(annotation_dir.glob("*.xml"))
    random.shuffle(xml_files)
    split = max(1, int(len(xml_files) * 0.85))

    # Model Maker accepts PASCAL VOC folders; stage an explicit deterministic
    # train/validation split without modifying the Kaggle input dataset.
    staging = Path(tempfile.mkdtemp(prefix="field-measure-voc-"))
    try:
        staged = {}
        for part, files in (("train", xml_files[:split]), ("val", xml_files[split:])):
            images_out = staging / part / "JPEGImages"
            annotations_out = staging / part / "Annotations"
            images_out.mkdir(parents=True)
            annotations_out.mkdir(parents=True)
            for xml_path in files:
                tree = ET.parse(xml_path)
                root = tree.getroot()
                normalize_voc_annotation(root)
                filename_node = root.find("filename")
                image_name = filename_node.text if filename_node is not None else None
                candidates = [image_dir / image_name] if image_name else []
                candidates += [image_dir / f"{xml_path.stem}{ext}" for ext in (".jpg", ".jpeg", ".JPG", ".JPEG")]
                image_path = next((p for p in candidates if p.exists()), None)
                if image_path is None:
                    continue
                tree.write(annotations_out / xml_path.name, encoding="utf-8", xml_declaration=False)
                shutil.copy2(image_path, images_out / image_path.name)
            staged[part] = (images_out, annotations_out)

        label_map = {i + 1: name for i, name in enumerate(labels)}
        train_data = object_detector.DataLoader.from_pascal_voc(
            str(staged["train"][0]), str(staged["train"][1]), label_map=label_map
        )
        val_data = object_detector.DataLoader.from_pascal_voc(
            str(staged["val"][0]), str(staged["val"][1]), label_map=label_map
        )

        spec = model_spec.get("efficientdet_lite0")
        model = object_detector.create(
            train_data,
            model_spec=spec,
            batch_size=8,
            train_whole_model=True,
            epochs=EPOCHS,
            validation_data=val_data,
        )
        print("Validation metrics:", model.evaluate(val_data))
        output_dir = Path("/kaggle/working/field_measure_model")
        output_dir.mkdir(parents=True, exist_ok=True)
        model.export(export_dir=str(output_dir), tflite_filename="object_detector.tflite")
        (output_dir / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
        print(f"Model ready to download from Kaggle Output: {output_dir / 'object_detector.tflite'}")
    finally:
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    main()
