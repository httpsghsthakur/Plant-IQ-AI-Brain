"""Read and validate the bundle emitted by the PlantIQ from-scratch trainer."""

import hashlib
import json
from pathlib import Path

MODEL_FILE = "model.keras"
LABELS_FILE = "class_mapping.json"
MANIFEST_FILE = "provenance.json"
TRAINING_ORIGIN = "plantiq.from_scratch.v1"


def file_digest(path: Path) -> str:
    with path.open("rb") as artifact:
        return hashlib.file_digest(artifact, "sha256").hexdigest()


def write_provenance(directory: Path) -> None:
    manifest = {
        "training_origin": TRAINING_ORIGIN,
        "sha256": {name: file_digest(directory / name) for name in (MODEL_FILE, LABELS_FILE)},
    }
    (directory / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def read_bundle(directory: Path) -> tuple[Path, list[str], str]:
    """Reject missing metadata, unapproved origins, and changed artifacts."""
    manifest = json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("training_origin") != TRAINING_ORIGIN:
        raise ValueError("Image model does not have PlantIQ from-scratch provenance")
    expected = manifest.get("sha256")
    if not isinstance(expected, dict):
        raise ValueError("Image model bundle is missing artifact digests")
    for name in (MODEL_FILE, LABELS_FILE):
        if file_digest(directory / name) != expected.get(name):
            raise ValueError(f"Image model artifact differs from its manifest: {name}")

    mapping = json.loads((directory / LABELS_FILE).read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or set(mapping) != {str(index) for index in range(len(mapping))}:
        raise ValueError("Image classifier has an invalid class mapping")
    labels = [mapping[str(index)] for index in range(len(mapping))]
    if len(labels) < 2 or any(
        not isinstance(label, str) or not all(label.partition("___")[::2]) for label in labels
    ) or len(set(labels)) != len(labels):
        raise ValueError("Image classifier requires distinct crop and condition labels")
    return directory / MODEL_FILE, labels, expected[MODEL_FILE]
