"""Check an existing Qwen3 DSL export's integrity, not its OV compatibility."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys


class PackageError(ValueError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise PackageError("expected a lowercase SHA-256 digest")
    return value


def package_file(root, name):
    if not isinstance(name, str) or "\\" in name or ":" in name:
        raise PackageError(f"invalid package path: {name!r}")
    relative = PurePosixPath(name)
    if relative.is_absolute() or str(relative) != name or ".." in relative.parts:
        raise PackageError(f"invalid package path: {name!r}")
    path = root.joinpath(*relative.parts)
    if any(parent.is_symlink() for parent in (path, *path.parents) if parent != root):
        raise PackageError(f"symlinks are not accepted: {name}")
    if not path.is_file():
        raise PackageError(f"missing regular file: {name}")
    return path


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise PackageError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def check_package(package, metadata_sha256):
    root = Path(package).resolve(strict=True)
    metadata = package_file(root, "metadata.json")
    metadata_bytes = metadata.read_bytes()
    if hashlib.sha256(metadata_bytes).hexdigest() != checked_digest(metadata_sha256):
        raise PackageError("metadata SHA-256 mismatch")
    report = json.loads(metadata_bytes, object_pairs_hook=unique_object)
    if not isinstance(report, dict):
        raise PackageError("metadata must be an object")
    if report.get("execution_dtype") != "float16" or report.get("quantization") is not None:
        raise PackageError("only unquantized FP16 exports can be inspected")
    config = report.get("config")
    if not isinstance(config, dict) or type(config.get("n_layers")) is not int or config["n_layers"] <= 0:
        raise PackageError("invalid layer count")
    artifacts = report.get("artifact_sha256")
    if not isinstance(artifacts, dict) or not artifacts:
        raise PackageError("missing artifact hashes")
    if config["n_layers"] > len(artifacts):
        raise PackageError("layer count exceeds artifact inventory")
    required = {"generated/qwen3_model.cpp", "generated/llama32_abi.hpp",
                "weights/manifest.txt", "weights/model_id.txt", "weights/globals.bin"}
    layers = {f"weights/layer_{index:02d}.bin" for index in range(config["n_layers"])}
    required.update(layers)
    if not required.issubset(artifacts):
        raise PackageError("missing required artifact hashes")
    actual = set()
    for directory in ("generated", "weights"):
        folder = root / directory
        if folder.is_symlink():
            raise PackageError(f"symlinks are not accepted: {directory}")
        for path in folder.rglob("*"):
            if path.is_symlink():
                raise PackageError(f"symlinks are not accepted: {path.name}")
            if path.is_file():
                actual.add(path.relative_to(root).as_posix())
    if set(artifacts) != actual:
        raise PackageError("artifact inventory differs from generated/ and weights/ files")
    for name, expected in artifacts.items():
        if sha256(package_file(root, name)) != checked_digest(expected):
            raise PackageError(f"artifact SHA-256 mismatch: {name}")
    identity = checked_digest(report.get("model_id"))
    if package_file(root, "weights/model_id.txt").read_text(encoding="ascii").strip() != identity:
        raise PackageError("model_id mismatch")
    weight_files = layers | {"weights/globals.bin"}
    if {name for name in artifacts if name.endswith(".bin")} != weight_files:
        raise PackageError("unexpected weight blob")
    total = sum(package_file(root, name).stat().st_size for name in weight_files)
    if type(report.get("weight_bytes")) is not int or report["weight_bytes"] != total:
        raise PackageError("weight_bytes mismatch")
    ranges = {}
    tensors = set()
    manifest = package_file(root, "weights/manifest.txt").read_text(encoding="ascii")
    for line in manifest.splitlines():
        fields = line.split()
        if len(fields) != 4:
            raise PackageError("invalid weight manifest row")
        filename, tensor, offset_text, size_text = fields
        name = "weights/" + filename
        if name not in weight_files or not offset_text.isdecimal() or not size_text.isdecimal():
            raise PackageError("invalid weight manifest entry")
        offset, size = int(offset_text), int(size_text)
        if (name, tensor) in tensors:
            raise PackageError("duplicate weight tensor")
        tensors.add((name, tensor))
        if offset % 4096 or size <= 0 or size % 2 or offset + size > package_file(root, name).stat().st_size:
            raise PackageError("invalid weight tensor range")
        ranges.setdefault(name, []).append((offset, offset + size))
    if set(ranges) != weight_files:
        raise PackageError("manifest does not cover all weight blobs")
    for name, entries in ranges.items():
        end = 0
        for begin, next_end in sorted(entries):
            if begin != (end + 4095) // 4096 * 4096:
                raise PackageError("overlapping or missing weight tensor range")
            end = next_end
        if end != package_file(root, name).stat().st_size:
            raise PackageError("unreferenced weight bytes")
    return {"artifact_integrity": "passed", "artifact_count": len(artifacts), "weight_bytes": total,
            "model_id": identity, "ov_integration_ready": False,
            "not_validated": ["OV graph and weight equivalence", "tensor and state semantics",
                              "generated ABI compatibility", "ELF integrity and build provenance",
                              "device target compatibility", "numerical inference parity"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--metadata-sha256", required=True,
                        help="expected metadata digest from a separately trusted source")
    args = parser.parse_args(argv)
    try:
        result = check_package(args.package, args.metadata_sha256)
    except (OSError, ValueError) as error:
        print(f"DSL package rejected: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())