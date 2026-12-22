"""Export a stateless final-logit OV reference after verifying DSL packed weights."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile

from check_package import check_package, sha256


def verify_checkpoint(checkpoint, package, dsl_root, metadata):
    import numpy as np

    sys.path.insert(0, str(dsl_root.resolve(strict=True)))
    from qwen3_e2e.weights import Checkpoint, config_from_hf, pack_globals, pack_layer

    manifest = {}
    for line in (package / "weights/manifest.txt").read_text(encoding="ascii").splitlines():
        filename, name, offset, size = line.split()
        manifest[(filename, name)] = (int(offset), int(size))
    verified = set()

    def compare(filename, arrays):
        for name, values in arrays.items():
            offset, size = manifest[(filename, name)]
            if values.dtype != np.dtype("<f2") or values.nbytes != size:
                raise ValueError(f"packed tensor dtype/size mismatch: {filename}:{name}")
            actual = np.memmap(package / "weights" / filename, dtype="<f2", mode="r",
                               offset=offset, shape=values.shape)
            if not np.array_equal(actual.view(np.uint16), values.view(np.uint16)):
                raise ValueError(f"checkpoint/package weight mismatch: {filename}:{name}")
            verified.add((filename, name))

    with Checkpoint(checkpoint) as source:
        config = config_from_hf(source.config, max_seq=metadata["config"]["max_seq"],
                                tiles=metadata["config"]["num_tiles"])
        if json.loads(json.dumps(asdict(config))) != metadata["config"]:
            raise ValueError("checkpoint/package configuration mismatch")
        compare("globals.bin", pack_globals(source, config))
        for layer in range(config.n_layers):
            compare(f"layer_{layer:02d}.bin", pack_layer(source, layer, config))
        if verified != set(manifest):
            raise ValueError("checkpoint verification did not cover the complete weight manifest")
    return len(verified)


def export(args):
    import numpy as np
    import openvino as ov
    import torch
    from transformers import AutoModelForCausalLM

    check_package(args.package, args.metadata_sha256)
    metadata = json.loads((args.package / "metadata.json").read_text(encoding="utf-8"))
    count = verify_checkpoint(args.checkpoint, args.package, args.dsl_root, metadata)
    print(f"Verified {count} packed tensors against the checkpoint", flush=True)
    if args.out.exists():
        raise FileExistsError(f"refusing existing output: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    source = AutoModelForCausalLM.from_pretrained(args.checkpoint, local_files_only=True,
                                                torch_dtype=torch.float32, attn_implementation="eager")
    source = source.to(torch.float16).to(torch.float32).eval()
    source.config.use_cache = False

    class FinalLogits(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids):
            return self.model(input_ids=input_ids, use_cache=False, return_dict=False)[0][:, -1:, :]

    wrapper = FinalLogits(source).eval()
    examples = {"reference_first": [1, 2, 3], "reference_second": [11, 12, 13],
                "reference_continuation": [11, 12, 13, 14], "single_token": [1]}
    with torch.no_grad():
        reference = {name: wrapper(torch.tensor([tokens], dtype=torch.int64)).numpy()
                     for name, tokens in examples.items()}
        model = ov.convert_model(wrapper, example_input=torch.tensor([[1, 2, 3]], dtype=torch.int64),
                                 input=[ov.PartialShape([1, ov.Dimension(1, metadata["config"]["max_seq"])])])
    model.input(0).get_tensor().set_names({"input_ids"})
    model.output(0).get_tensor().set_names({"logits"})
    model.set_friendly_name("qwen3_dsl_stateless_final_logits")
    if model.get_variables() or len(model.inputs) != 1 or len(model.outputs) != 1:
        raise ValueError("unexpected exported state or port contract")
    compiled = ov.Core().compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32", "NUM_STREAMS": 1})
    comparisons = {}
    for name, tokens in examples.items():
        actual = compiled(np.array([tokens], dtype=np.int64))[0]
        expected = reference[name]
        if actual.shape != (1, 1, metadata["config"]["vocab"]) or not np.isfinite(actual).all():
            raise ValueError(f"invalid OV logits: {name}")
        np.testing.assert_allclose(actual, expected, rtol=0.001, atol=0.001,
                                   err_msg=f"OV/PyTorch reference mismatch: {name}")
        comparisons[name] = {"tokens": tokens, "max_abs_error": float(np.max(np.abs(actual - expected)))}
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".ov-dsl-export-") as directory:
        stage = Path(directory) / "reference"
        stage.mkdir()
        ov.serialize(model, stage / "model.xml", stage / "model.bin")
        for name, values in reference.items():
            np.save(stage / f"{name}.npy", values)
        binding = {"version": 1, "package_metadata_sha256": args.metadata_sha256,
                   "package_model_id": metadata["model_id"], "verified_packed_tensors": count,
                   "contract": {"state": "stateless", "reset_before_infer": True,
                                "input": {"name": "input_ids", "dtype": "i64", "batch": 1,
                                          "min_tokens": 1, "max_tokens": metadata["config"]["max_seq"]},
                                "output": {"name": "logits", "dtype": "f32",
                                           "shape": [1, 1, metadata["config"]["vocab"]]}},
                   "graph_sha256": sha256(stage / "model.xml"),
                   "weights_sha256": sha256(stage / "model.bin"),
                   "openvino_version": ov.__version__, "torch_version": torch.__version__,
                   "ov_cpu_vs_pytorch": comparisons,
                   "dsl_numerical_parity": "not yet checked", "ov_plugin_dispatch": "not implemented"}
        (stage / "binding.json").write_text(json.dumps(binding, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.out)
    print(json.dumps(binding, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--dsl-root", type=Path, required=True)
    parser.add_argument("--metadata-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    export(parser.parse_args())


if __name__ == "__main__":
    main()