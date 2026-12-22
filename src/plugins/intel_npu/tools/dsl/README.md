# OpenVINO NPU DSL Integration Report

Report date: 2026-12-23. Implementation and device measurements were completed
on 2026-12-22. Status: working, opt-in, single-model integration PoC; not a
production-ready backend or a demonstrated performance improvement.

## Executive Summary

Qwen3 0.6B runs through normal OpenVINO compile/infer APIs on GTA's NPU 5010
using an existing DSL package and ELF. Execution is in-process through
generic_compute, not a subprocess. Graph adaptation and package authorization
live in OpenVINO; the existing DSL runtime remains independent of OpenVINO.
The ordinary NPU route also passed a smoke test without DSL options.

The implementation deliberately accepts only one verified stateless graph with
final-token logits. It validates graph/weight identity and pinned artifacts,
isolates requests, and rejects unsupported semantics instead of silently
ignoring inputs. Direct-session and public-API functional tests passed, as did
the short-context independent numerical comparisons and all 21 CPU fixtures.

The current DSL integration was slower than native static-shape OpenVINO in
the measured workloads: approximately 46x/124x higher warm prefill latency for
32/128-token prompts, respectively. Subsequent full-prefix generation was
approximately 47x/102x slower. These are not KV-cached decode results: both
routes recompute their full prefixes. Native additionally uses a separately
compiled static graph for each prefix length. No general backend performance
claim or explanation of the entire gap follows from these measurements.

The next milestone is an explicit stateful OV contract and a matched cached
decode benchmark. Runtime packaging, coverage expansion, startup profiling and
performance attribution should precede broader model support or automatic
compilation.

## Implementation

The NPU plugin has an experimental, disabled-by-default DSL route. Building with
`ENABLE_NPU_DSL=ON` enables the private per-compilation `NPU_DSL_PACKAGE` string
option. Its presence dispatches before NPUW and normal compiler selection;
without it the existing path is used. `NPU_USE_DSL` is not an API. No installed
public property header is changed.

The route returns an `ov::ICompiledModel` and standard sync/async infer requests,
calling the existing DSL `NpuSession` library in process through generic_compute.
It does not launch the standalone runner. **Native public-OV integration passed
on GTA, alongside the independent session and numerical checks below.**

### Implementation Map

Paths below are relative to this report; accompanying headers and the generated
configuration template reside alongside their implementation files.

| Area | Implementation | Responsibility |
| --- | --- | --- |
| Plugin routing | [plugin.cpp](../../src/plugin/src/plugin.cpp), [plugin CMake](../../src/plugin/CMakeLists.txt) | Private opt-in dispatch, default-off build switch, import rejection |
| OV adapter | [compiled_model.cpp](../../src/plugin/dsl/compiled_model.cpp) | Compiled model, host tensor adaptation, sync/async requests, per-call reset |
| Package authorization | [package.cpp](../../src/plugin/dsl/package.cpp), [adapter CMake](../../src/plugin/dsl/CMakeLists.txt) | Pinned hashes, Windows read locks, exact reference graph/constant matching |
| Runtime linkage | [session.cmake](runtime_poc/session.cmake), [harness CMake](runtime_poc/CMakeLists.txt) | Existing DSL session, generic_compute and ggml-base integration |
| Reference and integrity | [export_reference.py](export_reference.py), [check_package.py](check_package.py) | Checkpoint-to-package equivalence, reference IR export, offline preflight |
| Device validation | [session_test.cpp](runtime_poc/session_test.cpp), [ov_test.cpp](runtime_poc/ov_test.cpp) | Direct runtime and public-API tests; native/DSL timing harness |
| Numerical validation | [check_logits.py](check_logits.py) | Independent all-logit numerical comparison |
| CPU regression fixtures | [test_check_package.py](test_check_package.py), [test_check_logits.py](test_check_logits.py) | Integrity and numerical-comparator negative cases |

No DSL or generic_compute source changes, branch switches or machine-wide
configuration changes were needed for the implementation.
An unrelated generated documentation-metadata change in the worktree is not
part of this implementation.

### Validation Status

| Gate | Result | Scope |
| --- | --- | --- |
| Native Windows build | Passed | NPU plugin, DSL adapter, IR frontend and public-API harness |
| CPU fixtures | 21 passed on Ubuntu | 15 integrity tests plus 6 numerical-comparator tests; the 15 integrity tests also passed on Windows |
| Reference weight identity | Passed | All 227 packed checkpoint tensors matched byte-for-byte |
| OV CPU versus PyTorch | Passed | Four short-context cases; maximum absolute error below 4.8e-5 |
| DSL device versus independent reference | Passed | Three cases; cosine at least 0.9999918, relative L2 at most 0.004056, identical top-1 |
| Direct session behavior | Passed | Reset, split append, interleaved-session isolation and invalid-input rejection |
| Public OV integration | Passed | Sync/async outputs equal direct DSL outputs; replay, isolation and rejection fixtures |
| Default NPU dispatch | Passed smoke test | Ordinary ReLU without DSL property; not a full NPU regression suite |
| Performance comparison | Completed | Two prompt lengths, stateless full-prefix generation; details below |
| Production readiness | Not established | Coverage and design gaps listed under next steps |

## Accepted Contract

Only the exact verified stateless Qwen3 0.6B reference graph is accepted:

- One contiguous host input: `input_ids`, i64, batch one, 1..2048 tokens.
- One output: `logits`, f32, shape `[1, 1, 151936]`, final-token logits only.
- No masks, position inputs, external KV tensors, state variables or extra outputs.
- Each inference resets its private DSL session. Repeated calls are independent
  full-prefix evaluations, not implicit stateful appends.
- No extra compile options, cache/import/export, remote tensors or tensor lists.
- NPU 5010 only; the package and ELF are pinned at build time.

```cpp
ov::Core core;
auto model = core.read_model(package + "/ov_reference/model.xml");
auto compiled = core.compile_model(model, "NPU", {{"NPU_DSL_PACKAGE", package}});
auto request = compiled.create_infer_request();
request.set_input_tensor(input_ids);
request.infer();
auto logits = request.get_output_tensor();
```

The package contains `metadata.json`, `generated/`, `weights/`, and
`ov_reference/{model.xml,model.bin,binding.json}`. Build-time digests pin the
metadata, ELF and binding; runtime checks rehash every pinned artifact while
holding Windows read locks that deny writes/deletion. The submitted OV graph
and constants must match a reserialized pinned reference. Model name or port
shape alone never authorizes dispatch. Extra compilation options are rejected,
and both blob-import overloads reject the DSL option before NPUW/blob parsing.

## Reference Export

`export_reference.py` repacks the original checkpoint through the existing DSL
packer and checks every tensor byte against the package before exporting OV IR.
Its PyTorch wrapper explicitly returns only final-token logits and has no cache.
The FP16-rounded checkpoint weights are evaluated in FP32 for the independent
reference. The exporter compares dynamic one-, three-, and four-token OV CPU
outputs with PyTorch before writing the graph/weight binding.

Executed with PyTorch 2.7.1, Transformers 4.51.3 and OpenVINO 2026.4.1 in an
isolated environment (no existing environment packages were changed):

```sh
/tmp/ov-dsl-export-a6c36bea/bin/python src/plugins/intel_npu/tools/dsl/export_reference.py \
  --checkpoint /home/intel/libraries.npu.dsl/build/hf-dsl/checkpoints/Qwen--Qwen3-0.6B-c1899de289a04d12100db370d81485cdf75e47ca \
  --package /home/intel/libraries.npu.dsl/build/hf-dsl/Qwen--Qwen3-0.6B-20261214T153623Z-8ff8d2e9/package \
  --dsl-root /home/intel/libraries.npu.dsl \
  --metadata-sha256 8b654df7ba2d54b94c0f6a34893af49e40397d22bf844256a3998b8af6c24ece \
  --out /tmp/ov-dsl-reference-a6c36bea
```

All 227 packed tensors matched. Maximum OV CPU/PyTorch absolute error across
four reference cases was below `4.8e-5`. The exporter refuses existing output
directories. Its binding is an explicitly trusted PoC artifact, not a general
proof for arbitrary third-party packages.

## Device Evidence

The standalone CMake harness in `runtime_poc/` builds the existing DSL session as
`npu_dsl_session.lib`, linking generic_compute and ggml-base only for FP16
conversion. DSL and generic_compute sources remain unchanged.

On GTA, two direct session runs passed. The logits-capturing run made nine NPU
launches and checked exact equality across all 151936 logits for split appends,
dirty-state reset, interleaved sessions and continued inference after resetting
the other session. Five invalid inputs were rejected without submission.
Traces and raw logits are in:
`E:/lwb/ov-dsl-runtime-a6c36bea/build/session_traces/run_17979228123896893`.
These are profiled functional runs, not performance measurements.

The independent all-logit comparison against the PyTorch reference passed:

| Input IDs | Cosine | Relative L2 | Top-1 |
| --- | --- | --- | --- |
| 1, 2, 3 | 0.9999988 | 0.001561 | equal |
| 11, 12, 13 | 0.9999918 | 0.004056 | equal |
| 11, 12, 13, 14 | 0.9999985 | 0.001733 | equal |

Acceptance thresholds were fixed before the comparison: cosine >= 0.99,
relative L2 <= 0.1, finite values and identical top-1. This is short-context
coverage, not a claim about all prompts or the 2048-token limit. Six synthetic
tests show the comparator rejects zeroed, nonfinite, truncated, rescaled and
wrong-top-1 logits.

```sh
/tmp/ov-dsl-export-a6c36bea/bin/python -m unittest discover -s src/plugins/intel_npu/tools/dsl -p 'test_*.py' -v
/tmp/ov-dsl-export-a6c36bea/bin/python src/plugins/intel_npu/tools/dsl/check_logits.py --reference /tmp/ov-dsl-reference-a6c36bea --actual /tmp/ov-dsl-device-a6c36bea
```

## Windows Build

Work is isolated under `E:/lwb/ov-dsl-runtime-a6c36bea`. It contains a source
snapshot (`openvino/`), the required pinned submodules, DSL session sources,
ggml sources from llama.cpp `aa631e031e8043809cc9e79ad0a1488dcd80c4db`, the 0.6B
package (`package/`), and the reused ELF. No existing checkout was switched.
The reference export is copied under `package/ov_reference`.

GTA's default PATH CMake is too old for VS 2026. Use the VS-bundled executable.
The following PowerShell command reproduces the native configuration:

```powershell
$root = 'E:/lwb/ov-dsl-runtime-a6c36bea'
$tools = 'C:/Program Files/Microsoft Visual Studio/18/Community/Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin'
& "$tools/cmake.exe" -S "$root/openvino" -B "$root/ov-build" -G 'Visual Studio 18 2026' -A x64 `
  -DENABLE_INTEL_CPU=OFF -DENABLE_INTEL_GPU=OFF -DENABLE_MULTI=OFF -DENABLE_AUTO=OFF `
  -DENABLE_AUTO_BATCH=OFF -DENABLE_HETERO=OFF -DENABLE_TEMPLATE=OFF -DENABLE_JS=OFF `
  -DENABLE_TESTS=OFF -DENABLE_SAMPLES=OFF -DENABLE_PYTHON=OFF -DENABLE_LTO=OFF `
  -DENABLE_OV_ONNX_FRONTEND=OFF -DENABLE_OV_PADDLE_FRONTEND=OFF -DENABLE_OV_TF_FRONTEND=OFF `
  -DENABLE_OV_TF_LITE_FRONTEND=OFF -DENABLE_OV_PYTORCH_FRONTEND=OFF -DENABLE_OV_JAX_FRONTEND=OFF `
  -DENABLE_OV_GGUF_FRONTEND=OFF -DENABLE_CLANG_FORMAT=OFF -DTHREADING=SEQ `
  -DENABLE_INTEL_NPU=ON -DENABLE_INTEL_NPU_INTERNAL=OFF -DENABLE_INTEL_NPU_COMPILER=OFF `
  -DENABLE_NPU_DSL=ON -DGENERIC_COMPUTE_ROOT=E:/lwb/gc_w4 `
  -DMV_TOOLS_PATH=C:/Tools/moviTools/26.05.0-internal `
  "-DDSL_ROOT=$root" "-DGGML_ROOT=$root/ggml" "-DDSL_PACKAGE=$root/package" `
  "-DDSL_ELF=$root/npu5010_qwen3_model.elf" `
  -DDSL_ELF_SHA256=f6740ddd97d52efe4eeedea5a97e7b94d07f0b120b4a198dc9c99f4856f0d59d `
  -DDSL_METADATA_SHA256=8b654df7ba2d54b94c0f6a34893af49e40397d22bf844256a3998b8af6c24ece `
  -DDSL_BINDING_SHA256=035ed1edaba40d814e460998796b43256d25025fd9e99befc3cfe8812ae401fb
& "$tools/cmake.exe" --build "$root/ov-build" --config Release --target ov_npu_dsl_test openvino_ir_frontend --parallel 4
& "$tools/ctest.exe" --test-dir "$root/build" -C Release -R '^dsl_session_device$' --output-on-failure -V
```

`ENABLE_INTEL_NPU_COMPILER=OFF` avoids a timed-out prebuilt-compiler download;
the normal driver compiler path remains available. This is a build-local option,
not a change to normal plugin compiler selection. The native build and the
standalone CTest command above passed. The public-OV tests also passed:

```powershell
$exe = "$root/openvino/bin/intel64/Release/ov_npu_dsl_test.exe"
$work = "$root/ov-api-validation"
New-Item -ItemType Directory -Path $work -Force | Out-Null
Set-Location $work
& $exe default
& $exe "$root/package" "$root/build/session_traces/run_17979228123896893" $work
```

The default test compiled and executed an ordinary NPU ReLU with no DSL option.
The DSL test passed graph/package/option rejection fixtures, synchronous and
asynchronous inference, stateless replay and request isolation. All output
logits matched the captured direct-session device results byte-for-byte.
The DSL run log is `$work/test.log`; the successful build log is
`$root/ov-build/incremental.log`. These are functional results, not benchmarks.

## Native Versus DSL Performance

Measured on GTA on 2026-12-22 with the built OpenVINO NPU plugin, Qwen3 0.6B,
the same reference graph/FP16-rounded weights, batch one, and the existing
Windows Balanced power plan. No clock or power settings were changed.
These are host wall-clock measurements with DSL trace collection disabled.

The ordinary NPU route rejected the bounded-dynamic graph during compilation
(`cannot compute output bounds`). The `native-static` benchmark therefore
specializes the same graph to each exact prefix length and compiles four native
models ahead of timing. DSL uses its existing dynamic graph without changes.
This is the direct NPU plugin baseline, not an optimized GenAI/NPUW pipeline.

Each case has three complete warm-up rounds and five measured rounds. Synthetic
prompt IDs are `11 + index % 97`; greedy generation produces four tokens, the
first from prefill and the remaining three from progressively longer prefixes.
Both routes produced identical token sequences in every round at both lengths.
Runs were sequential, with native first at 32 tokens and DSL first at 128.

| Prompt tokens | Route | Prefill median (ms) | Prefill tokens/s | Subsequent token mean (ms) | Generation tokens/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 32 | Native, static shapes | 15.218 | 2102.75 | 15.551 | 64.303 |
| 32 | DSL OpenVINO | 694.969 | 46.05 | 732.096 | 1.366 |
| 128 | Native, static shapes | 21.846 | 5859.22 | 27.043 | 36.978 |
| 128 | DSL OpenVINO | 2706.957 | 47.29 | 2747.794 | 0.364 |

Prefill ranges across the five measurements were 15.125-15.290 ms (native/32),
687.715-695.546 ms (DSL/32), 21.788-22.137 ms (native/128), and
2703.874-2711.783 ms (DSL/128). Generation throughput is 15 subsequent tokens
divided by their total measured step time, excluding prefill. Step timing includes
host tensor preparation, synchronous inference, finite-logit validation and
greedy argmax, but excludes logging, model loading, compilation and request
creation. The CSV also records inference-only latency separately.

**Neither route uses a KV cache in this comparison.** Every generation step
recomputes its full prefix. The DSL adapter explicitly resets its session on
every call. Consequently these numbers measure the current stateless integration,
not the DSL session's incremental decode potential, native stateful generation,
or general DSL-versus-OpenVINO performance. Static native shape specialization
and four-token synthetic sequences are additional limits on generalization.

Setup was material and is deliberately excluded from the warm numbers: native
compilation of four graphs took 77.69 s (32-token case) and 148.43 s (128-token
case); DSL validation took 5.08/4.77 s and request creation took 79.07/56.91 s.
These setup observations include filesystem/runtime effects and are not a cold
startup benchmark. The existing package/ELF was reused, not compiled by DSL.

Reproduce using `$root` and `$exe` from the Windows build section:

```powershell
& $exe benchmark native-static "$root/package" 32 4 5
& $exe benchmark dsl "$root/package" 32 4 5
& $exe benchmark dsl "$root/package" 128 4 5
& $exe benchmark native-static "$root/package" 128 4 5
```

CSV rounds 0-2 are warm-ups; rounds 3-7 are measured. Raw logs are in
`E:/lwb/ov-dsl-runtime-a6c36bea/ov-api-validation/perf-20261222/`, named
`native-static-p32-w3.csv`, `dsl-p32-w3.csv`, `native-static-p128-w3.csv`, and
`dsl-p128-w3.csv`. Local copies are in `/tmp/ov-dsl-perf.SCeeIg`.
The next meaningful decode benchmark needs an explicit stateful OV DSL contract
and a matching native stateful baseline; it must not silently cache a stateless
model or relabel these full-prefix numbers as KV-cached decode throughput.

## Integrity Preflight

From the OpenVINO repository root, with Python 3.9 or newer and no extra packages:

```sh
python -m unittest discover -s src/plugins/intel_npu/tools/dsl -p 'test_check_package.py' -v
python src/plugins/intel_npu/tools/dsl/check_package.py --package /path/to/export --metadata-sha256 EXPECTED_METADATA_SHA256
```

The package directory must contain the existing DSL export's `metadata.json`,
`generated/`, and `weights/`. Obtain the metadata digest from a separately
trusted record. Computing a digest from an unknown package and passing it back
does not authenticate the package. The tool never compiles, imports, or executes
package code. Run against an immutable snapshot: this offline check is not a
runtime defense against files changing after validation.

Exit status 0 means artifact integrity checks passed; status 1 means rejection.
Even on success, `ov_integration_ready` is **false**. The report explicitly lists
unchecked properties. Checks cover the metadata digest, duplicate JSON keys,
artifact inventory and SHA-256 hashes, required generated files and layer blobs,
model-ID consistency, weight byte counts, and aligned, nonoverlapping manifest
ranges covering every blob. Paths escaping the package and symlinks are rejected.
FP16 metadata is required; tensor layout and generated C++ ABI are not validated.

## Verified Evidence

Inspected OpenVINO revision: `0525be96cf8c3fae5bb71f3923c1e2582a96065d` on `master`.
The dependency remained on `lwb/llama.cpp.dsl` at
`d2993e907fee7dfbb2480a0c1bb13d3a9264caac`, with its pre-existing edits preserved.
Neither dependency code nor machine-wide settings were changed.

On Ubuntu, this existing Qwen3 0.6B export passed all 34 artifact checks,
including 1,192,955,904 packed weight bytes:

```sh
python src/plugins/intel_npu/tools/dsl/check_package.py --package /home/intel/libraries.npu.dsl/build/hf-dsl/Qwen--Qwen3-0.6B-20261214T153623Z-8ff8d2e9/package --metadata-sha256 8b654df7ba2d54b94c0f6a34893af49e40397d22bf844256a3998b8af6c24ece
```

The digest was taken from that deployment's `package-hashes.json`; this proves
consistency with the recorded export, not independent provenance or OV graph
equivalence. The sibling `npu5010_qwen3_model.elf` is outside that export's hash
inventory and is **not** covered by this check.

All 15 CPU tests passed on Ubuntu and on Windows GTA. The Windows files were
staged in a fresh directory under the user-specified working root `E:/lwb`:

```sh
ssh gta 'python -m unittest discover -s E:/lwb/ov-dsl-preflight-a6c36bea -p test_check_package.py -v'
```

Negative fixtures cover changed weights with an unchanged model ID, missing or
unlisted files, missing hashes, metadata tampering, duplicate JSON keys, malformed
manifest ranges, traversal, precision, layer-count and weight-size errors.
Fixtures intentionally do not contain executable kernels or valid ABIs, and
the positive fixture asserts that integrity alone does not authorize inference.

GTA prerequisite probe: SSH works; the Intel NPU reports `OK`; CMake, Git, Python
3.11 and Visual Studio 18 Community with C++ tools are installed. The MSVC
environment entry point is
`C:/Program Files/Microsoft Visual Studio/18/Community/VC/Auxiliary/Build/vcvars64.bat`.
The refreshed probe on 2026-12-22 confirmed the user-provided dependency paths:

```text
--generic-compute-root E:/lwb/gc_w4
--movi-tools-path C:/Tools/moviTools/26.05.0-internal
```

The generic_compute checkout is clean on `dc/dsl_barrier` at
`6bb585cb85a9777dbd8c0a9136b721f4e9010065`. The deployment directory
`E:/lwb/models/Qwen--Qwen3-4B-20261222T135657Z-15c314b8` is present. Its CMake
cache confirms both paths and the Visual Studio 18 2026 generator. Both
generic_compute submodules are initialized; the compiler executable is
`C:/Tools/moviTools/26.05.0-internal/win64/bin/moviCompile.exe`.

The existing `result.json` reports `passed: true`, 40 launches and 36 layers;
`runtime.json` records exit code 0. This is recorded standalone DSL **smoke-test**
evidence (completed launches, finite final logits and argmax), explicitly not HF
accuracy parity or OV-backed inference. A fresh integrity preflight on GTA
passed all 42 exported artifact checks, covering 8,045,961,216 weight bytes:

```sh
ssh gta 'python E:/lwb/ov-dsl-preflight-a6c36bea/check_package.py --package E:/lwb/models/Qwen--Qwen3-4B-20261222T135657Z-15c314b8 --metadata-sha256 (Get-Content E:/lwb/models/Qwen--Qwen3-4B-20261222T135657Z-15c314b8/package-hashes.json -Raw | ConvertFrom-Json | Select-Object -ExpandProperty metadata.json)'
```

As with the 0.6B package, this checks consistency with the deployment record,
not independent provenance. These observations supersede the earlier probe
that found an empty model directory and could not locate the toolkit. Environment
setup is no longer a blocker. Use explicit build arguments; machine-wide
environment settings need not change.

The 4B evidence is separate from the new 0.6B in-process device tests above.

## Limitations And Next Steps

The source adapter and public-API test passed native build/run validation.
The public-API test covers wrong graphs with valid-looking ports, extra inputs,
full-token outputs, changed weights, conflicting NPUW options, empty paths,
cache/import/export rejection, sync/async inference and independent requests.
Its `default` mode checks an ordinary NPU ReLU without DSL properties. A separate
disabled-feature build, remote-tensor negative tests, simultaneous submissions,
other device architectures and long-context accuracy have not been validated.

Recognition intentionally pins one serialized graph and its constants, so
semantically equivalent re-exports can be rejected. The session library currently
reuses DSL source rather than moving it to a new DSL-owned distribution target.
It still includes the dense runner's helper implementation, not its executable
entry point. The package hash/manifest checks and reference binding do not prove
the kernel's general correctness; short-context numerical checks provide the
evidence stated above. Traces were captured, not analyzed for performance.

### Prioritized Work

1. **Define and implement explicit stateful semantics.** Specify accepted KV
  state, positions, masks, append behavior and reset through OpenVINO. Bind
  the corresponding stateful graph to the package; do not cache implicitly
  behind the existing stateless contract. Acceptance: chunked prefill and
  single-token continuation match full-prefix references, reset restores the
  initial state, and interleaved requests remain independent.
2. **Measure genuine cached decode.** Compare against a matching native
  stateful/GenAI baseline with the same checkpoint, precision, prompt IDs and
  generated sequence. Report prefill latency/throughput, first-token latency,
  inter-token latency, generation throughput, and cold/warm setup separately.
  Use longer generation runs and representative prompts/context lengths.
  Acceptance: correctness gates pass before timing, with raw samples and
  variability reported rather than a single best run.
3. **Attribute performance and startup costs.** Separately measure package
  validation, weight loading/allocation, reset, host copies, device submission
  and kernel execution. Investigate the measured prefill gap independently
  from repeated-prefix generation and the 57-79 s DSL request setup cost.
  Acceptance: bottlenecks supported by measurements and any optimization
  confirmed by controlled before/after correctness and timing tests. Discuss
  a demonstrated generic_compute blocker before changing that dependency.
4. **Package the reusable runtime and expand validation.** Establish a
  DSL-owned session-library target with an explicit ABI/version contract and
  pinned dependencies. Add disabled-feature builds, unsupported remote-tensor
  tests, simultaneous submissions, target/ABI mismatch coverage, longer-context
  accuracy and capacity-boundary checks. Acceptance: reproducible builds and
  focused CI gates without modifying the default NPU behavior.
5. **Broaden scope only after those gates.** Consider additional verified
  models, graph recognition beyond exact serialization, OV weight extraction,
  automatic package generation/build and cache integration. These remain
  deferred, together with general lowering, mixed partitioning and beam search.
  No direct native import compatibility between the DSL ELF and
  `ZE_GRAPH_FORMAT_NATIVE` is assumed.