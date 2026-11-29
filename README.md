# MuNet: train and run neural networks on any GPU, without CUDA

MuNet is a neural-network training and inference engine for any GPU with a Vulkan driver: AMD Radeon, Intel Arc and
integrated, NVIDIA GeForce, Apple Silicon (MoltenVK) and Android phones. It needs no CUDA or ROCm. It imports ONNX and
PyTorch models, compiles them into fused Vulkan compute kernels, and runs them in fp32, fp16, int8 or int4.

- PyTorch-style training in Python, on one GPU or several of mixed vendors and sizes
- ONNX import and export: run ONNX models on AMD and Intel GPUs as well as NVIDIA
- C, C++ and Rust runtimes for deployment, and Android apps through the C API

Documentation: [bryan-pakulski.github.io/munet-releases](https://bryan-pakulski.github.io/munet-releases/)

This repository holds the prebuilt binaries, user guides and examples.

| Package | Install |
|---|---|
| Python | `pip install munet-nn` |
| Rust | `cargo add munet-nn` (imported as `munet`; the build script downloads the C API below and verifies its SHA-256) |
| C | `munet-c-<version>-<os>-<arch>` archives on the [releases](https://github.com/bryan-pakulski/munet-releases/releases): `include/munet/munet_c.h`, shared and static libraries |
| Native tools | `munet-node`, `munet-server` and the C++ SDK archives on the releases |

Linux x86_64 and aarch64 (glibc 2.28+) are built for every release. Running on a GPU needs a Vulkan 1.1 driver and
`glslangValidator` (`glslang-tools` / `glslang` packages or the Vulkan SDK).

<!-- munet-help:begin -->
## Help tune MuNet for your GPU

MuNet runs on any Vulkan GPU, but its kernels are tuned only on GPUs we have. If yours is slow, gives wrong results
or isn't detected, one command collects what we need to fix it:

```bash
pip install munet-nn
python -m munet.diagnose                 # 10-15 minutes per GPU; --quick for 2-3
```

Then [open a hardware report](https://github.com/bryan-pakulski/munet-releases/issues/new?template=hardware-report.yml)
and attach the `munet-diag-<gpu>.json.gz` file. AMD Radeon, Apple Silicon, Intel integrated / Arc A-series and mobile
GPUs are especially welcome: we have no numbers for them yet. What the file contains:
[Hardware report](docs/hardware-report.md).

On an Android phone, connect it over `adb` and run one command from the unpacked
[`munet-android-<version>`](docs/android.md#hardware-report-for-your-phone) archive:

```bash
python tools/phone_diagnose.py           # about 5 minutes; --quick for 2; writes munet-diag-phone-<model>.json.gz
```
<!-- munet-help:end -->

<!-- munet-docs:begin -->
## Documentation

| I want to... | Read |
|---|---|
| Install MuNet and check my GPU works | [Getting started](docs/getting-started.md) |
| Train a model | [Training](docs/training.md) |
| Feed training data (datasets, shuffling, workers, prefetch) | [Data loading](docs/data.md) |
| Train on several GPUs, including different sizes (e.g. 24 + 12 + 8 GB) | [Multiple GPUs](docs/multi-gpu.md) |
| Train across machines with nodes that join and leave | [Training pool](docs/pool.md) |
| Import or export ONNX, or import PyTorch | [ONNX](docs/onnx.md) |
| Run models fast (precision, autotuning, batching, `.mnet`) | [Inference and performance](docs/inference.md) |
| Tune kernels for my GPU (how autotuning works, what it gains) | [Performance tuning](docs/tuning.md) |
| Quantize to int8 / int4 | [Quantization](docs/quantization.md) |
| Configure NVIDIA, AMD or Intel GPUs, and containers | [GPU vendors](docs/gpus.md) |
| Report how MuNet runs on my GPU | [Hardware report](docs/hardware-report.md) |
| Run models from C or C++ | [C and C++](docs/c.md) |
| Add MuNet to an Android app | [Android](docs/android.md) |
| Run models from Rust | [Rust](rust/README.md) |
| Detect objects in video with zero copies | [Zero copy and video](docs/zero-copy.md) |
| Look up an environment variable | [Environment variables](docs/environment.md) |
| Fix an error | [Troubleshooting](docs/troubleshooting.md) |
| Look up a Python function | [Python API](docs/python.md) |

Runnable examples are in [examples/python](examples/python/README.md), [examples/c](examples/c/run_model.cpp) and
[rust/examples](rust/examples). [examples/bench](examples/bench/README.md) checks correctness and speed of about 40
public models on your GPUs.

The guides are also on the [documentation website](https://bryan-pakulski.github.io/munet-releases/), with search.
All docs: [docs/README.md](docs/README.md).
<!-- munet-docs:end -->

## License

The MuNet engine binaries are proprietary (see [LICENSE](LICENSE)). Without a license key they run in evaluation mode;
licensed use needs a key in `MUNET_LICENSE`, `MUNET_LICENSE_FILE` or `~/.config/munet/license.key`. The Python and
Rust bindings are MIT licensed. To obtain a license, open an issue in this repository.

Every release lists `SHA256SUMS` for its files.
