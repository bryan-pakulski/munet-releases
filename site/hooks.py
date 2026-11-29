"""MkDocs hooks for the documentation website: search-friendly titles and descriptions, and links out of docs/.

Published to munet-releases as site/hooks.py by tools/publish_docs.py.
"""
import posixpath
import re

REPO = "https://github.com/bryan-pakulski/munet-releases/blob/main/"
# Title (shown in search results, <= ~60 chars) and description (<= ~155 chars) per page.
PAGES = {
    "README.md": ("MuNet: Vulkan deep learning on any GPU, no CUDA",
                  "Train and run neural networks on AMD, Intel, NVIDIA, Apple and Android GPUs through Vulkan. "
                  "PyTorch-style training, ONNX inference, Python, C, C++, Rust."),
    "getting-started.md": ("Install MuNet: Vulkan GPU machine learning in Python",
                           "pip install munet-nn, install a Vulkan driver and check that MuNet runs on your AMD, "
                           "Intel or NVIDIA GPU."),
    "training.md": ("Train neural networks on any GPU with Vulkan",
                    "PyTorch-style training on AMD, Intel and NVIDIA GPUs without CUDA or ROCm: compiled training "
                    "steps, losses, optimizers, mixed precision, checkpoints."),
    "data.md": ("Data loading for GPU training",
                "Datasets, shuffling, augmentation, worker threads, prefetch and sharding for MuNet training."),
    "multi-gpu.md": ("Multi-GPU training across AMD, Intel and NVIDIA",
                     "Data-parallel training on several GPUs of different vendors and memory sizes in one "
                     "machine, with Vulkan."),
    "pool.md": ("Distributed training on heterogeneous machines",
                "Train one model across machines and GPUs that join and leave: a master holds the weights, "
                "nodes compute gradients."),
    "onnx.md": ("Run ONNX models on any Vulkan GPU, export to ONNX",
                "Import ONNX and PyTorch models and run them on AMD, Intel, NVIDIA and mobile GPUs; "
                "export MuNet models to ONNX. An ONNX Runtime alternative."),
    "inference.md": ("Fast GPU inference with Vulkan: fp16, batching",
                     "Make ONNX and PyTorch model inference fast on any GPU: fp16, int8 and int4, autotuning, "
                     "batching, saved .mnet programs, measuring."),
    "quantization.md": ("int8 and int4 quantization for GPU inference",
                        "Calibrate int8 convolutions, quantize Linear layers to int8 / int4 and import "
                        "pre-quantized ONNX models: QDQ, QLinear, int4 MatMulNBits."),
    "gpus.md": ("AMD, Intel, NVIDIA and mobile GPU setup for MuNet",
                "Vulkan drivers, cooperative-matrix (tensor core) support and container setup for Radeon, "
                "Arc, GeForce, Adreno and Mali GPUs."),
    "c.md": ("C and C++ API for ONNX inference on Vulkan",
             "Load ONNX or .mnet models and run them from C or C++ on any Vulkan GPU, without Python."),
    "android.md": ("On-device ONNX inference on Android GPUs",
                   "Run ONNX models on Adreno and Mali phone GPUs through Vulkan with MuNet's C API, a JNI "
                   "bridge and a Kotlin wrapper."),
    "zero-copy.md": ("Zero-copy video object detection on the GPU",
                     "Run detectors on decoded video frames without copies: NV12 frames, FFmpeg and Vulkan "
                     "interop with MuNet."),
    "environment.md": ("MuNet environment variables",
                       "Environment variables read by MuNet from Python, C, C++ and Rust."),
    "troubleshooting.md": ("Troubleshooting MuNet and Vulkan GPU errors",
                           "Fixes for Vulkan driver, glslang, compile, memory and accuracy problems in MuNet."),
    "python.md": ("MuNet Python API reference",
                  "Every public MuNet Python function: tensors, nn layers, optimizers, compile, data, interop."),
    "op_coverage.md": ("ONNX operator coverage of MuNet",
                       "Which ONNX operators MuNet imports and differentiates, by opset."),
    "hardware-report.md": ("Help tune MuNet for your GPU",
                           "Run munet.diagnose and send a hardware report so MuNet can be tuned for your GPU."),
}
LINK = re.compile(r"\]\((\.\./[^)\s]+)\)")
BARE = re.compile(r"\[([\w-]+\.md)\]\(\1(#[^)]*)?\)")  # [gpus.md](gpus.md): the file name as link text


def nav_titles(nav):
    for item in nav:
        for title, target in item.items():
            if isinstance(target, list):
                yield from nav_titles(target)
            else:
                yield target, title


def on_page_markdown(markdown, page, config, files):
    title, description = PAGES.get(page.file.src_uri, (None, None))
    if title:
        page.meta.setdefault("title", title)
        page.meta.setdefault("description", description)
    if page.file.src_uri == "README.md":  # site/overrides/home.html draws the hero, diagram and charts above it
        page.meta.update(template="home.html", hide=["navigation", "toc"])
        markdown = markdown.replace("# MuNet documentation\n", "## Documentation\n", 1)
    titles = dict(nav_titles(config["nav"]))
    markdown = BARE.sub(lambda m: f"[{titles.get(m.group(1), m.group(1))}]({m.group(1)}{m.group(2) or ''})", markdown)
    # Links to examples/ and rust/ leave the website: point them at the repository.
    return LINK.sub(lambda m: f"]({REPO}{posixpath.normpath(posixpath.join('docs', m.group(1)))})", markdown)
