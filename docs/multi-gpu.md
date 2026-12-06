# Multiple GPUs

MuNet can use every Vulkan GPU in one machine, whatever the vendor. One training run can mix NVIDIA, AMD and Intel
cards.

## Train on several GPUs

```python
import munet as mu
from munet.data import ArrayDataset, DataLoader

model = MyNet()
optimizer = mu.optim.AdamW(model.parameters(), lr=1e-3)

def loss_fn(images, labels):                     # must return the batch MEAN loss
    return mu.nn.functional.cross_entropy(model(images), labels)

dp = mu.DataParallel(loss_fn, model.parameters(), optimizer,
                     ["vulkan:0", "vulkan:1"], precision="mixed")

loader = DataLoader(ArrayDataset(images, labels), batch_size=256, shuffle=True)
for epoch in range(10):
    for x, y in loader:
        loss = dp.step(x, y)                     # Python float, batch-mean loss
```

`DataParallel` defaults to `precision="fp32"`, unlike `mu.compile` (default `"mixed"`). Pass `precision="mixed"`, as
above, to use tensor / matrix cores.

How a step works:

1. The batch is split on dim 0 into one shard per GPU.
2. Every GPU keeps its own copy of the weights, optimizer state and buffers in device memory.
3. Every GPU applies the previous step's averaged gradient, then computes its shard's gradients, in one program.
4. Each GPU's gradients leave the device in chunks of about 16 MB, written straight to host memory as backward
   produces them, so the transfer overlaps the rest of backward. The host sums them weighted by shard size and sends
   the sum to every GPU as an input of the next step. Weights are never sent between GPUs.

A step's update is applied at the start of the next step. Reading weights on the host (`p.numpy()`, `state_dict`)
applies it first, so `model` always shows the trained weights.

The result is the same as one full-batch step on a single GPU, for any split. Training code is unchanged: `model`
holds the trained weights afterwards, so evaluate, checkpoint and export as usual.

- `mu.devices()` lists the GPUs; `"vulkan:N"` is the N-th entry ([gpus.md](gpus.md#choose-a-gpu)).
- The same device may appear twice (two replicas on one GPU).
- `loss_fn` must return the batch mean (`reduction="mean"`, the default for every loss).

Runnable example: [examples/python/train_multi_gpu.py](../examples/python/train_multi_gpu.py).

## GPUs of different size and speed

`split=` decides how many rows of each batch every GPU gets. `max_rows=` caps it per GPU.

| `split=` | Rows per GPU |
|---|---|
| `"even"` (default) | equal |
| `"memory"` | proportional to each GPU's memory (24 GB : 12 GB : 8 GB → 24 : 12 : 8) |
| `"auto"` | proportional to each GPU's speed, measured over the first steps, then fixed |
| `[3, 2, 1]` | fixed weights, one per device |

| `max_rows=` | Effect |
|---|---|
| `[None, None, 48]` | GPU 2 never gets more than 48 rows per step; its excess goes to the other GPUs in proportion to their weights |

### Example: three cards with 24, 12 and 8 GB

The first card is roughly twice as fast as the other two. The third has a third of the first one's memory. Use one of
these setups.

**Simplest: split by memory.** Each card gets rows in proportion to its memory:

```python
devices = ["vulkan:0", "vulkan:1", "vulkan:2"]           # check the order with mu.devices()
dp = mu.DataParallel(loss_fn, model.parameters(), optimizer, devices,
                     precision="mixed", split="memory")   # a 512-row batch -> 279 / 140 / 93 rows
```

`dp.counts` shows the rows each GPU got in the last step. Weights, gradients and optimizer state take the same memory
on every card, so the smallest card fills up first. If it runs out, add a cap for it (next setup).

**Cards of similar speed: keep `"even"`.** Per-GPU times include the shared PCIe and host work, so `"auto"` can
misjudge close cards and make the step slower.

**Fastest: split by speed, cap by memory.** `"auto"` gives the fastest card about half of every batch. The caps keep the
smaller cards inside their memory whatever the speed measurement says:

```python
dp = mu.DataParallel(loss_fn, model.parameters(), optimizer, devices,
                     precision="mixed", split="auto", max_rows=[None, 160, 96])   # example caps: measure yours below
```

**Fixed: you know the ratio.** This skips the timing steps and the one recompile `"auto"` does:

```python
dp = mu.DataParallel(..., devices, split=[2, 1, 1], max_rows=[None, 160, 96])
```

The same from the command line: `python examples/python/train_multi_gpu.py --split memory --max-rows 0,160,96`
(`0` = no cap).

### Find the caps for your model

The memory a GPU needs grows linearly with its rows. `dp.stats()` reports each GPU's rows, step time and device
memory (`arena_bytes`, which includes weights, gradients and optimizer state):

```python
dp = mu.DataParallel(loss_fn, model.parameters(), optimizer, devices,
                     precision="mixed", split="even")   # measure at the precision you train with
dp.step(x[:48], y[:48]); a = dp.stats()        # 16 rows per GPU
dp.step(x[:96], y[:96]); b = dp.stats()        # 32 rows per GPU
for s0, s1 in zip(a, b):
    per_row = (s1["arena_bytes"] - s0["arena_bytes"]) / (s1["rows"] - s0["rows"])
    fixed = s0["arena_bytes"] - per_row * s0["rows"]
    print(s0["device"], f"{per_row / 2**20:.1f} MiB/row, {fixed / 2**20:.0f} MiB fixed")
```

Set `max_rows` to `(memory_you_can_use - fixed) / per_row`. Leave 10-20% of the card free for the driver, the
display and anything else running on it.

### Rules and limits

- **The global batch must fit.** It cannot exceed the sum of the caps, and must have at least one row per GPU.
  Otherwise `dp.step` raises `ValueError`.
- **Shapes are static.** Each new shard size compiles a program for that GPU once. `"auto"` runs a few even steps,
  then sets the split once in steps of 1/16 of the batch, so expect a few slow steps at the start and none after.
- **Out of memory.** If a GPU runs out of memory, the error names the replica, device and row count. Lower that
  GPU's weight or `max_rows`.
- **Gradient exchange.** Each step moves one gradient-sized vector per GPU through the host each way, so throughput
  scales best when compute per step is large compared with the model size. Use big batches, and convolutional or
  attention models rather than tiny MLPs.
- **`gradient_dtype`.** `"fp32"` (default) is exact. `"fp16"` and `"bf16"` halve the bytes on the bus and `"int8"`
  (one scale per 256 values) quarters them. The host decodes, sums in float32 and re-encodes in one native pass.
  Prefer `"bf16"` for a safe speedup. Try `"int8"` when the link is the bottleneck, and check that the loss
  still tracks fp32.
- **One machine only.** DataParallel covers the GPUs in one machine. Training across machines uses the training pool
  ([pool.md](pool.md)).

## Data loading

With DataParallel, use one loader with the global batch size. For one process or worker per GPU, use `shard=`
([data.md](data.md#several-gpus-or-processes)).

## Inference on several GPUs

Load one program per GPU and feed each from its own thread. Calls release the GIL, so the GPUs run concurrently:

```python
from concurrent.futures import ThreadPoolExecutor
from munet.interop import from_onnx

gpus = [f"vulkan:{i}" for i in range(len(mu.devices()))]
programs = [from_onnx("model.onnx", device=d, precision="fp16", input_shapes={"images": (8, 3, 640, 640)}) for d in gpus]

def worker(i):
    loader = DataLoader(dataset, batch_size=8, shard=(i, len(gpus)))
    for batch in loader:
        out = programs[i](batch).numpy()
        ...

with ThreadPoolExecutor(len(gpus)) as pool:
    list(pool.map(worker, range(len(gpus))))
```

For GPUs of different speed, use a shared queue of batches instead of fixed shards. Each worker then takes the next
batch when it is free, and faster GPUs do more of the work. See
[examples/python/infer_multi_gpu.py](../examples/python/infer_multi_gpu.py).

From C, C++ and Rust, load the `.mnet` once per GPU (`options.device = N`) and use one thread per program.

## A model larger than one GPU

Give a list of devices. MuNet cuts the model into one part per device and runs the parts in order.

```python
from munet.interop import from_onnx

model = from_onnx("model.onnx", device=["vulkan:0", "vulkan:1"], native=True)
out = model(x)
```

For a language model:

```python
from munet.llm import CausalLM

lm = CausalLM.from_pretrained("path/to/model", device=["vulkan:0", "vulkan:1"])
```

What to know:

- Each GPU gets a share of the weights that matches its memory.
- To set the shares yourself, pass `split=[2, 1]` to `CausalLM.from_pretrained`, or use
  `munet.split.split_model(onnx_model, [2, 1])` with `munet.split.load_stages(...)`.
- If loading runs out of system memory, list a GPU twice (`["vulkan:0", "vulkan:0", "vulkan:1", "vulkan:1"]`).
  Smaller parts load with less memory.
- If a GPU runs out of memory while loading, give it a smaller share.
- The parts run one after another. This is for models that do not fit on one GPU. It does not make a model that fits
  on one GPU faster.

## Choosing devices

Device names, `MUNET_VULKAN_DEVICE` and `device="cpu"` are explained in [gpus.md](gpus.md#choose-a-gpu).
