"""Writes a trained student as an .onnx file for student_core.py, and measures how it runs on a weak computer. Needs PyTorch; the finished file does not.

usage: student_export.py bench FILE.onnx SHAPE...       time and memory, for example: student_export.py bench model/student/detect.onnx 1,3,640,640
On a Mac the slow cores imitate a weak processor (about a fifth of the speed): taskpolicy -b python scripts/student_export.py bench ...
"""
import copy, os, sys, warnings
from pathlib import Path

import torch


class Packed(torch.nn.Module):
    """A weight kept as whole numbers from -127 to 127 and one size per row (8 bits), or as 16-bit numbers. onnxruntime unpacks it once, when it loads the file."""
    def __init__(self, w, bits):
        super().__init__(); self.bits = bits; w = w.detach().float()
        if bits == 8:
            size = w.flatten(1).abs().amax(1).clamp(min=1e-9).view(-1, *[1] * (w.ndim - 1)) / 127
            self.register_buffer("size", size); self.register_buffer("w", (w / size).round().clamp(-127, 127).to(torch.int8))
        else: self.register_buffer("w", w.half())

    def forward(self, _=None): return self.w.float() * self.size if self.bits == 8 else self.w.float()


def pack(model, bits, least=4096):
    """A copy whose large weights are stored small. The result is the same up to rounding."""
    import torch.nn.utils.parametrize as P
    model = copy.deepcopy(model).cpu().float().eval()
    for m in list(model.modules()):
        for k, w in list(m.named_parameters(recurse=False)):
            if w.ndim >= 2 and w.numel() >= least: P.register_parametrization(m, k, Packed(w, bits), unsafe=True)
    return model


def export(model, example, out, inputs=("x",), outputs=("y",), free=None, bits=8):
    """example: a tuple of tensors. free: {"x": {0: "n", 2: "h"}} for sizes that can change. bits: 8, 16 or 32 per stored weight. Checks the file against the model and returns the largest difference of each output."""
    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils
    onnx_proto_utils._add_onnxscript_fn = lambda b, _: b        # only needed for custom functions, and would ask for the onnx package
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True); m = pack(model, bits) if bits < 32 else copy.deepcopy(model).cpu().float().eval(); example = tuple(e.cpu() for e in example)
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore"); torch.onnx.export(m, example, str(out), dynamo=False, input_names=list(inputs), output_names=list(outputs), dynamic_axes=free, opset_version=17, do_constant_folding=False)
        import onnxruntime as ort
        y = m(*example); y = y if isinstance(y, (tuple, list)) else [y]; got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {k: e.numpy() for k, e in zip(inputs, example)})
    off = [float((a.float() - torch.from_numpy(b).float()).abs().max()) for a, b in zip(y, got)]; print(f"{out}: {out.stat().st_size / 1e6:.1f} MB, largest difference {max(off):.2g}"); return off


def bench(file, shapes, times=5):
    import resource, time
    import numpy as np
    from student_core import THREADS, net
    s = net(file); kinds = {"tensor(float)": np.float32, "tensor(uint8)": np.uint8, "tensor(int64)": np.int64}; x = {i.name: (np.random.rand(*shape) * (1 if "float" in i.type else 200)).astype(kinds[i.type]) for i, shape in zip(s.get_inputs(), shapes)}; s.run(None, x); t = []
    for _ in range(times): a = time.perf_counter(); s.run(None, x); t.append(time.perf_counter() - a)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; print(f"{Path(file).name}: {1000 * sorted(t)[times // 2]:.0f} ms with {THREADS} cores, {peak / (1 << 20 if sys.platform == 'darwin' else 1 << 10):.0f} MB of memory at most, file {os.path.getsize(file) / 1e6:.1f} MB")


if __name__ == "__main__":
    if sys.argv[1:2] == ["bench"] and len(sys.argv) > 3: bench(sys.argv[2], [tuple(map(int, a.split(","))) for a in sys.argv[3:]])
    else: print(__doc__)
