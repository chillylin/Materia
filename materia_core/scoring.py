"""Loading a MaterIA model and turning sentences into 26 category scores.

This module is deliberately self-contained: it does not import the training
pipeline. A released model directory holds everything needed to score with it --

    config.json          the encoder architecture
    model.safetensors    the encoder weights
    head.pt              the linear head (hidden_size -> number of categories)
    tokenizer.json       the tokenizer
    scoring_meta.json    which categories the heads are, and their temperatures

-- so the tool a user downloads has no dependency on the machine that trained it.

The arithmetic reproduces the pipeline's `DimScorer` exactly:

    calibrated logit = raw logit / temperature[head]
    score            = sigmoid(calibrated logit)

which is the "natural" prior, i.e. the score is calibrated to the base rate of the
training pool. There is deliberately no option to retarget the prior here; that is
a research knob, it changes every number in the file, and this tool is the one a
non-specialist runs.
"""

import json
import os

import numpy as np

from .calibration import BatchPlan
from .taxonomy import CODES, DIMS
from .tables import UserError
from .version import download_instruction, model_info, resolve_model_dir


class HardwareError(UserError):
    """Raised when the chosen model will not fit -- always with the remedy."""


def _torch():
    try:
        import torch
        return torch
    except ImportError:
        raise UserError(
            "MaterIA needs PyTorch. Install everything at once with:\n"
            "    pip install -r requirements.txt"
        )


# ---------------------------------------------------------------------------
# The model: shared encoder + K sigmoid heads. Mirrors
# the Scorer class of the training pipeline (specialize_model.py).
# ---------------------------------------------------------------------------
def _build_model(model_dir, n_heads):
    torch = _torch()
    from torch import nn
    from transformers import AutoConfig, AutoModel

    class _Scorer(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
            # dtype=float32 is mandatory, not decoration: deberta-v3 checkpoints ship
            # float16 tensors and transformers 5.x otherwise loads them as float16,
            # which on CPU is emulated and measured >12x slower.
            self.encoder = AutoModel.from_pretrained(model_dir, local_files_only=True,
                                                     dtype=torch.float32)
            self.head = nn.Linear(self.config.hidden_size, n_heads)

        @staticmethod
        def _mean_pool(last_hidden, attention_mask):
            m = attention_mask.unsqueeze(-1).float()
            return (last_hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)

        def forward(self, input_ids=None, attention_mask=None, **_):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            return self.head(self._mean_pool(out.last_hidden_state, attention_mask))

    return _Scorer()


def _autocast_dtype(device):
    """Which half precision this GPU can actually do, or None for plain float32.

    bfloat16 needs Ampere or newer. The audience for this program includes machines
    with a university-issue Pascal or Turing card, where an unconditional bf16
    autocast is either refused outright or emulated -- so ask the card. fp16 is the
    fallback because every CUDA card that runs this at all supports it; float32 is
    the last resort and is correct, only slower.
    """
    if device != "cuda":
        return None
    torch = _torch()
    if not torch.cuda.is_available():
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.cuda.get_device_capability(0) >= (6, 0):
        return torch.float16
    return None


class _HeadGroup:
    """One loaded model directory: its tokenizer, its weights, its category codes."""

    def __init__(self, model_dir, device, max_len=256):
        torch = _torch()
        from transformers import AutoTokenizer

        self.dir = model_dir
        self.device = device
        self.max_len = max_len
        self.autocast_dtype = _autocast_dtype(device)

        meta_path = os.path.join(model_dir, "scoring_meta.json")
        if not os.path.exists(meta_path):
            raise UserError(
                f"'{model_dir}' does not look like a MaterIA model folder "
                f"(no scoring_meta.json)."
            )
        with open(meta_path) as f:
            self.meta = json.load(f)
        self.codes = self.meta["codes"]
        self.temperatures = np.asarray(
            self.meta.get("temperature", [1.0] * len(self.codes)), dtype=np.float64)
        self.temperature_folded = bool(self.meta.get("temperature_folded_into_head", False))

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = _build_model(model_dir, len(self.codes))
        head_state = torch.load(os.path.join(model_dir, "head.pt"), map_location="cpu")
        self.model.head.load_state_dict(head_state)
        self.model = self.model.float().eval().to(device)

    def scores(self, texts, plan, progress=None):
        """(len(texts), len(self.codes)) probabilities.

        `plan` is a calibration.BatchPlan, or a plain batch size. The texts are
        tokenized once, sorted longest first, and batched so that each batch stays
        within the plan's token budget: a batch of short sentences can then be much
        larger than a batch of long ones, and every batch is padded only to its own
        longest sentence. Scores come back in the order the texts came in.

        If the GPU runs out of memory part-way (another program took some of it),
        the plan is halved and the same batch is tried again.
        """
        torch = _torch()
        if not isinstance(plan, BatchPlan):
            plan = BatchPlan.fixed(plan, self.max_len, "batch size")
        n = len(texts)
        out = np.zeros((n, len(self.codes)), dtype=np.float64)
        if n == 0:
            return out
        encoded = self.tokenizer([str(t) for t in texts], truncation=True,
                                 max_length=self.max_len)
        input_ids = encoded["input_ids"]
        lengths = [len(ids) for ids in input_ids]
        order = sorted(range(n), key=lambda i: -lengths[i])

        start = 0
        with torch.no_grad():
            while start < n:
                take = plan.batch_for(lengths[order[start]])
                index = order[start:start + take]
                batch = self.tokenizer.pad(
                    {"input_ids": [input_ids[i] for i in index]},
                    padding=True, return_tensors="pt")
                ids = batch["input_ids"].to(self.device)
                mask = batch["attention_mask"].to(self.device)
                try:
                    logits = self._logits(ids, mask)
                except torch.cuda.OutOfMemoryError:
                    del ids, mask
                    torch.cuda.empty_cache()
                    if not plan.back_off():
                        raise
                    continue
                out[index] = logits
                start += len(index)
                if progress is not None:
                    progress.update(len(index))
        if not self.temperature_folded:
            out = out / self.temperatures[None, :]
        return 1.0 / (1.0 + np.exp(-out))

    def _logits(self, ids, mask):
        torch = _torch()
        if self.device == "cuda" and self.autocast_dtype is not None:
            with torch.autocast("cuda", dtype=self.autocast_dtype):
                return self.model(input_ids=ids, attention_mask=mask).float().cpu().numpy()
        return self.model(input_ids=ids, attention_mask=mask).float().cpu().numpy()

    def release(self):
        torch = _torch()
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Hardware guard -- the most common failure becomes an instruction
# ---------------------------------------------------------------------------
def describe_hardware():
    torch = _torch()
    if not torch.cuda.is_available():
        return {"gpu": False, "name": None, "total_gb": 0.0}
    props = torch.cuda.get_device_properties(0)
    return {"gpu": True, "name": props.name,
            "total_gb": props.total_memory / (1024 ** 3)}


# MEASURED 2026-11-30 on an Intel i7-10700 (8 cores, 16 threads), no GPU,
# --batch-size 32, 4,000 SEC sentences through the command: MaterIA-Large 589 s
# (about 24,000 an hour, peak memory 5.0 GB), MaterIA-Lite 176 s (about 82,000 an
# hour, 3.4 GB). The figures below are rounded down.
CPU_SENTENCES_PER_HOUR = {"large": "20,000", "lite": "80,000"}


def check_hardware(variant, use_cpu=False):
    """Decide between the GPU and the processor. With use_cpu (--use-cpu) the run
    uses the processor whatever the machine has. Without it, a model whose GPU
    floor this machine does not meet stops and says what to do, so that a long
    run on the processor is never started by surprise. Adds "use_cpu"."""
    info = model_info(variant)
    need = float(info.get("min_gpu_gb", 0.0))
    hw = describe_hardware()
    if use_cpu:
        return dict(hw, use_cpu=True)
    if need <= 0.0:
        return hw
    if hw["gpu"] and hw["total_gb"] >= need:
        return hw

    if hw["gpu"]:
        have = f"this machine's GPU ({hw['name']}) has {hw['total_gb']:.1f} GB"
    else:
        have = "this machine has no usable GPU"
    speed = CPU_SENTENCES_PER_HOUR.get(variant, "")
    raise HardwareError(
        f"{info['name']} runs on a GPU with at least {need:.0f} GB of memory, "
        f"and {have}.\n\n"
        f"It also runs on the processor: add --use-cpu. An 8-core desktop "
        f"processor scores about {speed} sentences an hour; a laptop is usually "
        f"slower.\n\n"
        f"Or use the small model -- same 26 categories, same output file, about "
        f"three times faster on a processor:\n"
        f"    materia-lite <your file> -o <output file>"
    )


# ---------------------------------------------------------------------------
# The scorer the rest of the tool uses
# ---------------------------------------------------------------------------
class MateriaScorer:
    """Scores sentences on all 26 categories, whichever physical layout is used."""

    def __init__(self, variant: str, model_dir: "str | None" = None,
                 device: "str | None" = None, max_len: int = 256,
                 use_cpu: bool = False, quiet: bool = False) -> None:
        torch = _torch()
        if quiet:
            _silence_transformers()
        self.variant = variant
        self.info = model_info(variant)
        self.hardware = check_hardware(variant, use_cpu=use_cpu)

        root = resolve_model_dir(variant, model_dir)
        self.root = root
        self.layout = self.info["layout"]
        self.max_len = max_len
        if device is None and self.hardware.get("use_cpu"):
            device = "cpu"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if not os.path.isdir(root):
            raise UserError(
                f"I cannot find the model files for {self.info['name']}.\n"
                f"I looked in: {root}\n\n"
                + download_instruction(variant)
            )

        if self.layout == "single26":
            self.parts = {"ALL": root}
        elif self.layout == "dim5":
            self.parts = _resolve_dim5(root)
        else:
            raise UserError(f"unknown model layout {self.layout!r}")

        for name, path in self.parts.items():
            if not os.path.isdir(path):
                raise UserError(
                    f"I cannot find the model files for {self.info['name']}.\n"
                    f"I looked in: {path}\n\n"
                    + download_instruction(variant)
                )

    def score(self, texts, batch_size: int = 32, show_progress: bool = True):
        """(len(texts), 26) probabilities, columns in taxonomy.CODES order."""
        texts = list(texts)
        out = np.zeros((len(texts), len(CODES)), dtype=np.float64)
        index_of = {code: i for i, code in enumerate(CODES)}

        total = len(texts) * len(self.parts)
        progress = _progress_bar(total, show_progress)
        try:
            for name in self.parts:
                group = self.load_group(name)
                try:
                    scores = self.score_group(group, texts, batch_size, progress)
                finally:
                    group_codes = group.codes
                    group.release()
                for j, code in enumerate(group_codes):
                    if code in index_of:
                        out[:, index_of[code]] = scores[:, j]
        finally:
            if progress is not None:
                progress.close()
        return out

    # -- the pieces a chunked run drives one at a time ------------------------
    def load_group(self, name):
        """Load one model directory. The caller releases it."""
        return _HeadGroup(self.parts[name], self.device, max_len=self.max_len)

    def score_group(self, group, texts, plan, progress=None):
        """(len(texts), len(group.codes)) probabilities from a loaded group.

        `plan` is a calibration.BatchPlan or a plain batch size."""
        return self._score_with_oom_message(group, list(texts), plan, progress)

    def part_codes(self, name):
        """A part's category codes, read from its scoring_meta.json, no weights."""
        with open(os.path.join(self.parts[name], "scoring_meta.json")) as f:
            return json.load(f)["codes"]

    def _score_with_oom_message(self, group, texts, plan, progress):
        torch = _torch()
        try:
            return group.scores(texts, plan, progress=progress)
        except torch.cuda.OutOfMemoryError:
            remedies = ["close whatever else is using the GPU, and run again "
                        "(the same command resumes)",
                        "score on the processor: add --use-cpu"]
            if self.variant != "lite":
                remedies.append("use the small model:  materia-lite <your file> "
                                "-o <output>")
            raise HardwareError(
                f"The GPU ran out of memory while running {self.info['name']}.\n\n"
                f"It already halved its batches down to a single sentence, so the\n"
                f"card is too small or too busy for this model. To try:\n"
                + "".join(f"  {i}. {r}\n" for i, r in enumerate(remedies, 1))
            )


def _resolve_dim5(root):
    """Find the five dimension model folders under `root`."""
    parts = {}
    for dim in DIMS:
        exact = os.path.join(root, dim)
        if os.path.isdir(exact):
            parts[dim] = exact
            continue
        candidates = sorted(
            os.path.join(root, name) for name in os.listdir(root)
            if name.startswith(f"dim_{dim}_") and os.path.isdir(os.path.join(root, name))
        ) if os.path.isdir(root) else []
        if not candidates:
            raise UserError(
                f"I cannot find the '{dim}' part of MaterIA-Large under:\n"
                f"    {root}\n"
                f"Expected a folder named '{dim}' or 'dim_{dim}_<date>'."
            )
        parts[dim] = candidates[-1]
    return parts


def _silence_transformers():
    """Make --quiet mean quiet. The loading bars come from libraries, not from here.

    Both calls are best-effort: they are conveniences of particular library versions,
    and a run must not fail because one of them moved.
    """
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
    except Exception:
        pass
    try:
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()
    except Exception:
        pass


def _progress_bar(total, show, initial=0, desc="scoring", unit="sent"):
    if not show:
        return None
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return None
    return tqdm(total=total, initial=initial, unit=unit, desc=desc, smoothing=0.1)
