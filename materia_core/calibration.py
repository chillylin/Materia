"""How many sentences to put on the GPU at once -- measured once per machine.

THE PROBLEM
-----------
The right batch size depends on the machine. Too large and the GPU runs out of
memory; too small and a large GPU sits mostly idle. Past a point a larger batch
buys nothing, because the GPU is already computing as fast as it can, and only
costs memory. No fixed default is right for both a laptop and a data-centre card.

WHAT IS MEASURED
----------------
A short probe runs the model on batches of maximum-length sentences (the worst
case: the scorer sees its longest sentences first), doubling the batch until the
GPU runs out of memory or throughput stops improving by at least MIN_GAIN. The
smallest batch within CHOOSE_WITHIN of the best throughput is kept: it is as fast
as the best and leaves memory to spare.

The result is stored as a TOKEN budget (batch x maximum length), not a batch
size. Attention costs grow faster than linearly with length, so a budget measured
at the maximum length is safe for every shorter batch, and lets a batch of short
sentences ("Thank you.") be far larger than a batch of long ones.

ONCE PER MACHINE, AND ONLY FOR THAT MACHINE
--------------------------------------------
The result is written to a calibration log, `calibration.json`, in the launcher's
own folder, keyed by a fingerprint of everything that decides the answer: the GPU model, its memory,
its compute capability, the PyTorch/CUDA versions, the half-precision mode, and
the model architecture. A later run reads the log and reuses an entry only if its
fingerprint matches the machine it is running on. A log copied to a different
machine therefore matches nothing there and that machine calibrates itself; it
can never hand over a batch size measured on other hardware.

The fingerprint describes the hardware, not the individual computer: two
machines with the same GPU model, memory and software share an entry, which is
correct (they have the same answer) and spares each node of a cluster its own
probe.

WHERE THE LOG LIVES, AND WHERE IT DOES NOT
-------------------------------------------
Only inside the launcher's own folder, so that deleting the folder removes every
trace of the program. Nothing is written to the user's home directory or any
other shared place. When the launcher is installed into Python's site-packages
(a plain `pip install`), or its folder is not writable, there is no such place:
the log is not kept and a large run measures again each time, which costs about
a minute. MATERIA_CALIBRATION_LOG names a file explicitly for anyone who wants
the log somewhere else.

If the GPU later runs out of memory anyway -- another program is using part of
it -- the scorer halves the budget for the rest of that run and carries on. That
is a fact about the moment, not the machine, so it is not written to the log.
"""

import datetime as _dt
import hashlib
import json
import os
import platform
import time


CALIBRATION_VERSION = 1
LOG_NAME = "calibration.json"

FIRST_BATCH = 8
MAX_BATCH = 1024        # also the cap on a batch of very short sentences
MIN_GAIN = 0.10         # keep doubling only while throughput rises by 10%+
CHOOSE_WITHIN = 0.95    # then keep the smallest batch within 5% of the best
TIMED_PASSES = 2

# Below this many distinct sentences a probe costs more than it can save, so a
# run with no matching log entry uses DEFAULT_BATCH and writes nothing.
MIN_SENTENCES_TO_CALIBRATE = 10_000
DEFAULT_BATCH = 32


class BatchPlan:
    """The batch limits a run scores with, and where they came from."""

    def __init__(self, max_batch, max_tokens, source, fingerprint_sha256=None,
                 log_path=None):
        self.max_batch = int(max_batch)
        self.max_tokens = int(max_tokens)
        self.source = source
        self.fingerprint_sha256 = fingerprint_sha256
        self.log_path = log_path
        self.backoffs = 0

    @classmethod
    def fixed(cls, batch_size, max_len, source):
        """A plain batch size: every batch holds `batch_size` sentences."""
        return cls(batch_size, int(batch_size) * int(max_len), source)

    def batch_for(self, length):
        """How many sentences of `length` tokens go in one batch."""
        return max(1, min(self.max_batch, self.max_tokens // max(1, length)))

    def back_off(self):
        """Halve after an out-of-memory error. False if there is nothing left."""
        if self.max_batch <= 1:
            return False
        self.max_batch = max(1, self.max_batch // 2)
        self.max_tokens = max(1, self.max_tokens // 2)
        self.backoffs += 1
        return True

    def describe(self):
        return {"source": self.source, "max_batch": self.max_batch,
                "max_tokens_per_batch": self.max_tokens,
                "out_of_memory_backoffs": self.backoffs,
                "fingerprint_sha256": self.fingerprint_sha256,
                "calibration_log": self.log_path}


def log_path():
    """Where the calibration log is kept, or None if there is nowhere suitable."""
    explicit = os.environ.get("MATERIA_CALIBRATION_LOG")
    if explicit:
        return explicit
    package = os.path.dirname(os.path.abspath(__file__))
    program = os.path.dirname(package)
    parts = {p.lower() for p in package.replace("\\", "/").split("/")}
    if parts & {"site-packages", "dist-packages"}:
        return None
    if not os.access(program, os.W_OK):
        return None
    return os.path.join(program, LOG_NAME)


def fingerprint(model_dir, max_len, autocast_dtype):
    """Everything that decides the right batch size on this machine."""
    import torch
    props = torch.cuda.get_device_properties(0)
    with open(os.path.join(model_dir, "config.json"), "rb") as f:
        architecture = hashlib.sha256(f.read()).hexdigest()
    fp = {
        "calibration_version": CALIBRATION_VERSION,
        "system": platform.system(),
        "machine": platform.machine(),
        "gpu": props.name,
        "gpu_memory_bytes": int(props.total_memory),
        "gpu_compute_capability": f"{props.major}.{props.minor}",
        "gpu_multiprocessors": int(props.multi_processor_count),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "half_precision": str(autocast_dtype).replace("torch.", "") if autocast_dtype
                          else "none",
        "model_architecture_sha256": architecture,
        "max_len": int(max_len),
    }
    sha = hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()
    return fp, sha


def read_log(path):
    """The log's entries, or [] if it is missing or unreadable.

    An unreadable log is not an error: the worst case is one more calibration,
    and the rewrite repairs the file.
    """
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        entries = data.get("entries", [])
        return entries if isinstance(entries, list) else []
    except (OSError, ValueError, AttributeError):
        return []


def find_entry(entries, sha):
    """The entry for this fingerprint. The full fingerprint is re-hashed, so an
    entry whose recorded hash was edited by hand does not match."""
    for entry in reversed(entries):
        fp = entry.get("fingerprint")
        if not isinstance(fp, dict):
            continue
        if hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest() != sha:
            continue
        if entry.get("fingerprint_sha256") == sha and entry.get("max_tokens_per_batch"):
            return entry
    return None


def write_entry(path, entry):
    """Add or replace this fingerprint's entry; atomic, other entries kept.

    Returns False if the log could not be written. On Windows a file that another
    process has open (a second MaterIA run, a virus scanner) cannot be replaced;
    the measurement is still good for this run, so that is a note, not a stop.
    """
    try:
        _write_entry(path, entry)
        return True
    except OSError:
        return False


def _write_entry(path, entry):
    entries = [e for e in read_log(path)
               if e.get("fingerprint_sha256") != entry["fingerprint_sha256"]]
    entries.append(entry)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"format": 1,
                   "about": "MaterIA batch-size calibration. Each entry is valid "
                            "only on hardware matching its fingerprint; see "
                            "materia_core/calibration.py.",
                   "entries": entries}, f, indent=2)
    os.replace(tmp, path)


def probe(model, device, max_len, autocast_dtype, vocab_size, say=print):
    """Time the model on maximum-length batches of doubling size."""
    import torch
    results = []
    generator = torch.Generator().manual_seed(0)
    batch = FIRST_BATCH
    best = 0.0
    while batch <= MAX_BATCH:
        ids = torch.randint(5, max(6, vocab_size), (batch, max_len),
                            generator=generator).to(device)
        mask = torch.ones_like(ids)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            with torch.no_grad():
                _forward(model, ids, mask, autocast_dtype)       # warm-up
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(TIMED_PASSES):
                    _forward(model, ids, mask, autocast_dtype)
                torch.cuda.synchronize()
                seconds = (time.perf_counter() - start) / TIMED_PASSES
        except torch.cuda.OutOfMemoryError:
            del ids, mask
            torch.cuda.empty_cache()
            results.append({"batch": batch, "out_of_memory": True})
            say(f"    batch {batch:>5}: out of GPU memory")
            break
        rate = batch / seconds
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        results.append({"batch": batch, "seconds_per_batch": round(seconds, 4),
                        "sentences_per_second": round(rate, 1),
                        "peak_gpu_gb": round(peak, 2)})
        say(f"    batch {batch:>5}: {rate:8.1f} sentences/s at {max_len} tokens, "
            f"{peak:.1f} GB")
        del ids, mask
        if best and rate < best * (1 + MIN_GAIN):
            break
        best = max(best, rate)
        batch *= 2
    torch.cuda.empty_cache()
    return results


def choose(results):
    """The smallest batch within CHOOSE_WITHIN of the best measured throughput."""
    timed = [r for r in results if "sentences_per_second" in r]
    if not timed:
        return None
    best = max(r["sentences_per_second"] for r in timed)
    return min(r["batch"] for r in timed
               if r["sentences_per_second"] >= CHOOSE_WITHIN * best)


def _forward(model, ids, mask, autocast_dtype):
    import torch
    if autocast_dtype is not None:
        with torch.autocast("cuda", dtype=autocast_dtype):
            return model(input_ids=ids, attention_mask=mask)
    return model(input_ids=ids, attention_mask=mask)


def plan_for(group, n_sentences, batch_size=None, recalibrate=False, quiet=False):
    """Decide the batch limits for a run on a loaded model group."""
    say = (lambda *_: None) if quiet else (lambda m: print(m, flush=True))
    if batch_size:
        return BatchPlan.fixed(batch_size, group.max_len, "--batch-size")
    if group.device != "cuda":
        return BatchPlan.fixed(DEFAULT_BATCH, group.max_len, "default (no GPU)")

    fp, sha = fingerprint(group.dir, group.max_len, group.autocast_dtype)
    path = log_path()
    entry = (None if recalibrate or path is None
             else find_entry(read_log(path), sha))
    if entry is not None:
        say(f"  batch size   from the calibration log for this machine "
            f"({entry['max_batch_at_max_len']} sentences at {group.max_len} tokens)")
        return BatchPlan(entry["max_batch"], entry["max_tokens_per_batch"],
                         "calibration log", sha, path)
    if n_sentences < MIN_SENTENCES_TO_CALIBRATE and not recalibrate:
        return BatchPlan.fixed(DEFAULT_BATCH, group.max_len,
                               "default (input too small to calibrate)")

    say(f"  calibrating  first large run on this machine ({fp['gpu']}); "
        f"measuring batch sizes once:")
    results = probe(group.model, group.device, group.max_len, group.autocast_dtype,
                    group.tokenizer.vocab_size, say)
    chosen = choose(results)
    if chosen is None:
        say(f"  calibration  even a batch of {FIRST_BATCH} did not fit; using 1 and "
            f"backing off further if needed")
        return BatchPlan.fixed(1, group.max_len, "calibration failed")
    entry = {
        "fingerprint_sha256": sha,
        "fingerprint": fp,
        "calibrated": _dt.datetime.now().isoformat(timespec="seconds"),
        "max_batch_at_max_len": chosen,
        "max_tokens_per_batch": chosen * group.max_len,
        "max_batch": MAX_BATCH,
        "rule": f"smallest batch within {CHOOSE_WITHIN:.0%} of the best measured "
                f"throughput; doubling stopped at <{MIN_GAIN:.0%} gain or out of "
                f"memory",
        "probe": results,
    }
    if path is None:
        say(f"  calibration  chose {chosen} sentences at {group.max_len} tokens; not "
            f"saved, because the launcher is installed where it should not write "
            f"(set MATERIA_CALIBRATION_LOG to keep it)")
    elif write_entry(path, entry):
        say(f"  calibration  chose {chosen} sentences at {group.max_len} tokens; "
            f"saved to {path}")
    else:
        say(f"  calibration  chose {chosen} sentences at {group.max_len} tokens; "
            f"could NOT save it to {path} (in use or read-only), so the next "
            f"large run will measure again")
    return BatchPlan(MAX_BATCH, chosen * group.max_len, "calibrated now", sha, path)
