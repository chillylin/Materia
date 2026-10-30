"""Identity for everything the launcher stamps into its output.

WEIGHTS ARE IDENTIFIED BY WHAT THEY ARE, NOT BY WHAT THEY ARE CALLED
-------------------------------------------------------------------
A version string is a name someone gives weights, and before a release the
weights behind a name change: every checkpoint tested on the way to v1.0.0 would
have stamped "v1.0.0" into its output, and a file scored months ago could not be
traced to the tensors that produced it. So the identity stamped into every output
row is the WEIGHTS ID, a hash computed at run time from the files that decide the
scores (identity.py). It cannot be out of date and cannot be assigned by mistake.

Version numbers still exist, for people: the release pages (Zenodo, Hugging Face)
list each published version with its weights ID, and PUBLISHED_WEIGHTS below is
the same table, built into the program, so that a run can say "these are the
published MaterIA-Large v1.0.0 weights" -- or warn that they are not a published
release at all.

Three identities travel with every run, all recorded in the run manifest
(`<output>.manifest.json`):

    weights    the weights ID          e.g. "MaterIA-Large 3f9a1c2b7d4e" (+ full hash)
    mapping    the SICS->SASB map      e.g. "sics-sasb-2026-08-10"
    launcher   this program            e.g. "1.0.0"

The mapping and the launcher are code and data released with this program, so a
version string identifies them reliably.
"""

import os

from .tables import UserError

LAUNCHER_VERSION = "1.0.0"

# The SICS -> SASB materiality matrix shipped in materia_core/data/.
# Dated by the day it was pulled from the IFRS Foundation's Materiality Finder.
MAPPING_VERSION = "sics-sasb-2026-08-10"

# ---------------------------------------------------------------------------
# The two model families. A family is a size of model and how to get it; which
# weights a run actually used is the weights ID, not anything in this table.
# ---------------------------------------------------------------------------
# layout:
#   "single26"  one directory, one encoder, 26 heads
#   "dim5"      five directories, one per SASB dimension, 26 heads in total
#
# `cache_name` is the folder the weights are expected in, UNDER the user cache
# (~/.cache/materia, or $MATERIA_CACHE_DIR). It is not an absolute path: an absolute
# path here is a path on the machine that wrote it.
#
# `status` is "released" when the family's weights can be downloaded, "pending"
# while they cannot. A pending family gets no download URL, and a user who asks for
# it gets a sentence rather than a missing-folder error.
MODEL_REGISTRY = {
    "lite": {
        "name": "MaterIA-Lite",
        "status": "pending",
        "layout": "single26",
        "cache_name": "materia-lite",
        "doi": "10.5281/zenodo.22005195",   # reserved; nothing deposited yet
        "download_url": None,   # set at publication; see resolve_model_dir()
        "backbone": "deberta-v3-base",
        "storage_dtype": "fp16 on disk, upcast to fp32 for arithmetic",
        "min_gpu_gb": 0.0,  # runs on CPU at a usable speed
        "notes": "One 26-head encoder, ~376 MB. The laptop model. Until its weights "
                 "are published, run this variant with --model-dir.",
    },
    "large": {
        # The 26-head student distilled from the five dimension models: one encoder
        # in place of five, so the download is 1.7 GB rather than 8.5 GB and only
        # one model is ever loaded.
        "name": "MaterIA-Large",
        "status": "released",
        "layout": "single26",
        "cache_name": "materia-large",
        "doi": "10.5281/zenodo.22005141",
        "download_url": "https://doi.org/10.5281/zenodo.22005141",
        "backbone": "deberta-v3-large",
        "storage_dtype": "fp32",
        # MEASURED on the five-model layout this replaces: peak GPU allocation over a
        # full 26-category run at the default batch size was 2.2 GiB on an RTX 3070,
        # because the dimension models were loaded one at a time and freed. One large
        # encoder of the same shape is the same peak, so the floor is unchanged.
        "min_gpu_gb": 4.0,
        "notes": "One 26-head encoder, ~1.7 GB.",
    },
}

# ---------------------------------------------------------------------------
# Published weights: weights ID -> the version it was released as.
# ADDITIVE ONLY. An entry is added on the day the weights are published, with the
# ID printed by `materia-large --identify --model-dir <the deposited folder>`, and
# is never edited or removed afterwards: a published version is never retired, and
# an output stamped with its ID must stay recognisable for good. The release pages
# carry the same table; the two must agree.
#
# Weights that are not listed here -- every pre-release checkpoint, and any local
# modification -- still score normally and still stamp their own ID. The run only
# says that they are not a published release.
# ---------------------------------------------------------------------------
PUBLISHED_WEIGHTS = {
    # "<64-hex weights ID>": {"family": "large", "version": "v1.0.0",
    #                         "published": "YYYY-MM-DD",
    #                         "doi": "10.5281/zenodo.NNNNNNNN"},
}


def published_as(weights_id):
    """The PUBLISHED_WEIGHTS entry for a weights ID, or None."""
    return PUBLISHED_WEIGHTS.get(weights_id)


def model_info(variant):
    """Registry entry for 'lite' or 'large'.

    Raises UserError, not SystemExit: this is a library as well as a command, and a
    caller inside a notebook or a wrapper script must be able to catch a bad variant
    name the same way it catches every other input mistake.
    """
    try:
        return MODEL_REGISTRY[variant]
    except KeyError:
        raise UserError(f"unknown model variant {variant!r}; expected one of "
                        f"{sorted(MODEL_REGISTRY)}")


def cache_root():
    """Where downloaded weights live on this machine."""
    return os.environ.get("MATERIA_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "materia")


def resolve_model_dir(variant, model_dir=None):
    """Where the weights for `variant` are, in a fixed order of preference.

        1. --model-dir, if the caller passed one
        2. $MATERIA_LITE_DIR / $MATERIA_LARGE_DIR
        3. <cache root>/<cache_name>, i.e. ~/.cache/materia/materia-lite

    Nothing is downloaded here. If none of the three exists, the caller raises with
    download_instruction() -- naming the place to get the weights beats guessing at
    a fourth location.
    """
    info = model_info(variant)
    candidates = []
    if model_dir:
        candidates.append(("--model-dir", model_dir))
    env_name = f"MATERIA_{variant.upper()}_DIR"
    if os.environ.get(env_name):
        candidates.append((f"${env_name}", os.environ[env_name]))
    candidates.append(("the user cache",
                       os.path.join(cache_root(), info["cache_name"])))

    for _, path in candidates:
        if os.path.isdir(path):
            return path
    # Return the LAST candidate rather than None, so the caller's "I looked here"
    # message names a real place the user can put the folder.
    return candidates[-1][1]


def download_instruction(variant):
    """The paragraph a user needs when the weights are not on the machine."""
    info = model_info(variant)
    name = info["name"]
    where = os.path.join(cache_root(), info["cache_name"])
    url = info.get("download_url")
    if url:
        source = f"Download {name} from:\n    {url}\n"
    elif info.get("status") == "pending":
        source = (f"{name} has been designated but its weights are not published yet.\n"
                  f"{info.get('notes', '')}\n")
    else:
        source = (f"{name} is not yet published for download. Until it is, point the "
                  f"tool\nat a model folder you already have.\n")
    return (f"{source}"
            f"Then either unpack it to:\n"
            f"    {where}\n"
            f"or say where it is, once per shell:\n"
            f"    export MATERIA_{variant.upper()}_DIR=/path/to/the/model\n"
            f"or per run:\n"
            f"    materia-{variant} <your file> -o <output> --model-dir /path/to/the/model")


def version_block(identity):
    """The three identities, as they appear in the run manifest."""
    return {
        "weights": identity["stamp"],
        "weights_id": identity["weights_id"],
        "published_as": (identity["published"] or {}).get("version"),
        "mapping": MAPPING_VERSION,
        "launcher": LAUNCHER_VERSION,
    }
