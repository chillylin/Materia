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
(`<name>.manifest.json`, in the output folder beside the results):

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
# `folder_name` is the folder the weights are expected in, UNDER the program's own
# `model/` folder (or $MATERIA_MODEL_ROOT). The weights sit in plain sight beside the
# program, not in a hidden folder, so a user can open them and see what was
# downloaded. It is not an absolute path: an absolute path here is a path on the
# machine that wrote it.
#
# `status` is "released" when the family's weights can be downloaded, "pending"
# while they cannot. A pending family gets no download URL, and a user who asks for
# it gets a sentence rather than a missing-folder error.
MODEL_REGISTRY = {
    "lite": {
        "name": "MaterIA-Lite",
        "status": "released",
        "layout": "single26",
        "folder_name": "MaterIA-Lite",
        # `doi` is version 1.0.0; `concept_doi` is the record of all versions.
        "doi": "10.5281/zenodo.22005195",
        "concept_doi": "10.5281/zenodo.22005194",
        "download_url": "https://doi.org/10.5281/zenodo.22005195",
        "backbone": "deberta-v3-base",
        "storage_dtype": "fp16 on disk, upcast to fp32 for arithmetic",
        "min_gpu_gb": 0.0,  # runs on CPU at a usable speed
        "notes": "One 26-head encoder, ~376 MB. The laptop model.",
    },
    "large": {
        # The 26-head student distilled from the five dimension models: one encoder
        # in place of five, so the download is 1.7 GB rather than 8.5 GB and only
        # one model is ever loaded.
        "name": "MaterIA-Large",
        "status": "released",
        "layout": "single26",
        "folder_name": "MaterIA-Large",
        "doi": "10.5281/zenodo.22005141",
        "concept_doi": "10.5281/zenodo.22005140",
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
    "d40ccc383cdf9e643a3843c17ccbadd5b58952e245fae5a8288ef421beadbd94": {
        "family": "large", "version": "v1.0.0", "published": "2026-08-19",
        "doi": "10.5281/zenodo.22005141"},
    "c817d3ad34dc5cb5e5e1c8b9cf1d229c41c35b7eb9d23463aaad77d79388987a": {
        "family": "lite", "version": "v1.0.0", "published": "2026-08-19",
        "doi": "10.5281/zenodo.22005195"},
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


def program_dir():
    """The program's own folder, where it keeps model/ and its calibration log.

    A copy of the source (a git clone, or `pip install -e .`) has MaterIA's own
    pyproject.toml beside materia_core/, and the program folder is that folder. A copy installed
    from PyPI has no such file: materia_core/ sits among all the other installed
    packages, so the program folder is materia_core/ itself."""
    package = os.path.dirname(os.path.abspath(__file__))
    source = os.path.dirname(package)
    if _is_materia_project(os.path.join(source, "pyproject.toml")):
        return source
    # Installed from PyPI, or a copy of materia_core inside another project (a
    # vendored copy, a git submodule): the folder above belongs to someone else.
    return package


def _is_materia_project(pyproject):
    """True for MaterIA's own pyproject.toml (project name MaterIA-SASB)."""
    import re
    try:
        with open(pyproject, encoding="utf-8") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError):
        return False
    return re.search(r'^name\s*=\s*"MaterIA-SASB"\s*$', text, re.M | re.I) is not None


def model_root():
    """Where downloaded weights live: <program folder>/model, one folder per model."""
    return os.environ.get("MATERIA_MODEL_ROOT") or os.path.join(program_dir(), "model")


def default_model_dir(variant):
    """<program folder>/model/MaterIA-Large, or .../MaterIA-Lite."""
    return os.path.join(model_root(), model_info(variant)["folder_name"])


def resolve_model_dir(variant, model_dir=None):
    """Where the weights for `variant` are, in a fixed order of preference.

        1. --model-dir, if the caller passed one
        2. $MATERIA_LITE_DIR / $MATERIA_LARGE_DIR
        3. <program folder>/model/<folder_name>, e.g. model/MaterIA-Lite

    Nothing is downloaded here. If none of the three exists, the caller raises with
    download_instruction() -- naming the place to get the weights beats guessing at
    a fourth location.
    """
    model_info(variant)          # an unknown variant stops here, with a message
    candidates = []
    if model_dir:
        candidates.append(("--model-dir", model_dir))
    env_name = f"MATERIA_{variant.upper()}_DIR"
    if os.environ.get(env_name):
        candidates.append((f"${env_name}", os.environ[env_name]))
    candidates.append(("the program's model folder", default_model_dir(variant)))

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
    where = default_model_dir(variant)
    url = info.get("download_url")
    if url:
        source = (f"Download the files of {name} from:\n    {url}\n"
                  f"(config.json, model.safetensors, head.pt, scoring_meta.json and "
                  f"the tokenizer files).\n")
    elif info.get("status") == "pending":
        source = (f"{name} has been designated but its weights are not published yet.\n"
                  f"{info.get('notes', '')}\n")
    else:
        source = (f"{name} is not yet published for download. Until it is, point the "
                  f"tool\nat a model folder you already have.\n")
    return (f"{source}"
            f"Then either put them, all in one folder, at:\n"
            f"    {where}\n"
            f"(if you cannot write there, make a folder of your own, put the files\n"
            f"in a folder named {info['folder_name']} inside it, and set\n"
            f"MATERIA_MODEL_ROOT to your folder)\n"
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
