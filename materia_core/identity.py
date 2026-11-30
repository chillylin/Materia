"""The weights ID: what identifies a MaterIA model by its content.

WHAT IS HASHED
--------------
Exactly what decides the scores, and nothing else:

  * the files the model is loaded from -- encoder config and weights, the head,
    the tokenizer -- each hashed whole (SHA-256);
  * from scoring_meta.json, only the fields the arithmetic reads: the category
    codes, the per-head temperatures, whether the temperature is folded into the
    head, and the pooling. Its other contents (evaluation metrics, the paths the
    model was trained from) describe the model without changing a single score,
    so editing them must not change the ID;
  * the maximum sentence length, which the program applies and which changes the
    scores of long sentences.

The per-file hashes and those settings are written into one canonical JSON
document, and the weights ID is the SHA-256 of that document. Because the files
are hashed unpacked, the same weights have the same ID however they were zipped
or downloaded; a Zenodo or Hugging Face checksum of an archive is a different
number and is not this one.

The same weights stored at a different precision (an fp16 export of fp32 weights)
get a DIFFERENT ID. That is correct: their scores differ, if only slightly.

THE SHORT FORM
--------------
Every output row carries the family, the published version and the first
SHORT_LENGTH hex digits, e.g. "MaterIA-Large v1.0.0 (d40ccc383cdf)", or
"MaterIA-Large unpublished (3f9a1c2b7d4e)" for weights that are not a release. The
output folder and file names carry the same, e.g. "scored_MaterIA-Large-v1.0.0".
The run manifest carries the full ID and the per-file hashes, so a mismatch can be
traced to the file that differs.
"""

import hashlib
import json
import os

from .tables import UserError
from .version import download_instruction, model_info, published_as, resolve_model_dir

ID_SCHEME = "materia-weights-id-v1"
SHORT_LENGTH = 12

# Files that decide the scores, if present. config.json, the weights, the head and
# scoring_meta.json are required; the tokenizer files vary by tokenizer type.
REQUIRED_FILES = ("config.json", "model.safetensors", "head.pt")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json",
                   "special_tokens_map.json", "added_tokens.json", "spm.model",
                   "vocab.txt", "vocab.json", "merges.txt")
SCORING_FIELDS = ("codes", "temperature", "temperature_folded_into_head", "pool")


# File hashes already computed in this process, keyed by what would change if the
# file did. Held in memory only: a notebook or a test suite that scores many files
# with one model hashes it once, and nothing is written anywhere.
_HASHED = {}


def _sha256_file(path, block=1 << 22):
    st = os.stat(path)
    key = (os.path.realpath(path), st.st_size, st.st_mtime_ns)
    if key not in _HASHED:
        _HASHED[key] = _sha256_uncached(path, block)
    return _HASHED[key]


def _sha256_uncached(path, block):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(block)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def part_document(model_dir):
    """The hashed description of one model directory."""
    files = {}
    for name in REQUIRED_FILES + TOKENIZER_FILES:
        path = os.path.join(model_dir, name)
        if os.path.isfile(path):
            files[name] = _sha256_file(path)
        elif name in REQUIRED_FILES:
            raise UserError(f"'{model_dir}' is missing {name}, so it is not a "
                            f"complete MaterIA model folder.")
    meta_path = os.path.join(model_dir, "scoring_meta.json")
    if not os.path.isfile(meta_path):
        raise UserError(f"'{model_dir}' does not look like a MaterIA model folder "
                        f"(no scoring_meta.json).")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    scoring = {key: meta.get(key) for key in SCORING_FIELDS}
    return {"files": files, "scoring_meta": scoring}


def compute(parts, max_len):
    """The full weights ID and the document it hashes.

    `parts` maps part name -> model directory ({"ALL": dir} for one encoder, the
    five dimension names for the five-model layout).
    """
    document = {
        "scheme": ID_SCHEME,
        "max_len": int(max_len),
        "parts": {name: part_document(path) for name, path in sorted(parts.items())},
    }
    return hashlib.sha256(_canonical(document).encode("ascii")).hexdigest(), document


def identify(variant, parts, max_len):
    """Everything a run records about which weights it used."""
    info = model_info(variant)
    weights_id, document = compute(parts, max_len)
    published = published_as(weights_id)
    # If the table knows these weights as the OTHER family (Lite weights run with
    # materia-large), the stamp tells the truth about the weights.
    family = model_info(published["family"])["name"] if published else info["name"]
    short = weights_id[:SHORT_LENGTH]
    version = published["version"] if published else None
    return {
        "family": family,
        "weights_id": weights_id,
        "short_id": short,
        "version": version,
        # In every output row: the version a reader cites, and the ID that proves it.
        "stamp": (f"{family} {version} ({short})" if version
                  else f"{family} unpublished ({short})"),
        # In the names of the output folder and files.
        "label": (f"{family}-{version}" if version
                  else f"{family}-unpublished-{short}"),
        "scheme": ID_SCHEME,
        "published": published,
        "family_mismatch": bool(published and published["family"] != variant),
        "document": document,
    }


def describe(identity):
    """One line for the console: what these weights are."""
    published = identity["published"]
    if published:
        return (f"{identity['stamp']}  = published {identity['family']} "
                f"{published['version']}, DOI {published.get('doi')}")
    return (f"{identity['stamp']}  -- NOT a published release (a pre-release or "
            f"modified model)")


def main_identify(variant, model_dir=None, max_len=256):
    """`materia-<variant> --identify`: print the weights ID and stop."""
    from .scoring import _resolve_dim5

    info = model_info(variant)
    root = resolve_model_dir(variant, model_dir)
    if not os.path.isdir(root):
        raise UserError(f"I cannot find the model files for {info['name']}.\n"
                        f"I looked in: {root}\n\n" + download_instruction(variant))
    parts = {"ALL": root} if info["layout"] == "single26" else _resolve_dim5(root)
    identity = identify(variant, parts, max_len)
    print(f"model folder  {os.path.abspath(root)}")
    print(f"weights       {describe(identity)}")
    print(f"weights ID    {identity['weights_id']}")
    print(f"scheme        {identity['scheme']}  (max_len {max_len})")
    for part, doc in identity["document"]["parts"].items():
        label = "" if part == "ALL" else f"[{part}] "
        for name, digest in doc["files"].items():
            print(f"  {label}{name:<24} {digest}")
    if identity["family_mismatch"]:
        print(f"Note: these are {identity['family']} weights; "
              f"run them with materia-{identity['published']['family']}.")
    return identity
