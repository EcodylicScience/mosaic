"""A content digest for a file that identity has to name but cannot recompute.

Model weights are the case this exists for. ``resolve_model`` accepts either a
training run identity or a bare filesystem path, and a path is a mutable key:
swap the file and every consumer reuses output produced by different weights,
reporting a cache hit. A digest is what makes those weights identifiable when
there is no run to name them by.

Deliberately not ``hash_params``. That digests a JSON payload, and a weights file
is bytes -- ``json.dumps`` cannot carry three hundred megabytes. Its fixed width
is also an argument about identifier namespaces, and importing that constraint
here would be borrowing a reason that does not apply.

:func:`md5_digest` is apart from it and means *source-file provenance*: it is the
``md5`` column on a raw row, copied into the tracks and label indexes and given to
every registered converter. Keeping a model digest distinguishable from it is worth
one function.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import BinaryIO, Final

__all__ = [
    "MODEL_DIGEST_HEX",
    "file_digest",
    "handle_digest",
    "listing_digest",
    "md5_digest",
    "output_digest",
    "output_digest_or_blank",
]

MODEL_DIGEST_HEX: Final = 16
"""Hex characters kept from the digest -- 64 bits.

Wider than ``hash_params``'s ten, on purpose. That width is argued inside one
``features/<name>/`` directory, where the birthday bound at a thousand distinct
parameter sets is 4.5e-7. A weights digest has no such namespace: it is compared
across machines and across years of retraining, so the population it must stay
distinct within is much larger and has no boundary to bound it.
"""


def md5_digest(path: Path, *, chunk: int = 1 << 20) -> str:
    """The raw-source checksum recorded in a raw index and compared with a file.

    Still md5, deliberately, though identity elsewhere is sha1 (``hash_params``)
    and blake2b (``mosaic-media``'s content digest). The column is named ``md5``
    and its value is copied verbatim into ``TracksIndexRow.source_md5``, the
    label index, and every one of the six registered label converters -- one of
    which, ``label_converter_template.py``, is the documented extension point a
    third-party converter is written against. Renaming it there would break an
    out-of-tree converter with no error, only an empty cell, which is the rename
    the migration rule forbids. The algorithm rides *inside* the composition
    payload instead (see ``composition``), so switching it later changes every
    digest rather than producing an incomparable one that looks comparable.
    """
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def file_digest(path: Path, *, chunk: int = 1 << 20) -> str:
    """A blake2b digest of *path*'s bytes, as ``MODEL_DIGEST_HEX`` hex characters.

    blake2b to match ``mosaic-media``'s content hashing, so a reader who knows
    one knows the other. Streamed in 1 MiB chunks: a weights file does not fit
    comfortably in memory and there is no reason to ask it to.

    **Cost, stated because it is paid on every op invocation:** one full read of
    the file, roughly 0.3 s for a 300 MB ``best.pt`` -- on a job that then loads
    the same bytes onto a GPU and runs for minutes. Not cached, because the thing
    a cache would key on is the path, and a mutable path is the defect this
    function exists to close.

    **What it means, and does not.** "These exact weights", not "this training".
    Two identical trainings produce different bytes under nondeterministic CUDA,
    so this digest cannot say two models are the same model. For a *registered*
    model that never matters -- the training run identity names it and this is
    only recorded beside it. It surfaces only on the bare-path escape hatch,
    where there is nothing better to say.
    """
    with path.open("rb") as handle:
        return handle_digest(handle, chunk=chunk)


def handle_digest(handle: BinaryIO, *, chunk: int = 1 << 20) -> str:
    """The digest :func:`file_digest` gives, of what *handle* holds from its position.

    A caller that digests a file and then reads it from one open handle gets
    both from one file, whatever happens to the path in between. The handle is
    left at its end.
    """
    digest = hashlib.blake2b(digest_size=MODEL_DIGEST_HEX // 2)
    while True:
        block = handle.read(chunk)
        if not block:
            break
        digest.update(block)
    return digest.hexdigest()


def output_digest(path: Path) -> str:
    """The digest an index row records for the output at *path*.

    A file is digested by its bytes (:func:`file_digest`). A directory, such as a
    frame run or a tracker's working directory, is digested by its listing
    (:func:`listing_digest`).

    Raises:
        FileNotFoundError: *path* does not exist.
    """
    if not path.is_dir():
        return file_digest(path)
    return listing_digest(
        (name, member.stat().st_size)
        for member in path.rglob("*")
        if not _is_hidden(name := member.relative_to(path).as_posix())
        and member.is_file()
    )


def _is_hidden(name: str) -> bool:
    """Whether *name*, a POSIX path below a directory, is left out of its listing."""
    return any(part.startswith(".") for part in name.split("/"))


def listing_digest(entries: Iterable[tuple[str, int]]) -> str:
    """The digest of a directory that holds the files *entries* lists.

    The listing is the relative path and the size of each file, in sorted order, so
    the digest costs no read of a file's content and is the same wherever the
    directory is. An entry whose name begins with ``.``, and everything under such a
    directory, is left out: a claim marker, a takeover token or a temporary file of a
    writer that is still running is no part of what the directory holds.

    Args:
        entries: Each file's POSIX path below the directory, and its size.
    """
    digest = hashlib.blake2b(digest_size=MODEL_DIGEST_HEX // 2)
    for name, size in sorted(entries):
        if not _is_hidden(name):
            digest.update(f"{name}\0{size}\n".encode())
    return digest.hexdigest()


def output_digest_or_blank(path: Path) -> str:
    """:func:`output_digest` of *path*, or ``""`` when it cannot be read.

    A row that records an output its writer did not stage measures it here. A blank
    digest is a row read unchecked.
    """
    try:
        return output_digest(path)
    except OSError:
        return ""
