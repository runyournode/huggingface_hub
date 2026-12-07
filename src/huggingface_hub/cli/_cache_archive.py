# Copyright 2026-present, the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Export cached repos to a tar archive and import it into another cache (e.g. on an air-gapped machine).

The archive mirrors the cache layout (`<repo folder>/{refs,snapshots,blobs,.no_exist}` and shared store payloads
`blobs/<xx>/<xet_hash>`), symlinks included, so it can be imported as-is. Shared store payloads come first in the
archive: importing a repo blob that links to the store registers it in the store manifest, as a download would.
"""

import os
import posixpath
import re
import secrets
import shutil
import stat
import sys
import tarfile
import tempfile
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any

from huggingface_hub import constants
from huggingface_hub._local_folder import _create_cachedir_tag
from huggingface_hub._tree_cache import read_tree_cache
from huggingface_hub.errors import CLIError
from huggingface_hub.file_download import are_symlinks_supported
from huggingface_hub.utils import _shared_blobs
from huggingface_hub.utils._verification import HashAlgo, compute_file_hash
from huggingface_hub.utils.insecure_hashlib import sha256


_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_ETAG_ALGORITHMS: dict[int, HashAlgo] = {64: "sha256", 40: "git-sha1"}  # LFS files: sha256, others: git blob sha1
_HEX = re.compile(r"[0-9a-fA-F]+")
_COPY_BUFSIZE = 16 * 1024 * 1024


#### Export


def export_cache_archive(cache_dir: Path, roots: list[Path], output: Path, *, compress: bool) -> str:
    """Archive `roots` (paths inside `cache_dir`) and everything their symlinks point to.

    The archive is written next to `output` and moved in place once complete. Returns its sha256 hex digest.
    """
    entries = _collect_entries(cache_dir, roots)
    tmp_path = output.with_name(f".{output.name}.{secrets.token_hex(4)}.tmp")
    try:
        with tmp_path.open("xb") as f:
            writer = _HashingWriter(f)
            with (
                _compressed_writer(writer, compress) as stream,
                tarfile.open(fileobj=stream, mode="w|", format=tarfile.PAX_FORMAT) as tar,
            ):
                for rel in entries:
                    _add_entry(tar, cache_dir / rel, rel)
        os.replace(tmp_path, output)
    finally:
        tmp_path.unlink(missing_ok=True)
    return writer.sha256.hexdigest()


def _collect_entries(cache_dir: Path, roots: list[Path]) -> list[PurePosixPath]:
    """List `roots` recursively and follow symlinks, as paths relative to `cache_dir`. Link targets come first."""
    queue = deque(roots)
    seen: set[PurePosixPath] = set()
    entries: list[PurePosixPath] = []
    while queue:
        path = Path(os.path.normpath(queue.popleft()))
        try:
            rel = PurePosixPath(path.relative_to(cache_dir).as_posix())
        except ValueError:
            raise CLIError(f"Cannot export '{path}': it is outside of the cache directory '{cache_dir}'.") from None
        if not rel.parts or (
            _shared_blobs.REPO_FOLDER_REGEX.fullmatch(rel.parts[0]) is None
            and _store_blob_hash(rel.as_posix()) is None
        ):
            raise CLIError(f"Cannot export '{path}': not a cached repo file or shared blob.")
        if rel in seen:
            continue
        seen.add(rel)
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            raise CLIError(f"Cannot export '{path}': file not found (broken symlink?).") from None
        if stat.S_ISLNK(mode):
            link = os.readlink(path)
            if os.path.isabs(link):
                raise CLIError(f"Cannot export '{path}': absolute symlinks are not supported ('{link}').")
            queue.append(path.parent / link)
        elif stat.S_ISDIR(mode):
            queue.extend(sorted(path.iterdir()))
        elif not stat.S_ISREG(mode):
            raise CLIError(f"Cannot export '{path}': unsupported file type.")
        elif path.name.endswith(".incomplete"):
            continue  # interrupted download
        entries.append(rel)
    # Stable sort: link targets before links (store payloads, then repo blobs, then the rest in walk order, parents
    # before children). Import relies on it to link repo blobs to the store, or to copy link targets into the
    # snapshots when symlinks are not supported.
    entries.sort(
        key=lambda rel: 0 if rel.parts[0] == _shared_blobs.SHARED_BLOBS_DIR_NAME else 1 if _is_repo_blob(rel) else 2
    )
    return entries


def _add_entry(tar: tarfile.TarFile, path: Path, rel: PurePosixPath) -> None:
    # Build the header ourselves: no owner names, no hardlinks, normalized modes
    st = path.lstat()
    info = tarfile.TarInfo(rel.as_posix())
    info.mtime = int(st.st_mtime)
    if stat.S_ISLNK(st.st_mode):
        info.type = tarfile.SYMTYPE
        info.linkname = Path(os.readlink(path)).as_posix()
        info.mode = 0o777
        tar.addfile(info)
    elif stat.S_ISDIR(st.st_mode):
        info.type = tarfile.DIRTYPE
        info.mode = 0o755
        tar.addfile(info)
    else:
        info.size = st.st_size
        info.mode = 0o644
        with path.open("rb") as f:
            tar.addfile(info, f)


class _HashingWriter:
    """Write-only file wrapper computing the sha256 of what goes through it."""

    def __init__(self, fileobj: IO[bytes]) -> None:
        self._fileobj = fileobj
        self.sha256 = sha256()

    def write(self, data: Any) -> int:
        self.sha256.update(data)
        return self._fileobj.write(data)

    def flush(self) -> None:
        self._fileobj.flush()


@contextmanager
def _compressed_writer(fileobj: Any, compress: bool) -> Iterator[Any]:
    if not compress:
        yield fileobj
    elif sys.version_info >= (3, 14):
        from compression import zstd

        workers = min(os.cpu_count() or 1, zstd.CompressionParameter.nb_workers.bounds()[1])
        options: dict[int, int] = {
            zstd.CompressionParameter.checksum_flag: 1,
            zstd.CompressionParameter.nb_workers: workers,
        }
        with zstd.ZstdFile(fileobj, "w", options=options) as stream:
            yield stream
    else:
        zstandard = _import_zstandard(" Or pass `--compression none` to create an uncompressed archive.")
        with zstandard.ZstdCompressor(threads=-1, write_checksum=True).stream_writer(fileobj, closefd=False) as stream:
            yield stream


#### Import


@dataclass(frozen=True)
class ImportResult:
    repo_folders: set[str]  # imported repo folders, e.g. "models--org--name"
    verified: int  # snapshot files checked against their checksum after import
    unverified: int  # snapshot files without known checksum (no etag, no tree listing)


def import_cache_archive(archive: Path, cache_dir: Path) -> ImportResult:
    """Extract an archive made by `export_cache_archive` into `cache_dir`, then verify the written files.

    Every entry is validated before being written: only repo folders and shared store payloads, no path escaping the
    cache (`..`, absolute paths, symlinks pointing outside, writes through a symlinked directory), no special files.

    If the cache does not support symlinks (e.g. Windows without developer mode), snapshot files are written as regular
    files, as `hf download` does: blobs and store payloads are staged, then moved (or copied) into the snapshots.

    Once extracted, every snapshot file is read back and checked against its etag (sha256 for LFS files, git-sha1
    otherwise) or its tree listing entry, to catch corruption while writing. The archive checksum only covers transfer.
    Conversely, regular snapshot files (archive exported from a cache without symlinks) are turned into blobs and
    symlinks when the cache supports them, using the tree listing, as a download would store them.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    _create_cachedir_tag(cache_dir)  # as on download
    real_cache_dir = Path(os.path.realpath(cache_dir))
    symlinks = are_symlinks_supported(cache_dir)
    repo_folders: set[str] = set()
    staged: dict[str, Path] = {}  # without symlinks: link target (archive path) -> its current file
    links: dict[str, str] = {}  # without symlinks: repo blob symlink (archive path) -> its target (archive path)
    snapshot_files: dict[PurePosixPath, str | None] = {}  # imported snapshot file -> etag, if it links to a blob
    with (
        tempfile.TemporaryDirectory(dir=cache_dir, prefix=".import-") as staging_dir,
        archive.open("rb") as f,
        _decompressed_reader(f) as stream,
        tarfile.open(fileobj=stream, mode="r|") as tar,
    ):
        for member in tar:
            rel = _validate_member(member)
            is_store_blob = rel.parts[0] == _shared_blobs.SHARED_BLOBS_DIR_NAME
            if not is_store_blob:
                repo_folders.add(rel.parts[0])

            if not symlinks and (is_store_blob or _is_repo_blob(rel)):
                if member.issym():
                    links[rel.as_posix()] = _link_target(rel, member.linkname)
                else:
                    staged[rel.as_posix()] = Path(staging_dir, str(len(staged)))
                    _import_file(tar, member, staged[rel.as_posix()])
                continue

            if is_store_blob:
                with _extract(tar, member) as src:
                    if not _shared_blobs.store_shared_blob(
                        xet_hash=rel.name, cache_dir=cache_dir, fileobj=src, size=member.size
                    ):
                        raise CLIError(f"Could not write '{rel}' to the shared blob store of '{cache_dir}'.")
                continue

            if _is_snapshot_file(rel) and not member.isdir():
                target = PurePosixPath(_link_target(rel, member.linkname)) if member.issym() else None
                snapshot_files[rel] = target.name if target is not None and _is_repo_blob(target) else None

            dest = cache_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if Path(os.path.realpath(dest.parent)) != real_cache_dir / rel.parent:
                raise CLIError(f"Refusing to write '{rel}' through a symlinked directory.")
            if member.isdir():
                dest.mkdir(exist_ok=True)
            elif member.issym() and symlinks:
                _import_symlink(dest, rel, member.linkname, cache_dir)
            elif member.issym():
                _materialize_symlink(dest, rel, _link_target(rel, member.linkname), links, staged, Path(staging_dir))
            else:
                _import_file(tar, member, dest)

    for folder in repo_folders:
        (cache_dir / folder / "blobs").mkdir(exist_ok=True)  # always created by a download, even if left empty
    broken = [path for folder in sorted(repo_folders) for path in _broken_symlinks(cache_dir / folder)]
    if broken:
        details = "\n".join(f"  - {path}" for path in broken[:5])
        raise CLIError(f"Archive imported, but {len(broken)} symlink(s) are broken:\n{details}")
    verified, unverified = _verify_snapshot_files(cache_dir, snapshot_files, link_regular_files=symlinks)
    return ImportResult(repo_folders=repo_folders, verified=verified, unverified=unverified)


def _verify_snapshot_files(
    cache_dir: Path, files: dict[PurePosixPath, str | None], *, link_regular_files: bool
) -> tuple[int, int]:
    """Check imported snapshot files against their etag, or their tree listing entry. Returns (verified, unverified).

    Regular snapshot files come from a cache without symlinks. If `link_regular_files`, the verified ones are stored
    as `hf download` does with symlinks (see `_link_snapshot_file`).
    """
    corrupted: list[PurePosixPath] = []
    unverified = 0
    for rel, etag in sorted(files.items()):
        entry = None
        if etag is None:  # regular file (archive exported from a cache without symlinks): use the tree listing
            repo_folder, _, commit_hash, *path_in_repo = rel.parts
            entry = (read_tree_cache(str(cache_dir / repo_folder), commit_hash) or {}).get("/".join(path_in_repo))
            etag = entry.lfs_sha256 or entry.blob_id if entry is not None else None
        if etag is None or (algorithm := _ETAG_ALGORITHMS.get(len(etag))) is None or not _HEX.fullmatch(etag):
            unverified += 1
        elif compute_file_hash(cache_dir / rel, algorithm) != etag.lower():
            corrupted.append(rel)
        elif entry is not None and link_regular_files:
            _link_snapshot_file(cache_dir, rel, etag.lower(), entry.xet_hash)
    if corrupted:
        details = "\n".join(f"  - {rel}" for rel in corrupted[:5])
        repos = sorted({_cache_id(rel.parts[0]) for rel in corrupted})
        raise CLIError(
            f"{len(corrupted)} imported file(s) do not match their checksum:\n{details}\nThe archive checksum was valid,"
            " so they were corrupted while being written (disk or memory error?). Remove the repo with"
            f" 'hf cache rm {' '.join(repos)}' and import the archive again."
        )
    return len(files) - unverified, unverified


def _link_snapshot_file(cache_dir: Path, rel: PurePosixPath, etag: str, xet_hash: str | None) -> None:
    """Turn a verified regular snapshot file into the layout of a download with symlinks.

    The content becomes the repo blob `blobs/<etag>` (moved into the shared store if it is a Xet file) and the snapshot
    file a relative symlink to it.
    """
    snapshot_path = cache_dir / rel
    blob_path = cache_dir / rel.parts[0] / "blobs" / etag
    if not os.path.lexists(blob_path):  # otherwise same content already cached (e.g. by another revision)
        os.replace(snapshot_path, blob_path)
        if xet_hash is not None and _shared_blobs.shared_blobs_enabled():
            _shared_blobs.publish_blob_to_shared_store(  # best effort, as on download
                blob_path=str(blob_path),
                xet_hash=xet_hash,
                cache_dir=cache_dir,
                expected_size=os.path.getsize(blob_path),
            )
    tmp_link = snapshot_path.with_name(f".{snapshot_path.name}.{secrets.token_hex(4)}.tmp")
    try:
        os.symlink(os.path.relpath(blob_path, snapshot_path.parent), tmp_link)
        os.replace(tmp_link, snapshot_path)  # atomically replaces the regular file, if still there
    finally:
        tmp_link.unlink(missing_ok=True)


def _is_snapshot_file(rel: PurePosixPath) -> bool:
    """Whether `rel` is a `<repo folder>/snapshots/<commit>/<path in repo>` entry."""
    return len(rel.parts) >= 4 and rel.parts[1] == "snapshots"


def _cache_id(repo_folder: str) -> str:
    """'models--org--name' -> 'model/org/name', as listed by `hf cache ls`."""
    repo_type, _, repo_id = repo_folder.partition("--")
    return f"{constants.REPO_TYPES_MAPPING[repo_type]}/{repo_id.replace('--', '/')}"


def _validate_member(member: tarfile.TarInfo) -> PurePosixPath:
    rel = PurePosixPath(member.name)
    if rel.is_absolute() or not rel.parts or ".." in rel.parts:
        raise CLIError(f"Unsafe path in archive: '{member.name}'.")
    if rel.parts[0] == _shared_blobs.SHARED_BLOBS_DIR_NAME:
        valid = member.isfile() and _store_blob_hash(rel.as_posix()) is not None
    else:
        valid = _shared_blobs.REPO_FOLDER_REGEX.fullmatch(rel.parts[0]) is not None and (
            member.isfile() or member.isdir() or member.issym()
        )
    if not valid:
        raise CLIError(f"Unexpected entry in archive: '{member.name}'. Was it created by 'hf cache export'?")
    if member.issym():
        target = _link_target(rel, member.linkname)
        if posixpath.isabs(member.linkname) or target == "." or target.split("/")[0] == "..":
            raise CLIError(f"Unsafe symlink in archive: '{member.name}' -> '{member.linkname}'.")
    return rel


def _link_target(rel: PurePosixPath, linkname: str) -> str:
    """Archive path a symlink entry points to."""
    return posixpath.normpath(posixpath.join(rel.parent.as_posix(), linkname))


def _is_repo_blob(rel: PurePosixPath) -> bool:
    """Whether `rel` is a `<repo folder>/blobs/<etag>` entry."""
    return len(rel.parts) == 3 and rel.parts[1] == "blobs"


def _import_symlink(dest: Path, rel: PurePosixPath, linkname: str, cache_dir: Path) -> None:
    target = _link_target(rel, linkname)
    if (xet_hash := _store_blob_hash(target)) is not None and _is_repo_blob(rel):
        # Repo blob linking to the shared store: register it in the store manifest before creating the link
        try:
            size = (cache_dir / target).lstat().st_size
        except FileNotFoundError:
            raise CLIError(f"Invalid archive: '{rel}' points to '{target}', which is missing.") from None
        if not _shared_blobs.try_link_from_shared_store(
            blob_path=str(dest), xet_hash=xet_hash, cache_dir=cache_dir, expected_size=size
        ):
            raise CLIError(f"Could not link '{rel}' to the shared blob store of '{cache_dir}'.")
        return
    tmp_link = dest.with_name(f".{dest.name}.{secrets.token_hex(4)}.tmp")
    try:
        os.symlink(Path(linkname), tmp_link)  # native separators: "../x" does not resolve on Windows
        os.replace(tmp_link, dest)
    finally:
        tmp_link.unlink(missing_ok=True)


def _materialize_symlink(
    dest: Path, rel: PurePosixPath, target: str, links: dict[str, str], staged: dict[str, Path], staging_dir: Path
) -> None:
    """Write the content a snapshot symlink points to as a regular file at `dest` (no symlink support)."""
    target = links.get(target, target)  # repo blob linking to a store payload
    if (src := staged.get(target)) is None:
        raise CLIError(f"Invalid archive: '{rel}' points to '{target}', which is missing.")
    if src.parent == staging_dir:
        os.replace(src, dest)  # first use: move the staged file, as a download moves the blob
        staged[target] = dest
        return
    tmp_path = dest.with_name(f".{dest.name}.{secrets.token_hex(4)}.tmp")
    try:
        shutil.copyfile(src, tmp_path)  # content shared by several files: one copy each, as after downloads
        os.replace(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)


def _import_file(tar: tarfile.TarFile, member: tarfile.TarInfo, dest: Path) -> None:
    tmp_path = dest.with_name(f".{dest.name}.{secrets.token_hex(4)}.tmp")
    try:
        with _extract(tar, member) as src, tmp_path.open("xb") as f:
            shutil.copyfileobj(src, f, _COPY_BUFSIZE)
        os.utime(tmp_path, (member.mtime, member.mtime))
        os.replace(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)


@contextmanager
def _extract(tar: tarfile.TarFile, member: tarfile.TarInfo) -> Iterator[IO[bytes]]:
    src = tar.extractfile(member)
    if src is None:  # not a regular file, already excluded by `_validate_member`
        raise CLIError(f"Cannot read '{member.name}' from archive.")
    with src:
        yield src


def _broken_symlinks(folder: Path) -> Iterator[Path]:
    for root, dirs, files in os.walk(folder):
        for name in dirs + files:
            path = Path(root, name)
            if path.is_symlink() and not path.exists():
                yield path


@contextmanager
def _decompressed_reader(fileobj: IO[bytes]) -> Iterator[Any]:
    # Detect compression from the content, not the file name
    is_zstd = fileobj.read(len(_ZSTD_MAGIC)) == _ZSTD_MAGIC
    fileobj.seek(0)
    if not is_zstd:
        yield fileobj
    elif sys.version_info >= (3, 14):
        from compression import zstd

        with zstd.ZstdFile(fileobj, "r") as stream:
            yield stream
    else:
        zstandard = _import_zstandard()
        with zstandard.ZstdDecompressor().stream_reader(fileobj, closefd=False) as stream:
            yield stream


#### Helpers


def _store_blob_hash(rel: str) -> str | None:
    """Return the Xet hash if `rel` is a shared store payload path (`blobs/<xx>/<xet_hash>`), None otherwise."""
    xet_hash = posixpath.basename(rel)
    try:
        expected = _shared_blobs.shared_blob_path("", xet_hash).as_posix()
    except ValueError:  # not a valid Xet hash
        return None
    return xet_hash if rel == expected else None


def _import_zstandard(hint: str = "") -> Any:
    try:
        import zstandard
    except ImportError:
        raise CLIError(
            "zstd archives require Python 3.14+ or the `zstandard` package: "
            f"run `pip install 'huggingface_hub[zstd]'`.{hint}"
        ) from None
    return zstandard
