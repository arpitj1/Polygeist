"""Reusable prepared Linalg specification libraries.

`match_v2.Library` parses the imported library IR and derives the scalar
templates of every specification. That work depends only on the library text,
the specification manifests and the parsing code, never on the application,
so it is stored once and reused by later compilations:

  * POLYGEIST_LIBRARY_PREPARED_DIR: read-only entries prepared with the
    installation (see `main` below);
  * POLYGEIST_LIBRARY_CACHE_DIR: per-user entries written on a miss, default
    $XDG_CACHE_HOME/polygeist/library.

POLYGEIST_LIBRARY_NO_CACHE=1 disables both. Entries are keyed by a content
hash of all inputs, so an edited input simply misses; any unreadable, stale or
incompatible entry falls back to ordinary construction. Every load creates new
objects, because callers filter and may mutate the library.

Scalar templates are Egglog expressions. Their declaration tables hold Python
callables and are not serialized; a restored expression uses the declarations
of the current `kernel_match.Term` class. Egglog's interned declarations are
rebuilt through their constructors, so cached hashes are never restored.

The view-normalized library text (compiler output, see
spec_match.normalized_library) is stored the same way, keyed by the original
text, the option and the compiler's content hash.

Usage (installation time):
  library_prepared.py --output DIR [--normalization OPTION ...]
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time

FORMAT = 1
_MEMORY: dict[str, bytes] = {}


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _disabled() -> bool:
    return os.environ.get("POLYGEIST_LIBRARY_NO_CACHE", "0") != "0"


def user_directory() -> Path:
    default = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "polygeist/library"
    return Path(os.environ.get("POLYGEIST_LIBRARY_CACHE_DIR", default))


def key(M, text: str) -> str:
    """Hash everything Library construction reads besides its path."""
    try:
        egglog = importlib.metadata.version("egglog")
    except importlib.metadata.PackageNotFoundError:
        egglog = "unavailable"
    h = hashlib.sha256()
    h.update(json.dumps([FORMAT, sys.version, egglog, M.Spec.__module__,
                         M.KM.__name__, M.ML.__name__]).encode())
    h.update(b"library\0" + _digest(text.encode()).encode())
    for path in sorted((M.SPEC_DIR / "manifest").glob("*.json")):
        h.update(b"manifest\0" + path.name.encode() + b"\0" + _digest(path.read_bytes()).encode())
    for module in (M, M.KM, M.ML, sys.modules[__name__]):
        path = Path(module.__file__)
        h.update(b"source\0" + path.name.encode() + b"\0" + _digest(path.read_bytes()).encode())
    return h.hexdigest()


def _declarations():
    from egglog.declarations import Declarations
    return Declarations


class _Pickler(pickle.Pickler):
    def __init__(self, stream):
        super().__init__(stream, protocol=pickle.HIGHEST_PROTOCOL)
        self._declarations = _declarations()

    def persistent_id(self, obj):
        if isinstance(obj, self._declarations):
            return "egglog-declarations"
        return None

    def reducer_override(self, obj):
        cls = type(obj)
        if cls.__module__ == "egglog.declarations" and dataclasses.is_dataclass(obj):
            fields = dataclasses.fields(obj)
            if not all(f.init for f in fields):
                raise pickle.PicklingError(f"cannot rebuild {cls.__qualname__}")
            return cls, tuple(getattr(obj, f.name) for f in fields)
        return NotImplemented


class _Unpickler(pickle.Unpickler):
    def __init__(self, stream, term):
        super().__init__(stream)
        self._term = term

    def persistent_load(self, pid):
        if pid != "egglog-declarations":
            raise pickle.UnpicklingError(f"unknown persistent object {pid!r}")
        return self._term.__egg_decls__


def dumps(state: dict) -> bytes:
    stream = io.BytesIO()
    _Pickler(stream).dump(state)
    return stream.getvalue()


def loads(M, payload: bytes) -> dict:
    state = _Unpickler(io.BytesIO(payload), M.KM.Term).load()
    if not isinstance(state, dict) or not isinstance(state.get("specs"), list):
        raise ValueError("malformed prepared library")
    return state


def _read(path: Path, expected: str):
    record = pickle.loads(path.read_bytes())  # header: plain types only
    if (not isinstance(record, dict) or record.get("format") != FORMAT or
            record.get("key") != expected or
            record.get("sha256") != _digest(record.get("payload", b""))):
        return None
    return record["payload"]


def _event(status, entry, elapsed):
    path = os.environ.get("POLYGEIST_LIBRARY_CACHE_LOG")
    if path:
        with open(path, "a") as stream:
            stream.write(json.dumps(dict(status=status, key=entry, seconds=elapsed)) + "\n")


def _find(entry: str):
    """(payload, status) from memory, the installation or the user cache."""
    if entry in _MEMORY:
        return _MEMORY[entry], "memory_hit"
    sources = []
    if os.environ.get("POLYGEIST_LIBRARY_PREPARED_DIR"):
        sources.append((Path(os.environ["POLYGEIST_LIBRARY_PREPARED_DIR"]), "prepared_hit"))
    sources.append((user_directory(), "hit"))
    for directory, status in sources:
        try:
            payload = _read(directory / (entry + ".pkl"), entry)
        except Exception:  # noqa: BLE001 - unreadable entry; try the next source
            payload = None
        if payload is not None:
            return payload, status
    return None, None


def derived_text(parts: list, build) -> str:
    """Text that is a deterministic function of `parts`, e.g. the view-normalized
    library: `parts` must name every input (content hashes, options, compiler).
    Stored and looked up like prepared libraries; `build()` on any miss."""
    if _disabled():
        return build()
    started = time.monotonic()
    try:
        entry = "text-" + _digest(json.dumps([FORMAT] + list(parts)).encode())
        payload, status = _find(entry)
        if payload is not None:
            text = payload.decode()
            _MEMORY[entry] = payload
            _event(status, entry, time.monotonic() - started)
            return text
    except Exception:  # noqa: BLE001 - any cache problem means rebuild
        entry = None
    text = build()
    if entry is not None:
        try:
            payload = text.encode()
            _MEMORY[entry] = payload
            publish(user_directory(), entry, payload)
            _event("miss", entry, time.monotonic() - started)
        except Exception:  # noqa: BLE001 - a read-only cache must not stop matching
            pass
    return text


def load(M, text: str):
    """Fresh Library state for `text`, or None to construct it normally."""
    if _disabled():
        return None
    started = time.monotonic()
    try:
        entry = key(M, text)
        payload, status = _find(entry)
        if payload is None:
            return None
        state = loads(M, payload)
        _MEMORY[entry] = payload
        _event(status, entry, time.monotonic() - started)
        return state
    except Exception:  # noqa: BLE001 - any cache problem means rebuild
        return None


def publish(directory: Path, entry: str, payload: bytes, mode: int = 0o644) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    record = pickle.dumps(dict(format=FORMAT, key=entry, sha256=_digest(payload),
                               payload=payload), protocol=pickle.HIGHEST_PROTOCOL)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, delete=False, suffix=".tmp") as stream:
            temporary = Path(stream.name)
            stream.write(record)
        temporary.chmod(mode)
        target = directory / (entry + ".pkl")
        temporary.replace(target)
        return target
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save(M, text: str, state: dict) -> None:
    """Record a freshly built library in the per-user cache; never fail."""
    if _disabled():
        return
    started = time.monotonic()
    try:
        entry = key(M, text)
        payload = dumps(state)
        _MEMORY[entry] = payload
        publish(user_directory(), entry, payload)
        _event("miss", entry, time.monotonic() - started)
    except Exception:  # noqa: BLE001 - a read-only or broken cache must not stop matching
        pass


def fingerprint(library) -> str:
    """Canonical description used to check a restored library against a fresh one."""
    def spec(s):
        return [s.name, s.order, s.func.name, s.func.args, s.func.text, s.meta,
                s.entry.name, s.entry.form, s.entry.element_type,
                [[str(t.body), [str(x) for x in t.body_per_yield or []], t.num_ins, t.num_outs,
                  t.reduction_dim_count, t.parallel_dim_count] for t in s.entry.steps],
                [[g.idx, g.start, g.end, g.text] for g in s.generics],
                sorted(s.gidx.items()),
                sorted((k, repr(dataclasses.asdict(v))) for k, v in s.gbs.items()),
                s.yields, [s.yield_op.idx, s.yield_op.text], s.params]
    data = dict(text=library.text, entries=library.entries,
                ops=[[o.idx, o.name, o.start, o.end, o.text] for o in library.mod.ops],
                specs=[spec(s) for s in library.specs])
    return _digest(json.dumps(data, sort_keys=True, default=repr).encode())


def prepare(M, path: Path, output: Path) -> dict:
    """Build a library freshly, publish it and check the restored copy."""
    M.import_kernel_match(path)
    previous = os.environ.get("POLYGEIST_LIBRARY_NO_CACHE")
    os.environ["POLYGEIST_LIBRARY_NO_CACHE"] = "1"
    try:
        started = time.monotonic()
        fresh = M.Library(path)
        build_seconds = time.monotonic() - started
    finally:
        if previous is None:
            os.environ.pop("POLYGEIST_LIBRARY_NO_CACHE")
        else:
            os.environ["POLYGEIST_LIBRARY_NO_CACHE"] = previous
    text = fresh.text
    entry = key(M, text)
    state = {k: v for k, v in fresh.__dict__.items() if k != "path"}
    target = publish(Path(output), entry, dumps(state))
    started = time.monotonic()
    restored = loads(M, _read(target, entry))
    load_seconds = time.monotonic() - started
    copy = object.__new__(M.Library)
    copy.__dict__.update(restored, path=path)
    if fingerprint(copy) != fingerprint(fresh):
        target.unlink()
        raise RuntimeError("prepared library differs from fresh construction")
    return dict(kind="linalg_library", key=entry, specifications=len(fresh.specs),
                library_sha256=_digest(text.encode()), build_seconds=build_seconds,
                load_seconds=load_seconds, bytes=target.stat().st_size)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True,
                        help="directory to use as POLYGEIST_LIBRARY_PREPARED_DIR")
    parser.add_argument("--normalization", action="append", default=[],
                        help="also prepare the library normalized with this exact "
                             "--normalize-linalg-matching-views option, as spec_match uses it")
    args = parser.parse_args(argv)
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(here.parent)]
    import match_v2 as M
    print(json.dumps(dict(prepare(M, M.DEFAULT_LIB, args.output), normalization=None)), flush=True)
    if args.normalization:
        import spec_match
        # Publish the normalized text itself too: a miss runs the compiler.
        os.environ.pop("POLYGEIST_LIBRARY_NO_CACHE", None)
        os.environ.pop("POLYGEIST_LIBRARY_PREPARED_DIR", None)
        os.environ["POLYGEIST_LIBRARY_CACHE_DIR"] = str(args.output)
        for option in args.normalization:
            _MEMORY.clear()
            with tempfile.TemporaryDirectory(prefix="polygeist-prepare-library-") as directory:
                path = Path(directory) / "library.mlir"
                path.write_text(spec_match.normalized_library(option))
                print(json.dumps(dict(prepare(M, path, args.output), normalization=option)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
