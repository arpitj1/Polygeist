"""Installation-time ABI tables, validated before any specification preprocessing.

Keep the ordinary ABI cache as the fallback for edited installations. A prepared
table additionally records the preprocessor's dependency closure and include
search directories. A small empty-input compiler probe validates defaults and
search paths; no reference source is preprocessed on a prepared-table hit.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile

import abi_cache as C


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dependencies(text):
    """Read a compiler depfile with a fixed, whitespace-free target."""
    text = text.replace("\\\n", " ").split(":", 1)[1]
    return tuple(Path(p).absolute() for p in shlex.split(text.replace("$$", "$")))


def preprocess(A, src):
    # -MD includes system headers too. This runs only when deriving metadata.
    with tempfile.TemporaryDirectory(prefix="polygeist-abi-deps-") as tmp:
        dep = Path(tmp) / "reference.d"
        p = subprocess.run([A.CLANG, "-E", "-P", "-MD", "-MT", "reference",
                            "-MF", str(dep), str(src)], capture_output=True, text=True)
        if p.returncode:
            raise A.AbiError(f"preprocessing {src} failed: {p.stderr[-400:]}")
        return p.stdout, dependencies(dep.read_text())


def compiler_context(A):
    compiler = shutil.which(A.CLANG)
    if compiler is None:
        raise OSError(f"compiler not found: {A.CLANG}")
    p = subprocess.run([A.CLANG, "-E", "-v", "-dM", "-x", "c", "-"],
                       input="", capture_output=True, text=True)
    if p.returncode:
        raise OSError("cannot inspect the reference preprocessor")
    roots, reading = [], False
    # The empty-input preprocessing command creates no temporary object files.
    # Retain its driver trace too, including implicit configuration-file flags.
    for line in p.stderr.splitlines():
        if "search starts here:" in line:
            reading = True
        elif "End of search list." in line:
            reading = False
        elif reading:
            path = line.strip().removesuffix(" (framework directory)")
            roots.append(str(Path(path).absolute()))
    if not roots:
        raise OSError("cannot determine compiler include search paths")
    # Keep explicit environment differences distinct even if their effects do
    # not appear among the built-in macros or existing search directories.
    environment = {k: os.environ.get(k) for k in (
        "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "OBJC_INCLUDE_PATH",
        "SOURCE_DATE_EPOCH", "SDKROOT", "GCC_EXEC_PREFIX", "COMPILER_PATH",
        "CCC_OVERRIDE_OPTIONS", "CLANG_CONFIG_FILE_SYSTEM_DIR",
        "CLANG_CONFIG_FILE_USER_DIR")}
    context = dict(compiler=str(Path(compiler).absolute()),
                   compiler_sha256=digest(Path(compiler).read_bytes()),
                   macros=p.stdout, driver=p.stderr, search_paths=roots,
                   environment=environment)
    return context, roots


def inventory(roots):
    """Detect additions/removals that could shadow a previously used header.

    Hash contents separately for consumed files. Directory inventories also
    cover __has_include and headers that did not exist during preparation.
    """
    h = hashlib.sha256()
    visited = set()
    def walk_error(error):
        raise error

    for root in sorted(set(roots)):
        root = Path(root)
        h.update(str(root).encode() + b"\0")
        if not root.is_dir():
            h.update(b"missing\0")
            continue
        for parent, dirs, files in os.walk(root, followlinks=True, onerror=walk_error):
            real = os.path.realpath(parent)
            if real in visited:
                dirs[:] = []
                continue
            visited.add(real)
            dirs.sort()
            for name in sorted(dirs + files):
                path = Path(parent) / name
                h.update(str(path).encode() + b"\0")
                if path.is_symlink():
                    h.update(os.readlink(path).encode() + b"\0")
    return h.hexdigest()


def identity(A, names):
    context, roots = compiler_context(A)
    # The ordinary fingerprint covers manifests, reference IR, vendor headers,
    # Fortran sources, runtime adapters, Python implementation and policy.
    key = digest(C.serialized((1, C.fingerprint(A, names, []), context)).encode())
    return key, roots


def load(A, names, classes):
    directory = os.environ.get("POLYGEIST_ABI_PREPARED_DIR")
    if not directory or os.environ.get("POLYGEIST_ABI_NO_CACHE", "0") != "0":
        return None
    try:
        key, _ = identity(A, names)
        record = json.loads((Path(directory) / (key + ".json")).read_text())
        data = record["data"]
        if record["sha256"] != digest(C.serialized(data).encode()) or data["key"] != key:
            return None
        if inventory(data["directories"]) != data["inventory"]:
            return None
        for name, expected in data["dependencies"].items():
            if digest(Path(name).read_bytes()) != expected:
                return None
        table = C.decode(data["table"], classes)
        if not isinstance(table, tuple) or len(table) != 3 or not all(isinstance(v, dict) for v in table):
            return None
        return key, table
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None


def prepare(A, directory):
    """Derive the complete table freshly and publish it atomically."""
    previous = os.environ.get("POLYGEIST_ABI_NO_CACHE")
    os.environ["POLYGEIST_ABI_NO_CACHE"] = "1"
    try:
        table = A.build_table()
        names = sorted(A.MANIFEST)
        key, roots = identity(A, names)
        deps = set()
        for name in names:
            src = A.SPEC_DIR / "raised" / (name + ".c")
            if not src.exists():
                continue  # The normal fingerprint records source additions.
            _, files = A.preprocessed_spec(name)
            deps.update(files)
        roots += [str(A.SPEC_DIR / "raised")]
        roots += [str(p.parent) for p in deps]
        content = {str(p): p.read_bytes() for p in sorted(deps)}
        # These macros depend on wall time or mtimes, outside content hashing.
        for name, text in content.items():
            if re.search(rb"\b__(DATE|TIME|TIMESTAMP)__\b", text):
                raise ValueError(f"time-dependent preprocessor input: {name}")
        data = dict(key=key, directories=sorted(set(roots)), inventory=inventory(roots),
                    dependencies={p: digest(v) for p, v in content.items()},
                    table=C.encode(table))
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(dict(data=data, sha256=digest(C.serialized(data).encode())), stream)
            temporary.chmod(0o644)
            temporary.replace(directory / (key + ".json"))
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return dict(key=key, calls=len(table[0]), specifications=len(table[1]),
                    errors=len(table[2]), dependencies=len(deps),
                    table_sha256=digest(C.serialized(data['table']).encode()))
    finally:
        if previous is None:
            os.environ.pop("POLYGEIST_ABI_NO_CACHE", None)
        else:
            os.environ["POLYGEIST_ABI_NO_CACHE"] = previous
