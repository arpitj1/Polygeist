#!/usr/bin/env python3
"""Prepared runtime objects and runtime link requirements for polygeist_build.sh.

The shared runtime translation units (the CUDA/CPU runtime shim, the MLIR
runner utilities and the Thrust/CUB/ATen companion objects) do not depend on
the application being compiled, only on their sources, the toolchain and the
compile options.  They can therefore be compiled once per installation and
reused, like the prepared ABI tables and specification libraries:

  store   compile one runtime object and record it in a prepared directory
          (installation time: `polygeist_build.sh --prepare-runtime=DIR`);
  load    copy a matching prepared object to the requested output, or exit 1
          so that the caller compiles it as usual.

An entry is keyed by the exact compile command (with the output path
abstracted), the identity of the compiler and of the host compiler nvcc uses
(resolved path, size, modification time and `--version` text) and the
environment variables that change compilation.  The entry also records the
SHA-256 of every file the compiler read (its dependency list), and `load`
rechecks those hashes, so an edited source or header is a miss, never a stale
hit.  Generated per-application code (the ABI wrapper and the generated
specification runtime) is not handled here and is compiled on every build.

  needs   print the undefined symbols that a link of the given consumer
          objects can reach through a -ffunction-sections library object.
          polygeist_build.sh uses it to link companion runtime objects (for
          example Thrust) when a reachable shim function calls into them,
          rather than only when generated code names them directly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

FORMAT = 1
# Environment that changes what the C/C++/CUDA compilers produce.
ENVIRONMENT = ('CPATH', 'C_INCLUDE_PATH', 'CPLUS_INCLUDE_PATH', 'COMPILER_PATH',
               'GCC_EXEC_PREFIX', 'NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS',
               'NVCC_CCBIN', 'SOURCE_DATE_EPOCH')


def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _tool(name: str):
    path = shutil.which(name)
    if not path:
        return dict(name=name, missing=True)
    real = os.path.realpath(path)
    st = os.stat(real)
    try:
        version = subprocess.run([path, '--version'], capture_output=True, text=True,
                                 timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        version = '<unavailable>'
    return dict(path=real, size=st.st_size, mtime_ns=st.st_mtime_ns, version=version)


def _gcc_programs(compiler: str, cplusplus: bool):
    """The cc1/cc1plus and assembler a GCC driver runs (identity by stat)."""
    out = {}
    for prog in ('cc1plus' if cplusplus else 'cc1', 'as'):
        try:
            found = subprocess.run([compiler, f'-print-prog-name={prog}'], capture_output=True,
                                   text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            continue
        found = shutil.which(found) or found
        if found and os.path.isfile(found):
            st = os.stat(os.path.realpath(found))
            out[prog] = [os.path.realpath(found), st.st_size, st.st_mtime_ns]
    return out


def compiler_identity(command):
    compiler = command[0]
    identity = dict(compiler=_tool(compiler))
    name = os.path.basename(compiler)
    if name == 'nvcc':
        ccbin = None
        for i, arg in enumerate(command):
            if arg in ('-ccbin', '--compiler-bindir') and i + 1 < len(command):
                ccbin = command[i + 1]
            elif arg.startswith(('-ccbin=', '--compiler-bindir=')):
                ccbin = arg.split('=', 1)[1]
        identity['host_compiler'] = _tool(ccbin or 'g++')
        bindir = os.path.dirname(os.path.realpath(shutil.which(compiler) or compiler))
        parts = {}
        for path in (os.path.join(bindir, p) for p in ('ptxas', 'fatbinary', 'cudafe++', 'nvlink')):
            if os.path.isfile(path):
                st = os.stat(path)
                parts[os.path.basename(path)] = [st.st_size, st.st_mtime_ns]
        cicc = os.path.join(os.path.dirname(bindir), 'nvvm', 'bin', 'cicc')
        if os.path.isfile(cicc):
            st = os.stat(cicc)
            parts['cicc'] = [st.st_size, st.st_mtime_ns]
        identity['cuda_tools'] = parts
    elif 'gcc' in name or 'g++' in name or name in ('cc', 'c++'):
        identity['programs'] = _gcc_programs(compiler, '++' in name)
    return identity


def _abstract(command, output):
    """The command with the output path replaced; None if it is not cacheable."""
    out, seen = [], False
    for i, arg in enumerate(command):
        if arg == output and i > 0 and command[i - 1] == '-o':
            out.append('<output>')
            seen = True
        else:
            out.append(arg)
    return out if seen else None


def entry_key(command, output):
    abstract = _abstract(command, output)
    if abstract is None:
        return None, None
    identity = compiler_identity(command)
    environment = {k: os.environ.get(k) for k in ENVIRONMENT}
    text = json.dumps(dict(format=FORMAT, command=abstract, identity=identity,
                           environment=environment), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest(), dict(command=abstract, identity=identity,
                                                          environment=environment)


def _log(**record):
    path = os.environ.get('POLYGEIST_RUNTIME_CACHE_LOG')
    if path:
        with open(path, 'a') as f:
            f.write(json.dumps(record, sort_keys=True) + '\n')


def _parse_depfile(text: str, cwd: str):
    text = text.replace('\\\n', ' ')
    _, _, rest = text.partition(':')
    # Escaped spaces are not used by any runtime path; split on whitespace.
    deps = []
    for line in rest.splitlines():
        if re.match(r'^\S.*:\s*$', line):  # phony targets from -MP
            continue
        deps += line.split()
    return sorted({os.path.normpath(os.path.join(cwd, d)) for d in deps})


def load(directory: Path, output: str, command) -> bool:
    started = time.monotonic()
    key, _ = entry_key(command, output)
    name = os.path.basename(output)
    if key is None:
        _log(status='uncacheable', object=name)
        return False
    entry = directory / key
    try:
        manifest = json.loads((entry / 'manifest.json').read_text())
        for path, digest in manifest['dependencies'].items():
            if _sha(path) != digest:
                _log(status='stale', object=name, key=key, changed=path)
                return False
        if _sha(entry / 'object.o') != manifest['object_sha256']:
            _log(status='corrupt', object=name, key=key)
            return False
        tmp = f'{output}.{os.getpid()}.tmp'
        shutil.copyfile(entry / 'object.o', tmp)
        os.replace(tmp, output)
    except (OSError, ValueError, KeyError):
        _log(status='miss', object=name, key=key)
        return False
    _log(status='prepared_hit', object=name, key=key, seconds=time.monotonic() - started)
    return True


def store(directory: Path, output: str, command) -> None:
    key, description = entry_key(command, output)
    if key is None:
        raise SystemExit(f'runtime_objects: {output} is not the -o output of the command')
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as scratch:
        depfile = os.path.join(scratch, 'object.d')
        subprocess.run(list(command) + ['-MD', '-MF', depfile], check=True)
        dependencies = _parse_depfile(Path(depfile).read_text(), os.getcwd())
    seconds = time.monotonic() - started
    if not dependencies:
        raise SystemExit(f'runtime_objects: no dependency list for {output}')
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / key
    tmp = Path(tempfile.mkdtemp(dir=directory, prefix=f'.{key[:16]}.'))
    shutil.copyfile(output, tmp / 'object.o')
    manifest = dict(description, object=os.path.basename(output), compile_seconds=seconds,
                    object_sha256=_sha(output),
                    dependencies={p: _sha(p) for p in dependencies})
    (tmp / 'manifest.json').write_text(json.dumps(manifest, indent=1, sort_keys=True) + '\n')
    os.chmod(tmp, 0o755)
    for p in tmp.iterdir():
        os.chmod(p, 0o644)
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)
    _log(status='stored', object=os.path.basename(output), key=key, seconds=seconds,
         dependencies=len(dependencies))
    print(json.dumps(dict(kind='runtime_object', object=os.path.basename(output), key=key,
                          compile_seconds=round(seconds, 3), dependencies=len(dependencies))),
          flush=True)


# ---------------------------------------------------------------------------
# Link requirements
# ---------------------------------------------------------------------------

def _readelf(tool, flag, path):
    return subprocess.run([tool, flag, '-W', path], check=True, capture_output=True,
                          text=True).stdout


def _symbols(tool, path):
    """(defined name -> section index, strong undefined names)."""
    defined, undefined = {}, set()
    for line in _readelf(tool, '-s', path).splitlines():
        f = line.split()
        if len(f) < 8 or not f[0].rstrip(':').isdigit():
            continue
        ndx, name = f[6], f[7]
        if f[3] in ('FILE', 'SECTION'):
            continue
        if ndx == 'UND':
            # A weak undefined reference is optional and never forces a link.
            if name and f[4] != 'WEAK':
                undefined.add(name.split('@')[0])
        elif ndx.isdigit():
            defined.setdefault(name, int(ndx))
    return defined, undefined


def _sections(tool, path):
    names = {}
    for line in _readelf(tool, '-S', path).splitlines():
        m = re.match(r'\s*\[\s*(\d+)\]\s+(\S+)', line)
        if m:
            names[int(m.group(1))] = m.group(2)
    return names


def _relocations(tool, path):
    edges, current = {}, None
    for line in _readelf(tool, '-r', path).splitlines():
        m = re.match(r"Relocation section '\.rela?(\S*)'", line)
        if m:
            current = edges.setdefault(m.group(1), set())
            continue
        f = line.split()
        if current is not None and len(f) >= 5 and re.fullmatch(r'[0-9a-f]+', f[0]):
            current.add(f[4].split('@')[0])
    return edges


def reachable_undefined(tool, library, consumers):
    """Unresolved symbols reachable from what `consumers` reference: their own
    undefined symbols that `library` does not define, plus undefined symbols
    of `library` reachable from the library sections they use.

    `library` must be compiled with -ffunction-sections/-fdata-sections, so
    a section is the unit the linker's --gc-sections keeps or discards."""
    sections = _sections(tool, library)
    defined, undefined = _symbols(tool, library)
    by_name = {name: sections.get(index) for name, index in defined.items()}
    section_names = set(sections.values())
    edges = _relocations(tool, library)
    roots = set()
    for consumer in consumers:
        roots |= _symbols(tool, consumer)[1]
    work = [by_name[s] for s in roots if s in by_name]
    # Sections the linker always retains.
    work += [s for s in section_names if s.startswith(('.init_array', '.fini_array', '.ctors',
                                                        '.dtors', '.preinit_array'))]
    seen, needed = set(), set()
    while work:
        section = work.pop()
        if section is None or section in seen:
            continue
        seen.add(section)
        for target in edges.get(section, ()):
            if target in by_name:
                work.append(by_name[target])
            elif target in section_names:
                work.append(target)
            elif target in undefined:
                needed.add(target)
    # Consumers' own unresolved references count as well.
    return sorted(needed | {r for r in roots if r not in by_name})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('load', 'store'):
        p = sub.add_parser(action)
        p.add_argument('--directory', required=True, type=Path)
        p.add_argument('--output', required=True)
        p.add_argument('command', nargs=argparse.REMAINDER)
    p = sub.add_parser('needs')
    p.add_argument('--readelf', default='readelf')
    p.add_argument('--library', required=True)
    p.add_argument('consumers', nargs='+')
    args = parser.parse_args(argv)
    if args.action == 'needs':
        print('\n'.join(reachable_undefined(args.readelf, args.library, args.consumers)))
        return 0
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('missing compile command')
    if args.action == 'load':
        return 0 if load(args.directory, args.output, command) else 1
    store(args.directory, args.output, command)
    return 0


if __name__ == '__main__':
    sys.exit(main())
