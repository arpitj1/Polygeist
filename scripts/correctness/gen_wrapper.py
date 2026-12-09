#!/usr/bin/env python3
"""Generate a C-ABI wrapper for a PolyBench kernel.

The wrapper bridges PolyBench's C signature (int scalars, double scalars,
flat double* arrays) to the MLIR-lowered function which uses the bare
memref descriptor calling convention (each N-D memref expands to
[base, aligned, offset, sizes..., strides...] arguments).

Usage:
  gen_wrapper.py [--cuda-timing] <kernel.c> <kernel_name>

Prints the wrapper C source to stdout.
"""
import re
import sys


def extract_macro_prelude(c_text: str) -> str:
    """Copy simple #define constants needed by fixed-size plain C arrays."""
    lines = []
    # Preprocessor logical lines: a trailing backslash continues the directive.
    # Copying only a definition's first physical line would leave its final
    # backslash in front of the generated #endif ("unterminated #ifndef").
    logical = re.sub(r"\\[ \t]*\r?\n", " ", c_text)
    for line in logical.splitlines():
        m = re.match(r"^\s*#\s*define\s+([A-Za-z_]\w*)(.*)$", line)
        if not m:
            continue
        name = m.group(1)
        rest = m.group(2)
        # A parenthesis directly after the name makes a function-like macro;
        # rewriting it as `#define NAME (params) body` would change its meaning.
        if rest.startswith("("):
            continue
        rest = rest.strip()
        if rest:
            lines.append(f"#ifndef {name}")
            lines.append(f"#define {name} {rest}")
            lines.append("#endif")
    return "\n".join(lines)


def infer_dtype(c_text: str) -> str:
    m = re.search(r"^\s*#\s*define\s+DATA_TYPE\s+(float|double)\b",
                  c_text, re.MULTILINE)
    if m:
        return m.group(1)
    if (re.search(r"\bfloat\s+[A-Za-z_]\w*\s*\[", c_text) or
            re.search(r"\b(?:const\s+)?float\s*\*\s*[A-Za-z_]\w*", c_text)):
        return "float"
    return "double"


# ─── Pointer extents from the kernel body ───────────────────────────────
# A pointer parameter has no bound in its type, and an integer parameter does
# not say which pointer it bounds: llama2.c's matmul(xout, x, w, n, d) reads
# x[j] (j < n) and w[i * n + j] (i < d) and writes xout[i].  The body fixes
# each pointer's footprint, the largest subscript plus one, which any extent
# passed to the runtime must cover.  The model is small and exact or silent:
# subscripts must be polynomials over unmodified integer parameters, object-
# like macros of the source and counted for-loop variables
# (`for (v = lo; v < hi; v++)`, lo >= 0).  Each loop variable is replaced by
# the iteration that maximises the subscript (the last one when the subscript
# grows with it, the first when it shrinks).  Anything else -- another use of
# the pointer, data-dependent or non-polynomial subscripts, subscripts with no
# single largest form -- gives no footprint.  Sizes are taken as >= 0.

_SCALAR_DECL = r"(?:(?:const|unsigned|signed|long|short|int|size_t|int64_t|int32_t)\s+)*"


def _matching(text: str, pos: int, open_c: str, close_c: str):
    depth = 0
    for i in range(pos, len(text)):
        if text[i] == open_c:
            depth += 1
        elif text[i] == close_c:
            depth -= 1
            if depth == 0:
                return i
    return None


def _strip_c_noise(text: str) -> str:
    """Blank comments, literals and preprocessor lines, keeping offsets."""
    blank = lambda m: re.sub(r"[^\n]", " ", m.group(0))
    text = re.sub(r"/\*.*?\*/|//[^\n]*|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'",
                  blank, text, flags=re.DOTALL)
    return re.sub(r"(?m)^[ \t]*#[^\n]*", blank, text)


def _statement_end(body: str, pos: int):
    """Offset just past the statement starting at or after `pos`."""
    while pos < len(body) and body[pos].isspace():
        pos += 1
    if pos >= len(body):
        return None
    if body[pos] == '{':
        close = _matching(body, pos, '{', '}')
        return None if close is None else close + 1
    head = re.match(r"(for|while|if|switch)\s*\(", body[pos:])
    if head:
        close = _matching(body, pos + head.end() - 1, '(', ')')
        end = None if close is None else _statement_end(body, close + 1)
        if end is not None and head.group(1) == 'if':
            other = re.match(r"\s*else\b", body[end:])
            if other:
                end = _statement_end(body, end + other.end())
        return end
    if re.match(r"do\b", body[pos:]):
        return None
    depth = 0
    for i in range(pos, len(body)):
        if body[i] in '([{':
            depth += 1
        elif body[i] in ')]}':
            depth -= 1
        elif body[i] == ';' and depth == 0:
            return i + 1
    return None


def _poly_add(a, b, sign=1):
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + sign * v
        if out[k] == 0:
            del out[k]
    return out


def _poly_mul(a, b):
    out = {}
    for ka, va in a.items():
        for kb, vb in b.items():
            k = tuple(sorted(ka + kb))
            out[k] = out.get(k, 0) + va * vb
            if out[k] == 0:
                del out[k]
    return out


def _poly_subst(poly, var, value):
    out = {}
    for mono, coeff in poly.items():
        term = {tuple(s for s in mono if s != var): coeff}
        for _ in range(mono.count(var)):
            term = _poly_mul(term, value)
        out = _poly_add(out, term)
    return out


def _c_poly(expr: str):
    """Polynomial {sorted symbol tuple: int} for a C +,-,* expression."""
    import ast
    expr = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", expr.strip())
    if not expr or not re.fullmatch(r"[\w\s+\-*()]+", expr):
        return None
    try:
        tree = ast.parse(expr, mode='eval').body
    except SyntaxError:
        return None

    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return {(): node.value} if node.value else {}
        if isinstance(node, ast.Name):
            return {(node.id,): 1}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            inner = walk(node.operand)
            if inner is None:
                return None
            return inner if isinstance(node.op, ast.UAdd) else _poly_add({}, inner, -1)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            lhs, rhs = walk(node.left), walk(node.right)
            if lhs is None or rhs is None:
                return None
            if isinstance(node.op, ast.Mult):
                return _poly_mul(lhs, rhs)
            return _poly_add(lhs, rhs, 1 if isinstance(node.op, ast.Add) else -1)
        return None

    return walk(tree)


def _counted_loop(header: str):
    """(var, lo, hi) for `v = lo; v < hi; v++`, hi exclusive; else None."""
    parts = header.split(';')
    if len(parts) != 3:
        return None
    init = re.fullmatch(rf"\s*{_SCALAR_DECL}([A-Za-z_]\w*)\s*=\s*(.+?)\s*", parts[0])
    if not init:
        return None
    var = init.group(1)
    v = re.escape(var)
    cond = parts[1].strip()
    m = (re.fullmatch(rf"{v}\s*(<=?)\s*(.+)", cond) or
         re.fullmatch(rf"(.+?)\s*(>=?)\s*{v}", cond))
    if not m:
        return None
    if m.group(1) in ('<', '<='):
        op, bound = m.group(1), m.group(2)
    else:
        op, bound = m.group(2), m.group(1)
    if not re.fullmatch(rf"\s*(?:\+\+\s*{v}|{v}\s*\+\+|{v}\s*\+=\s*1|"
                        rf"{v}\s*=\s*{v}\s*\+\s*1)\s*", parts[2]):
        return None
    lo, hi = _c_poly(init.group(2)), _c_poly(bound)
    if lo is None or hi is None:
        return None
    if op == '<=':
        hi = _poly_add(hi, {(): 1})
    return var, lo, hi


def _poly_c(poly, order) -> str:
    """C text for a polynomial; symbols in `order` first."""
    rank = lambda s: (order.index(s) if s in order else len(order), s)
    terms = []
    for mono, coeff in poly.items():
        mono = tuple(sorted(mono, key=rank))
        terms.append((not mono, coeff < 0, -len(mono), [rank(s) for s in mono], mono, coeff))
    terms.sort(key=lambda t: t[:4])
    text = ''
    for _, _, _, _, mono, coeff in terms:
        factors = list(mono)
        if abs(coeff) != 1 or not factors:
            factors.insert(0, str(abs(coeff)))
        term = ' * '.join(factors)
        if not text:
            text = term if coeff > 0 else f"-{term}"
        else:
            text += f" {'+' if coeff > 0 else '-'} {term}"
    text = text or '0'
    return text if re.fullmatch(r"\w+", text) else f"({text})"


def infer_body_extents(c_text: str, kernel_name: str, pointers, int_params):
    """Map each pointer whose footprint the body fixes to (C text, poly)."""
    clean = _strip_c_noise(c_text)
    head = re.search(
        rf"(?:void|int|DATA_TYPE|float|double)\s+{re.escape(kernel_name)}"
        rf"\s*\((.*?)\)\s*\{{", clean, re.DOTALL)
    if not head:
        return {}
    close = _matching(clean, head.end() - 1, '{', '}')
    if close is None:
        return {}
    body = clean[head.end() - 1:close + 1]

    loops = []
    for m in re.finditer(r"\bfor\s*\(", body):
        hdr_close = _matching(body, m.end() - 1, '(', ')')
        end = None if hdr_close is None else _statement_end(body, hdr_close + 1)
        if end is None:
            return {}
        loop = _counted_loop(body[m.end():hdr_close])
        if loop:
            loops.append((m.start(), end, (m.start(), hdr_close + 1)) + loop)

    def mutated(name, allowed_spans=()):
        n = re.escape(name)
        pattern = (rf"\b{n}\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)|"
                   rf"\b{n}\s*(?:\+\+|--)|(?:\+\+|--)\s*{n}\b|&\s*{n}\b")
        return any(not any(a <= m.start() < b for a, b in allowed_spans)
                   for m in re.finditer(pattern, body))

    loop_vars = {lp[3] for lp in loops}
    for var in loop_vars:
        if mutated(var, [lp[2] for lp in loops if lp[3] == var]):
            return {}
    macros = set(re.findall(r"(?m)^\s*#\s*define\s+([A-Za-z_]\w*)(?![\w(])", c_text))
    sizes = {p for p in int_params if not mutated(p)} | (macros - set(pointers))
    order = list(int_params) + sorted(macros)

    def nonnegative(poly, symbols):
        return all(c >= 0 for c in poly.values()) and all(
            s in symbols for mono in poly for s in mono)

    extents = {}
    for name in pointers:
        uses = list(re.finditer(rf"\b{re.escape(name)}\b", body))
        candidates = []
        for use in uses:
            bracket = re.match(r"\s*\[", body[use.end():])
            if not bracket or re.search(r"&\s*$", body[:use.start()]):
                candidates = None
                break
            start = use.end() + bracket.end() - 1
            stop = _matching(body, start, '[', ']')
            index = None if stop is None else _c_poly(body[start + 1:stop])
            if index is None:
                candidates = None
                break
            enclosing = sorted((lp for lp in loops if lp[0] <= use.start() < lp[1]),
                               key=lambda lp: -lp[0])
            bound = set(sizes)
            for lp in reversed(enclosing):  # outermost first: lower bounds >= 0
                if not nonnegative(lp[4], bound):
                    break
                bound.add(lp[3])
            poly = index
            for lp in enclosing:  # innermost first: its bounds use outer vars
                var, lo, hi = lp[3], lp[4], lp[5]
                if not any(var in mono for mono in poly):
                    continue
                if var not in bound:
                    poly = None
                    break
                signs = {c > 0 for mono, c in poly.items() if var in mono}
                if len(signs) != 1:
                    poly = None
                    break
                last = _poly_add(hi, {(): 1}, -1) if signs == {True} else lo
                poly = _poly_subst(poly, var, last)
            if poly is None or any(s not in sizes for mono in poly for s in mono):
                candidates = None
                break
            candidates.append(_poly_add(poly, {(): 1}))
        if not candidates:
            continue
        top = [p for p in candidates
               if all(all(c >= 0 for c in _poly_add(p, q, -1).values())
                      for q in candidates)]
        if top:
            extents[name] = (_poly_c(top[0], order), top[0])
    return extents


def _covers(extent: str, footprint) -> bool:
    """Does C extent text provably hold `footprint` elements for all sizes?"""
    poly = _c_poly(extent)
    return poly is not None and all(
        c >= 0 for c in _poly_add(poly, footprint, -1).values())


def parse_signature(c_text: str, kernel_name: str):
    """Return list of (kind, *fields) tuples describing each argument.

    Kinds:
      ('char', name)
      ('int', name)
      ('double', name)
      ('1D', name, size_var)
      ('2D', name, d0_var, d1_var)
      ('3D', name, d0_var, d1_var, d2_var)
      ('4D', name, d0_var, d1_var, d2_var, d3_var)
      ... (plain C arrays support arbitrary positive rank)
    """
    # The signature can be split across many lines. Find the function head.
    m = re.search(
        rf"(?:void|int|DATA_TYPE|float|double)\s+{re.escape(kernel_name)}"
        rf"\s*\((.*?)\)\s*(?:\n)?\s*\{{",
        c_text,
        re.DOTALL,
    )
    if not m:
        raise ValueError(f"Couldn't find function {kernel_name}")
    args_str = m.group(1)
    # Split by top-level commas (respecting nested parens).
    args, depth, cur = [], 0, []
    for c in args_str:
        if c == ',' and depth == 0:
            args.append(''.join(cur).strip())
            cur = []
            continue
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
        cur.append(c)
    args.append(''.join(cur).strip())

    # Pointer-only extraction signatures lose their C array bounds.  Allow a
    # source to preserve those bounds without changing the function ABI:
    #   // polygeist-arg-extents function_name: A=20, X=128, Y=128
    extent_map = {}
    annotation = re.search(
        rf"^\s*//\s*polygeist-arg-extents\s+{re.escape(kernel_name)}\s*:\s*(.+)$",
        c_text,
        re.MULTILINE,
    )
    if annotation:
        for item in annotation.group(1).split(','):
            name, separator, extent = item.strip().partition('=')
            if not separator or not re.fullmatch(r"[A-Za-z_]\w*", name):
                raise ValueError(f"Malformed pointer extent annotation: {item!r}")
            extent_map[name] = extent.strip()

    out = []
    plain_array_indices = []
    # Collect scalar extents before parsing pointers because C APIs commonly
    # place pointer operands before their trailing dimension arguments.
    scalar_ints = {
        a.split()[-1].strip('*') for a in args
        if re.match(r"^\s*(?:const\s+)?int\b", a)
    }
    # The body's footprint is what the extent must cover (see
    # infer_body_extents); the conventions below are checked against it.
    body_extents = infer_body_extents(
        c_text, kernel_name,
        [_parse_plain_c_pointer(a)[0] for a in args if _is_plain_c_pointer(a)],
        [a.split()[-1] for a in args
         if re.match(r"^\s*(?:const\s+)?int\s+[A-Za-z_]\w*\s*$", a)])
    for a in args:
        pointer_array = re.match(
            r"^\s*(uint32_t|int32_t)\s*\(\s*\*\s*(?:restrict\s+)?"
            r"(\w+)\s*\)\s*\[\s*256\s*\]\s*$", a)
        if pointer_array:
            out.append(('I1D', pointer_array.group(2), '256'))
            continue
        cartesian = re.match(
            r"^\s*(?:const\s+)?struct\s+cartesian\s*\*\s*(\w+)\s*$", a)
        if cartesian:
            name = cartesian.group(1)
            size = "n1" if name == "data1" else "n2"
            out.append(('CART3', name, size))
            continue
        if 'POLYBENCH_3D' in a:
            m3 = re.search(
                r"POLYBENCH_3D\s*\(\s*(\w+)\s*,\s*\w+\s*,\s*\w+\s*,\s*\w+\s*,"
                r"\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*\)",
                a,
            )
            if not m3:
                raise ValueError(f"Couldn't parse 3D arg: {a}")
            out.append(('3D', m3.group(1), m3.group(2), m3.group(3), m3.group(4)))
        elif 'POLYBENCH_2D' in a:
            m2 = re.search(
                r"POLYBENCH_2D\s*\(\s*(\w+)\s*,\s*\w+\s*,\s*\w+\s*,"
                r"\s*(\w+)\s*,\s*(\w+)\s*\)",
                a,
            )
            if not m2:
                raise ValueError(f"Couldn't parse 2D arg: {a}")
            out.append(('2D', m2.group(1), m2.group(2), m2.group(3)))
        elif 'POLYBENCH_1D' in a:
            m1 = re.search(
                r"POLYBENCH_1D\s*\(\s*(\w+)\s*,\s*\w+\s*,\s*(\w+)\s*\)", a
            )
            if not m1:
                raise ValueError(f"Couldn't parse 1D arg: {a}")
            out.append(('1D', m1.group(1), m1.group(2)))
        elif _is_plain_c_array(a):
            # Plain C array signature: `double A[NI][NJ]` or `int A[NI][NJ][NK]`
            # — what polybenchGpu-extracted / llama2.c-style sources use
            # instead of POLYBENCH_2D/3D macros. We need (a) the variable name
            # and (b) one runtime-size arg per dimension. The uppercase macros
            # in the brackets (NI, NJ, NK) are compile-time constants; the
            # runtime sizes by convention live in lowercase int args of the
            # same function (ni, nj, nk). Match them by lowercasing the macro.
            kind, name, dims = _parse_plain_c_array(a)
            out.append((kind, name, *dims))
            plain_array_indices.append(len(out) - 1)
        elif re.match(r"^\s*char\b", a):
            name = a.split()[-1].strip('*')
            out.append(('char', name))
        elif re.match(r"^\s*(?:const\s+)?int\s+[A-Za-z_]\w*\s*$", a):
            name = a.split()[-1].strip('*')
            out.append(('int', name))
            scalar_ints.add(name)
        elif re.match(r"^\s*logical\s+[A-Za-z_]\w*\s*$", a):
            # NPB defines logical as a two-valued C enum.  Its external ABI is
            # the same scalar integer ABI used by the lifted MLIR function.
            name = a.split()[-1]
            out.append(('int', name))
        elif _is_plain_c_pointer(a):
            # Extracted kernels often use pointer signatures instead of fixed
            # C arrays. Infer the 1D memref extent from common scalar args.
            name, is_const, pointer_type = _parse_plain_c_pointer(a)
            size = None
            if name in extent_map:
                size = extent_map[name]
            elif name == "tmor":
                # UA's transfb_cor_e/f receive a pointer to one selected
                # mortar scalar; `n` describes topology, not buffer length.
                size = "1"
            elif name == "out" and "n" in scalar_ints and "k" in scalar_ints:
                size = "(n - k + 1)"
            elif name in ("filter", "kernel", "weights") and "k" in scalar_ints:
                size = "k"
            elif name == "data_bins" and "nbins" in scalar_ints:
                size = "(nbins + 2)"
            elif name == "binb" and "nbins" in scalar_ints:
                size = "(nbins + 1)"
            elif {"nx", "ny", "nz"}.issubset(scalar_ints):
                size = "(nx * ny * nz)"
            elif {"h", "w"}.issubset(scalar_ints):
                size = "(h * w)"
            elif "n" in scalar_ints:
                size = "n"
            elif re.search(r"\bN\b", c_text):
                # A fixture-level extent macro (#define N or -DN). Match the
                # identifier, not any capital N (NULL, INT_MIN, ...): run.c
                # has no N, and a wrapper naming it cannot compile.
                size = "N"
            elif len(scalar_ints) == 1:
                # The only integer parameter bounds every pointer operand, as
                # in llama2.c's rmsnorm(o, x, weight, size) and softmax(x, size).
                size = next(iter(scalar_ints))
            if name in body_extents and name not in extent_map:
                # A convention may name the whole allocation, of which the
                # kernel touches part (a 3x3 filter skips the border), so it
                # stays when it provably covers every access.  One that does
                # not is wrong for some sizes -- llama2.c's matmul sized xout
                # and w by n -- and the byte counts passed to the runtime
                # would overrun or truncate the buffer: use the footprint.
                footprint_text, footprint = body_extents[name]
                if size is None or not _covers(size, footprint):
                    size = footprint_text
            if size is None:
                raise ValueError(f"Couldn't infer pointer extent for arg: {a}")
            prefix = ('U' if pointer_type == 'uint8_t' else
                      'B' if pointer_type == 'int8_t' else
                      'H' if pointer_type == 'uint16_t' else
                      'S' if pointer_type == 'int16_t' else
                      'J' if pointer_type == 'uint32_t' else
                      'I' if pointer_type in ('int', 'int32_t') else
                      'L' if pointer_type in ('long long',
                                              'unsigned long long') else '')
            out.append((f'{prefix}1D', name, size))
        elif re.match(r"^\s*float\b", a):
            name = a.split()[-1].strip('*')
            out.append(('float', name))
        elif re.match(r"^\s*DATA_TYPE\b", a) or re.match(r"^\s*double\b", a):
            # Scalar (alpha, beta, etc.).
            name = a.split()[-1].strip('*')
            out.append(('double', name))
        else:
            raise ValueError(f"Unrecognized arg: {a}")

    for idx in plain_array_indices:
        entry = out[idx]
        dims = []
        for d in entry[2:]:
            # In a function parameter, `double a[]` is the same ABI as
            # `double *a`.  Legacy numerical C commonly supplies its extent
            # in a trailing `int n`; use that just as the pointer path does.
            if not d:
                if "n" not in scalar_ints:
                    raise ValueError(
                        f"Cannot infer empty leading dimension for {entry[1]!r}"
                    )
                dims.append("n")
                continue
            lower = d.lower()
            dims.append(lower if lower in scalar_ints else d)
        out[idx] = (entry[0], entry[1], *dims)
    return out


def parse_return_type(c_text: str, kernel_name: str, dtype: str) -> str:
    m = re.search(
        rf"\b(void|int|DATA_TYPE|float|double)\s+{re.escape(kernel_name)}\s*\(",
        c_text,
    )
    if not m:
        raise ValueError(f"Couldn't find function {kernel_name}")
    ret = m.group(1)
    return dtype if ret == "DATA_TYPE" else ret


def _is_plain_c_array(a: str) -> bool:
    """True iff `a` looks like a plain C array parameter declaration
    (e.g. 'double A[NI][NJ]' or 'int A[N]' or 'short A[NI][NJ][NK]').
    Distinguishable from a pointer-to-scalar (`double *alpha`) because
    array params always have a square-bracket dim list."""
    if not re.match(r"^\s*(?:const\s+)?(?:unsigned\s+char|signed\s+char|unsigned\s+int|unsigned|double|float|int|short|long|DATA_TYPE|_Float16|__bf16|u?int(?:8|16|32)_t)\b", a):
        return False
    return re.search(r"\[\s*[^\]]*\s*\]\s*(?:\[\s*[^\]]*\s*\])*\s*$", a) is not None


def _parse_plain_c_array(a: str):
    """Parse a plain C array parameter like 'double A[NI][NJ]' or
    'short A[N]' into (kind, name, [dim0, dim1, ...]).
    `kind` is '1D', '2D', or '3D' so downstream gen_wrapper() can handle
    it identically to the POLYBENCH macro form.
    """
    m = re.match(
        r"^\s*(?:const\s+)?(unsigned\s+char|signed\s+char|unsigned\s+int|unsigned|double|float|int|short|long|DATA_TYPE|_Float16|__bf16|u?int(?:8|16|32)_t)"
        r"\s+(\w+)((?:\s*\[\s*[^\]]*\s*\])+)\s*$",
        a,
    )
    if not m:
        raise ValueError(f"Couldn't parse plain-C-array arg: {a!r}")
    ctype, name = m.group(1), m.group(2)
    dims = [d.strip() for d in re.findall(r"\[\s*([^\]]*)\s*\]", m.group(3))]
    if not dims:
        raise ValueError(f"Plain-C-array arg has no dimensions: {a!r}")
    dims = ["(size + 1)" if not d and name == "lhs" else d for d in dims]
    prefix = ('U' if ctype in ('unsigned char', 'uint8_t') else
              'B' if ctype in ('signed char', 'int8_t') else
              'H' if ctype == 'uint16_t' else
              'S' if ctype == 'int16_t' else
              'J' if ctype == 'uint32_t' else
              'I' if ctype in ('unsigned int', 'unsigned', 'int', 'int32_t', 'short',
                               'long') else '')
    return (f'{prefix}{len(dims)}D', name, dims)


def _is_plain_c_pointer(a: str) -> bool:
    return re.match(
        r"^\s*(?:const\s+)?(?:int|double|float|long\s+long|unsigned\s+long\s+long|DATA_TYPE|uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t)\s*\*\s*(?:restrict\s+)?\w+\s*$", a
    ) is not None


def _parse_plain_c_pointer(a: str):
    m = re.match(
        r"^\s*(const\s+)?(int|double|float|long\s+long|unsigned\s+long\s+long|DATA_TYPE|uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t)\s*\*\s*(?:restrict\s+)?(\w+)\s*$", a
    )
    if not m:
        raise ValueError(f"Couldn't parse pointer arg: {a!r}")
    return m.group(3), bool(m.group(1)), m.group(2)


def gen_wrapper(kernel_name: str, args, dtype: str = 'double',
                prelude: str = '', return_type: str = 'void',
                cuda_timing: bool = False):
    """Emit wrapper C source for `kernel_name`."""
    extern_args, wrapper_args, call_args = [], [], []
    for a in args:
        k = a[0]
        if k == 'char':
            extern_args.append(f"char {a[1]}")
            wrapper_args.append(f"char {a[1]}")
            call_args.append(a[1])
        elif k == 'int':
            extern_args.append(f"int {a[1]}")
            wrapper_args.append(f"int {a[1]}")
            call_args.append(a[1])
        elif k == 'double':
            extern_args.append(f"{dtype} {a[1]}")
            wrapper_args.append(f"{dtype} {a[1]}")
            call_args.append(a[1])
        elif k == 'float':
            extern_args.append(f"float {a[1]}")
            wrapper_args.append(f"float {a[1]}")
            call_args.append(a[1])
        elif k == 'CART3':
            name, size = a[1], a[2]
            extern_args.extend([
                f"float *{name}_b", f"float *{name}_a",
                f"int64_t {name}_off", f"int64_t {name}_s0",
                f"int64_t {name}_s1", f"int64_t {name}_t0",
                f"int64_t {name}_t1",
            ])
            wrapper_args.append(f"struct cartesian *{name}")
            call_args.append(
                f"(float *){name}, (float *){name}, 0, {size}, 3, 3, 1")
        elif re.fullmatch(r'(?:I|U|B|L|H|S|J)?[1-9][0-9]*D', k):
            element_types = {'I': 'int', 'U': 'unsigned char', 'B': 'signed char',
                             'L': 'long long', 'H': 'uint16_t', 'S': 'int16_t',
                             'J': 'uint32_t'}
            typed = k[0] in element_types
            rank = int(k[1:-1] if typed else k[:-1])
            name = a[1]
            dims = list(a[2:])
            if len(dims) != rank:
                raise ValueError(
                    f"{k} argument {name} has {len(dims)} dimensions")
            arg_dtype = element_types[k[0]] if typed else dtype
            extern_args.extend([
                f"{arg_dtype} *{name}_b", f"{arg_dtype} *{name}_a",
                f"int64_t {name}_off",
                *(f"int64_t {name}_s{i}" for i in range(rank)),
                *(f"int64_t {name}_t{i}" for i in range(rank)),
            ])
            wrapper_args.append(f"{arg_dtype} *{name}")
            strides = []
            for i in range(rank):
                trailing = dims[i + 1:]
                strides.append(
                    " * ".join(f"({d})" for d in trailing) if trailing else "1"
                )
            descriptor = [name, name, "0", *dims, *strides]
            call_args.append(", ".join(descriptor))
        else:
            raise ValueError(f"Unknown kind {k}")

    extern = (
        f"extern {return_type} {kernel_name}_impl(\n    "
        + ",\n    ".join(extern_args)
        + ");"
    )
    call = (
        f"{kernel_name}_impl(\n      "
        + ",\n      ".join(call_args)
        + ")"
    )
    if cuda_timing and return_type != 'void':
        raise ValueError("CUDA timing wrapper currently requires a void kernel")
    if cuda_timing:
        body = (
            "  polygeist_cublas_time_begin();\n"
            f"  {call};\n"
            "  double polygeist_device_ms = polygeist_cublas_time_end_ms();\n"
            f'  fprintf(stderr, "POLYGEIST_DEVICE_TIMING kernel={kernel_name} device_ms=%.6f\\n", polygeist_device_ms);'
        )
    elif return_type == 'void':
        body = f"  {call};"
    else:
        body = f"  return {call};"
    wrapper = (
        f"{return_type} {kernel_name}({', '.join(wrapper_args)}) {{\n"
        f"{body}\n}}"
    )
    prefix = "#include <stdint.h>"
    if cuda_timing:
        prefix += ("\n#include <stdio.h>\n"
                   "extern void polygeist_cublas_time_begin(void);\n"
                   "extern double polygeist_cublas_time_end_ms(void);")
    if any(a[0] == 'CART3' for a in args):
        prefix += "\nstruct cartesian { float x, y, z; };"
    if prelude:
        prefix += "\n" + prelude
    return f"{prefix}\n\n{extern}\n\n{wrapper}\n"


def main():
    cuda_timing = "--cuda-timing" in sys.argv[1:]
    positional = [arg for arg in sys.argv[1:] if arg != "--cuda-timing"]
    if len(positional) != 2:
        print(__doc__, file=sys.stderr)
        sys.exit(1)
    src, name = positional
    with open(src) as f:
        text = f.read()
    dtype = infer_dtype(text)
    args = parse_signature(text, name)
    ret = parse_return_type(text, name, dtype)
    print(gen_wrapper(name, args, dtype, extract_macro_prelude(text), ret,
                      cuda_timing))


if __name__ == "__main__":
    main()
