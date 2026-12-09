"""Runtime-template support functions need no generated ABI adapter.

ABI lowering calls polygeist_v2_matrix_* (packing for strided operands) and
polygeist_v2_memref_copy directly. They are defined by the CPU and CUDA runtime
templates (polygeist_v2_matrix_layout.inc, polygeist_v2_memref_copy.inc), so
`--required-ir` generation must accept them, with matching signatures.
"""
from pathlib import Path
import re
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / 'lib_v2'), str(HERE)]
import gen_v2_runtime as G

MATRIX = ('matrix_pack', 'matrix_pack_dense', 'matrix_release', 'matrix_require_disjoint')
C_TYPES = {'void *': '!llvm.ptr', 'const void *': '!llvm.ptr', 'int64_t': 'i64', 'int32_t': 'i32'}


class TemplateHelpers(unittest.TestCase):
    def test_matrix_and_copy_helpers_are_template_defined(self):
        helpers = G.template_helpers()
        for name in MATRIX + ('memref_copy',):
            self.assertIn(name, helpers)

    def test_static_and_unknown_names_are_not_exempt(self):
        self.assertFalse(G._defined_helpers('static void polygeist_v2_x(int a) { }'))
        with self.assertRaisesRegex(ValueError, 'no_such_adapter'):
            G.required_calls({}, 'func.call @polygeist_v2_no_such_adapter()')

    def test_required_ir_with_matrix_packing_is_accepted(self):
        ir = '\n'.join(f'func.call @polygeist_v2_{n}()' for n in MATRIX + ('memref_copy',))
        self.assertEqual(G.required_calls({}, ir), {})

    def test_lowering_declarations_match_c_definitions(self):
        lowering = (HERE / 'lib_v2/lower_v2.py').read_text()
        text = G._template_text(G.CUDA)
        for name in MATRIX:
            decl = re.search(r'func\.func private @polygeist_v2_' + name + r"\('\s*'?([^)]*)\)", lowering)
            self.assertIsNotNone(decl, name)
            mlir = [t.strip() for t in decl.group(1).replace("'", '').split(',')]
            c = re.search(r'^[\w \*]*\bpolygeist_v2_' + name + r'\(([^)]*)\)\s*\{', text, re.M)
            self.assertIsNotNone(c, name)
            params = [re.sub(r'\s*\w+$', '', p.strip()) for p in c.group(1).split(',')]
            self.assertEqual([C_TYPES[p.replace('  ', ' ')] for p in params], mlir, name)


if __name__ == '__main__':
    unittest.main()
