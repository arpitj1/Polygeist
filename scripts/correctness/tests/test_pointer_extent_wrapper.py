"""Pointer operands get a compilable extent from the source's own parameters."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gen_wrapper as W

# llama2.c run.c: no `N` identifier, only capital letters such as NULL.
RUN_C = '''#include <stdlib.h>
static void *p = NULL;
void rmsnorm(float* o, float* x, float* weight, int size) {
    for (int j = 0; j < size; j++) o[j] = weight[j] * x[j];
}
'''


class PointerExtents(unittest.TestCase):
    def test_single_integer_parameter_bounds_pointers(self):
        args = W.parse_signature(RUN_C, 'rmsnorm')
        self.assertEqual(args, [('1D', 'o', 'size'), ('1D', 'x', 'size'),
                                ('1D', 'weight', 'size'), ('int', 'size')])
        self.assertNotRegex(W.gen_wrapper('rmsnorm', args, 'float'), r'\bN\b')

    def test_fixture_extent_macro_is_kept(self):
        for source in ('#define N 128\nvoid f(float *x, int a, int b) { }',
                       'void f(float *x, int a) { x[N - 1] = a; }'):
            self.assertEqual(W.parse_signature(source, 'f')[0], ('1D', 'x', 'N'))

    def test_ambiguous_extent_is_rejected(self):
        with self.assertRaises(ValueError):
            # Two integer parameters and a body that does not index x.
            W.parse_signature('#include <stddef.h>\nvoid f(float *x, int a, int b) { g(x, NULL); }', 'f')


# llama2.c run.c matmul: W (d,n) @ x (n,) -> xout (d,).  Its two integer
# parameters bound different pointers, so no signature rule can size them.
MATMUL = '''void matmul(float* xout, float* x, float* w, int n, int d) {
    // W (d,n) @ x (n,) -> xout (d,)
    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }
}
'''


class BodyExtents(unittest.TestCase):
    def test_matmul_extents_come_from_subscripts(self):
        args = W.parse_signature(MATMUL, 'matmul')
        self.assertEqual(args, [('1D', 'xout', 'd'), ('1D', 'x', 'n'),
                                ('1D', 'w', '(n * d)'), ('int', 'n'), ('int', 'd')])
        self.assertIn('w, w, 0, (n * d), 1', W.gen_wrapper('matmul', args, 'float'))

    def test_offsets_reversal_and_triangular_bounds(self):
        source = '''void f(double *y, double *x, double *t, int n, int k) {
  for (int i = 0; i < n - k + 1; ++i) y[n - k - i] = x[i + k - 1];
  for (int i = 0; i < n; i++)
    for (int j = 0; j <= i; j++) t[i * n + j] = 0;
}'''
        self.assertEqual(W.parse_signature(source, 'f')[:3],
                         [('1D', 'y', '(n - k + 1)'), ('1D', 'x', 'n'),
                          ('1D', 't', '(n * n)')])

    def test_constant_extent_macro(self):
        source = '#define M 16\nvoid f(float *a, int n) { for (int i = 0; i < M; i++) a[2 * i + 1] = n; }'
        self.assertEqual(W.parse_signature(source, 'f')[0], ('1D', 'a', '(2 * M)'))

    def test_bodies_outside_the_model_keep_signature_rules(self):
        cases = {
            # data-dependent subscript
            'void f(float *x, int *idx, int n) { for (int i = 0; i < n; i++) x[idx[i]] = 0; }': 'n',
            # pointer escapes / pointer arithmetic
            'void f(float *x, int n) { g(&x[1]); }': 'n',
            'void f(float *x, int n) { for (int i = 0; i < n; i++) *(x + i) = 0; }': 'n',
            # loop variable or size changed in the body
            'void f(float *x, int n, int m) { for (int i = 0; i < m; i++) { x[i] = 0; i++; } }': 'n',
            'void f(float *x, int n, int m) { m = 2 * n; for (int i = 0; i < m; i++) x[i] = 0; }': 'n',
            # non-unit step
            'void f(float *x, int n, int m) { for (int i = 0; i < m; i += 2) x[i] = 0; }': 'n',
            # subscripts with no single largest form (x[0] vs x[size - 1])
            'void f(float *x, int size) { x[0] = 1; for (int i = 1; i < size; i++) x[i] = 0; }': 'size',
        }
        for source, extent in cases.items():
            with self.subTest(source=source):
                self.assertEqual(W.parse_signature(source, 'f')[0], ('1D', 'x', extent))

    def test_convention_covering_the_footprint_is_kept(self):
        # A 3x3 filter writes only the interior, h*w - w - 1 elements; the
        # buffer is the whole image, which the (h * w) convention names.
        source = '''void f(uint8_t *in, uint8_t *out, int h, int w) {
  for (int y = 1; y < h - 1; y++)
    for (int x = 1; x < w - 1; x++) out[y * w + x] = in[(y + 1) * w + x + 1];
}'''
        self.assertEqual(W.parse_signature(source, 'f')[:2],
                         [('U1D', 'in', '(h * w)'), ('U1D', 'out', '(h * w)')])

    def test_annotation_still_wins(self):
        source = ('// polygeist-arg-extents f: x=64\n'
                  'void f(float *x, int n) { for (int i = 0; i < n; i++) x[i] = 0; }')
        self.assertEqual(W.parse_signature(source, 'f')[0], ('1D', 'x', '64'))


if __name__ == '__main__':
    unittest.main()
