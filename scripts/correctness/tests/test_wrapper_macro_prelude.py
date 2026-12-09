"""The wrapper's copied #define prelude must stay valid C.

MFEM elasticity_scalarized.c defines multi-line function-like macros; copying
their first physical line left a trailing backslash that swallowed #endif.
"""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gen_wrapper as W

SOURCE = r'''#ifndef MFEM_BENCH_NE
#define MFEM_BENCH_NE 2
#endif
enum { NE=MFEM_BENCH_NE };
#define NQ2 25
#define Q2(e,a,b,p) ((p)+NQ2*((b)+2*((a)+2*(e))))
#define SCALE 2.0 * \
    3.0
#define LOOP2(OA,OB,VALUE) for(int e=0;e<NE;++e)for(int p=0;p<NQ2;++p){ \
    double a=OA; \
    OB=VALUE; }
#define SPACED (1 + 2)
'''


class MacroPrelude(unittest.TestCase):
    def test_function_like_macros_are_not_copied(self):
        prelude = W.extract_macro_prelude(SOURCE)
        self.assertNotRegex(prelude, r'\bQ2\b')
        self.assertNotRegex(prelude, r'\bLOOP2\b')

    def test_continued_object_macro_is_joined(self):
        prelude = W.extract_macro_prelude(SOURCE)
        self.assertNotIn('\\', prelude)
        self.assertIn('#define SCALE 2.0 *', prelude)
        self.assertRegex(prelude, r'#define SCALE 2\.0 \*\s+3\.0')

    def test_object_macro_with_parenthesized_body_is_kept(self):
        self.assertIn('#define SPACED (1 + 2)', W.extract_macro_prelude(SOURCE))
        self.assertIn('#define NQ2 25', W.extract_macro_prelude(SOURCE))

    @unittest.skipUnless(shutil.which('gcc'), 'needs a C compiler')
    def test_prelude_preprocesses(self):
        prelude = W.extract_macro_prelude(SOURCE)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'p.c'
            path.write_text(prelude + '\nint main(void) { return NQ2 + MFEM_BENCH_NE - 27; }\n')
            subprocess.run(['gcc', '-fsyntax-only', str(path)], check=True)


if __name__ == '__main__':
    unittest.main()
