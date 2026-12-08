"""Matching side effects cannot invalidate prepared ABI tables; skipping verification is opt-in."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spec_match as S


class ABIEnvironment(unittest.TestCase):
    def test_table_uses_callers_kernel_library_setting(self):
        seen = []
        def build():
            seen.append(os.environ.get('POLYGEIST_KERNEL_LIBRARY'))
            return ({}, {}, {})
        with patch.object(S.ABI, 'build_table', side_effect=build), \
             patch.object(S, '_CALLER_KERNEL_LIBRARY', None), \
             patch.dict(os.environ, POLYGEIST_KERNEL_LIBRARY='/tmp/normalized/library.mlir'):
            S.abi_table()
            self.assertEqual(os.environ['POLYGEIST_KERNEL_LIBRARY'], '/tmp/normalized/library.mlir')
        with patch.object(S.ABI, 'build_table', side_effect=build), \
             patch.object(S, '_CALLER_KERNEL_LIBRARY', '/caller/library.mlir'), \
             patch.dict(os.environ, POLYGEIST_KERNEL_LIBRARY='/tmp/normalized/library.mlir'):
            S.abi_table()
        self.assertEqual(seen, [None, '/caller/library.mlir'])


class OptionalVerification(unittest.TestCase):
    TEXT = 'module {\n  %r = kernel.launch @dot(%a) : (tensor<?xf64>) -> f64\n}\n'

    def proof(self, **changes):
        proof = dict(schema=2, pipeline='imported-specifications-only', backend='cuda',
                     output_sha256=S.digest(self.TEXT), configuration=S.semantic_configuration(),
                     emitted=['dot'], matches=[dict(specifications=['dot'], references=[])])
        proof.update(changes)
        return proof

    def test_default_rederives_inputs(self):
        os.environ.pop('POLYGEIST_SKIP_MATCH_VERIFY', None)
        with patch.object(S, 'semantic_inputs', side_effect=RuntimeError('rederived')):
            with self.assertRaisesRegex(RuntimeError, 'rederived'):
                S.verify(self.TEXT, self.proof(), backend='cuda')

    def test_opt_in_skips_rederivation_but_checks_this_ir(self):
        expensive = [patch.object(S, name, side_effect=AssertionError(name)) for name in
                     ('semantic_inputs', 'abi_table', 'registry', 'capabilities')]
        with patch.dict(os.environ, POLYGEIST_SKIP_MATCH_VERIFY='1'):
            for item in expensive:
                item.start()
                self.addCleanup(item.stop)
            S.verify(self.TEXT, self.proof(), backend='cuda')
            for proof, text in ((self.proof(), self.TEXT + '// edited\n'),
                                (self.proof(backend='cpu'), self.TEXT),
                                (self.proof(emitted=[]), self.TEXT),
                                (self.proof(matches=[]), self.TEXT)):
                with self.assertRaises(S.SpecificationError):
                    S.verify(text, proof, backend='cuda')
        for value in ('', '0'):
            with patch.dict(os.environ, POLYGEIST_SKIP_MATCH_VERIFY=value):
                self.assertFalse(S.verification_skipped())


class NormalizedLibraryReuse(unittest.TestCase):
    OPTION = '--normalize-linalg-matching-views=max-operand-rank=1'

    def setUp(self):
        import tempfile, shutil
        import library_prepared
        self.P = library_prepared
        self.root = Path(tempfile.mkdtemp(prefix='normalized-library-test-'))
        self.addCleanup(shutil.rmtree, self.root)
        env = patch.dict(os.environ, POLYGEIST_LIBRARY_CACHE_DIR=str(self.root / 'user'),
                         POLYGEIST_LIBRARY_PREPARED_DIR=str(self.root / 'prepared'))
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('POLYGEIST_LIBRARY_NO_CACHE', None)
        self.P._MEMORY.clear()
        self.addCleanup(self.P._MEMORY.clear)
        self.calls = []

    def normalized(self, original='module {}', compiler='compiler-a'):
        def normalize(source, option):
            self.calls.append(option)
            return source + '// ' + option
        with patch.object(S, 'normalize_views', side_effect=normalize), \
             patch.object(S, 'restore_library_metadata', side_effect=lambda a, b: b), \
             patch.object(S.PROVENANCE, 'file_hash', return_value=compiler):
            return S.normalized_library(self.OPTION, original)

    def test_reused_across_processes_until_an_input_changes(self):
        first = self.normalized()
        self.P._MEMORY.clear()  # a new compilation process
        self.assertEqual(self.normalized(), first)
        self.assertEqual(len(self.calls), 1)
        self.normalized(original='module { }')
        self.normalized(compiler='compiler-b')
        self.assertEqual(len(self.calls), 3)
        with patch.dict(os.environ, POLYGEIST_LIBRARY_NO_CACHE='1'):
            self.normalized()
        self.assertEqual(len(self.calls), 4)

    def test_rejects_unsupported_options(self):
        with self.assertRaises(S.SpecificationError):
            S.normalized_library('--canonicalize', 'module {}')


if __name__ == '__main__':
    unittest.main()
