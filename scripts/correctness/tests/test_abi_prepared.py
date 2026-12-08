"""Installation metadata avoids preprocessing but never hides changed inputs."""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_abi_persistent_cache import PersistentABI, A, C
import abi_prepared as P


class PreparedABI(unittest.TestCase):
    bind = PersistentABI.bind
    call = PersistentABI.call

    def setUp(self):
        PersistentABI.setUp(self)
        self.prepared = self.root / 'installation'
        p = patch.dict(os.environ, POLYGEIST_ABI_PREPARED_DIR=str(self.prepared))
        p.start()
        self.addCleanup(p.stop)

    def prepare(self):
        P.prepare(A, self.prepared)

    def test_hit_never_preprocesses_or_derives_and_preserves_types(self):
        with patch.dict(os.environ, POLYGEIST_ABI_NO_CACHE='1'):
            expected = A.build_table()
        self.prepare()
        log = self.root / 'events.jsonl'
        with patch.object(A, 'spec_c_prototype', side_effect=AssertionError('preprocessed')), \
             patch.object(A, 'bind_spec', side_effect=AssertionError('derived')), \
             patch.dict(os.environ, POLYGEIST_ABI_CACHE_LOG=str(log)):
            actual = A.build_table()
            self.assertEqual(expected, actual)
            actual[1]['example'].binding['a'] = ('arg', 99)
            self.assertEqual(expected, A.build_table())
        self.assertEqual([json.loads(x)['status'] for x in log.read_text().splitlines()],
                         ['prepared_hit', 'prepared_hit'])
        self.assertFalse(self.cache.exists())

    def test_transitive_header_edit_rebuilds(self):
        self.prepare()
        self.header.write_text('#define TYPE double\n')
        self.assertEqual(A.build_table()[0]['example'].params[0].elem, 'double')
        self.assertEqual(A._build_call.call_count, 2)

    def test_each_derivation_dependency_invalidates(self):
        self.prepare()
        for count, relative in enumerate((
                'scripts/correctness/helper.py', 'runtime/helper.h', 'headers/vendor.h',
                'netlib/SRC/entry.f', 'generic_solver/lib_v3/raised/example.mlir',
                'generic_solver/lib_v3/manifest/example.json'), 2):
            p = self.root / relative
            p.write_text(p.read_text() + '\n')
            A.build_table()
            self.assertEqual(A._build_call.call_count, count, relative)

    def test_new_header_shadowing_old_include_invalidates(self):
        includes = self.root / 'include with spaces'
        includes.mkdir()
        self.header.rename(includes / 'types.h')
        with patch.dict(os.environ, CPATH=str(includes)):
            self.prepare()
            self.header.write_text('#define TYPE double\n')
            self.assertEqual(A.build_table()[0]['example'].params[0].elem, 'double')

    def test_changed_include_environment_rebuilds(self):
        first, second = self.root / 'first', self.root / 'second'
        first.mkdir()
        second.mkdir()
        self.header.rename(first / 'types.h')
        (second / 'types.h').write_text('#define TYPE double\n')
        with patch.dict(os.environ, CPATH=str(first)):
            self.prepare()
        with patch.dict(os.environ, CPATH=str(second)):
            self.assertEqual(A.build_table()[0]['example'].params[0].elem, 'double')

    def test_compiler_change_invalidates(self):
        self.prepare()
        context, roots = P.compiler_context(A)
        context['compiler_sha256'] = 'changed compiler'
        with patch.object(P, 'compiler_context', return_value=(context, roots)), \
             patch.object(A, 'spec_c_prototype', wraps=A.spec_c_prototype) as prototype:
            self.assertTrue(A.build_table()[0])
            self.assertTrue(prototype.called)

    def test_new_optional_include_invalidates(self):
        source = A.SPEC_DIR / 'raised/example.c'
        source.write_text('#if __has_include("optional.h")\n#include "optional.h"\n'
                          '#else\n#define TYPE float\n#endif\nvoid example(TYPE a) {}\n')
        self.prepare()
        (source.parent / 'optional.h').write_text('#define TYPE double\n')
        self.assertEqual(A.build_table()[0]['example'].params[0].elem, 'double')

    def test_deleted_header_falls_back_to_current_error(self):
        self.prepare()
        self.header.unlink()
        table = A.build_table()
        self.assertFalse(table[0])
        self.assertIn('example', table[2])

    def test_subset_and_policy_do_not_reuse_full_table(self):
        self.prepare()
        self.assertEqual(A.build_table([]), ({}, {}, {}))
        with patch.dict(os.environ, POLYGEIST_NUMERIC_MODEL='changed'):
            A.build_table()
        self.assertEqual(A._build_call.call_count, 2)

    def test_corruption_falls_back(self):
        self.prepare()
        next(self.prepared.glob('*.json')).write_text('{broken')
        self.assertTrue(A.build_table()[0])
        self.assertEqual(A._build_call.call_count, 2)

    def test_payload_tampering_falls_back(self):
        self.prepare()
        path = next(self.prepared.glob('*.json'))
        record = json.loads(path.read_text())
        record['data']['table'] = C.encode(({}, {}, {}))
        path.write_text(json.dumps(record))
        self.assertTrue(A.build_table()[0])
        self.assertEqual(A._build_call.call_count, 2)

    def test_disable_forces_fresh_derivation(self):
        self.prepare()
        with patch.dict(os.environ, POLYGEIST_ABI_NO_CACHE='1'):
            self.assertTrue(A.build_table()[0])
        self.assertEqual(A._build_call.call_count, 2)

    def test_read_only_installation_is_reusable(self):
        self.prepare()
        with patch.object(P.tempfile, 'NamedTemporaryFile', side_effect=AssertionError('write')):
            self.assertTrue(A.build_table()[0])

    def test_timestamp_inputs_are_not_prepared(self):
        self.header.write_text('#define TYPE float\nconst char *date = __DATE__;\n')
        with self.assertRaisesRegex(ValueError, 'time-dependent'):
            self.prepare()


if __name__ == '__main__':
    unittest.main()
