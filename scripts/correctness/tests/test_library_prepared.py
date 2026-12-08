"""A prepared Linalg library equals a fresh one and never hides changed inputs."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

CORRECTNESS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CORRECTNESS / 'lib_v2'), str(CORRECTNESS)]
import match_v2 as M
import library_prepared as P


class PreparedLibrary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        M.import_kernel_match(M.DEFAULT_LIB)
        with patch.dict(os.environ, POLYGEIST_LIBRARY_NO_CACHE='1'):
            cls.fresh = M.Library(M.DEFAULT_LIB)
        cls.expected = P.fingerprint(cls.fresh)

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='library-prepared-test-'))
        self.addCleanup(shutil.rmtree, self.root)
        self.prepared = self.root / 'prepared'
        self.user = self.root / 'user'
        self.log = self.root / 'events.jsonl'
        env = patch.dict(os.environ, POLYGEIST_LIBRARY_PREPARED_DIR=str(self.prepared),
                         POLYGEIST_LIBRARY_CACHE_DIR=str(self.user),
                         POLYGEIST_LIBRARY_CACHE_LOG=str(self.log))
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('POLYGEIST_LIBRARY_NO_CACHE', None)
        P._MEMORY.clear()
        self.addCleanup(P._MEMORY.clear)

    def events(self):
        if not self.log.exists():
            return []
        return [json.loads(line)['status'] for line in self.log.read_text().splitlines()]

    def library(self, path=None):
        return M.Library(path or M.DEFAULT_LIB)

    def test_prepared_hit_never_builds_and_matches_fresh_construction(self):
        P.prepare(M, M.DEFAULT_LIB, self.prepared)
        with patch.object(M.Library, '_build', side_effect=AssertionError('rebuilt')):
            restored = self.library()
        self.assertEqual(P.fingerprint(restored), self.expected)
        self.assertEqual(restored.path, M.DEFAULT_LIB)
        self.assertEqual(self.events(), ['prepared_hit'])
        self.assertFalse(self.user.exists())

    def test_every_load_returns_new_objects(self):
        P.prepare(M, M.DEFAULT_LIB, self.prepared)
        first = self.library()
        first.specs[0].meta['edited'] = True
        first.specs = first.specs[:1]
        second = self.library()
        self.assertEqual(P.fingerprint(second), self.expected)
        self.assertIsNot(first.specs[0], second.specs[0])
        self.assertEqual(self.events(), ['prepared_hit', 'memory_hit'])

    def test_miss_builds_then_reuses_user_cache_in_new_process(self):
        self.assertEqual(P.fingerprint(self.library()), self.expected)
        self.assertEqual(self.events(), ['miss'])
        P._MEMORY.clear()
        with patch.object(M.Library, '_build', side_effect=AssertionError('rebuilt')):
            self.assertEqual(P.fingerprint(self.library()), self.expected)
        self.assertEqual(self.events(), ['miss', 'hit'])

    def test_changed_library_text_or_manifest_misses(self):
        P.prepare(M, M.DEFAULT_LIB, self.prepared)
        edited = self.root / 'library.mlir'
        edited.write_text(M.DEFAULT_LIB.read_text() + '\n// edited\n')
        self.assertNotEqual(P.key(M, edited.read_text()), P.key(M, M.DEFAULT_LIB.read_text()))
        self.library(edited)
        self.assertEqual(self.events(), ['miss'])
        spec_dir = self.root / 'suite'
        shutil.copytree(M.SPEC_DIR / 'manifest', spec_dir / 'manifest')
        before = P.key(M, M.DEFAULT_LIB.read_text())
        with patch.object(M, 'SPEC_DIR', spec_dir):
            self.assertEqual(P.key(M, M.DEFAULT_LIB.read_text()), before)
            manifest = sorted((spec_dir / 'manifest').glob('*.json'))[0]
            manifest.write_text(manifest.read_text() + '\n')
            self.assertNotEqual(P.key(M, M.DEFAULT_LIB.read_text()), before)

    def test_source_change_misses(self):
        before = P.key(M, M.DEFAULT_LIB.read_text())
        source = self.root / 'kernel_match.py'
        source.write_text(Path(M.KM.__file__).read_text() + '\n# edited\n')
        with patch.object(M.KM, '__file__', str(source)):
            self.assertNotEqual(P.key(M, M.DEFAULT_LIB.read_text()), before)

    def test_corrupt_or_foreign_entries_fall_back(self):
        P.prepare(M, M.DEFAULT_LIB, self.prepared)
        entry = next(self.prepared.glob('*.pkl'))
        for content in (b'not a pickle', entry.read_bytes()[:-100]):
            entry.write_bytes(content)
            P._MEMORY.clear()
            self.assertEqual(P.fingerprint(self.library()), self.expected)
            shutil.rmtree(self.user, ignore_errors=True)
        self.assertEqual(self.events(), ['miss', 'miss'])

    def test_disabled_cache_neither_reads_nor_writes(self):
        P.prepare(M, M.DEFAULT_LIB, self.prepared)
        with patch.dict(os.environ, POLYGEIST_LIBRARY_NO_CACHE='1'), \
             patch.object(P, '_read', side_effect=AssertionError('read')):
            self.assertEqual(P.fingerprint(self.library()), self.expected)
        self.assertEqual(self.events(), [])
        self.assertFalse(self.user.exists())


if __name__ == '__main__':
    unittest.main()
