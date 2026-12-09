"""Prepared runtime objects are reused only when every compile input matches,
and companion runtime objects follow reachable shim references."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime_objects as R

CC = shutil.which('cc') or shutil.which('gcc')


@unittest.skipUnless(CC, 'requires a C compiler')
class PreparedRuntimeObjects(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'rt.h').write_text('#define VALUE 1\n')
        (self.root / 'rt.c').write_text('#include "rt.h"\nint value(void) { return VALUE; }\n')
        self.prepared = self.root / 'prepared'
        self.log = self.root / 'events.jsonl'
        env = patch.dict(os.environ, POLYGEIST_RUNTIME_CACHE_LOG=str(self.log))
        env.start()
        self.addCleanup(env.stop)

    def command(self, output, *flags):
        return [CC, '-O2', *flags, '-I' + str(self.root), '-c', str(self.root / 'rt.c'), '-o', str(output)]

    def events(self):
        return [json.loads(line)['status'] for line in self.log.read_text().splitlines()]

    def test_store_then_load_reuses_identical_object(self):
        stored = self.root / 'a' / 'rt.o'
        stored.parent.mkdir()
        R.store(self.prepared, str(stored), self.command(stored))
        manifest = json.loads(next(self.prepared.glob('*/manifest.json')).read_text())
        self.assertIn(str(self.root / 'rt.h'), manifest['dependencies'])
        self.assertIn('<output>', manifest['command'])
        loaded = self.root / 'b' / 'rt.o'
        loaded.parent.mkdir()
        self.assertTrue(R.load(self.prepared, str(loaded), self.command(loaded)))
        self.assertEqual(loaded.read_bytes(), stored.read_bytes())
        self.assertEqual(self.events(), ['stored', 'prepared_hit'])

    def test_changed_header_flags_or_compiler_miss(self):
        stored = self.root / 'rt.o'
        R.store(self.prepared, str(stored), self.command(stored))
        out = self.root / 'out.o'
        self.assertFalse(R.load(self.prepared, str(out), self.command(out, '-DOTHER')))
        with patch.object(R, 'compiler_identity', return_value={'compiler': 'different'}):
            self.assertFalse(R.load(self.prepared, str(out), self.command(out)))
        (self.root / 'rt.h').write_text('#define VALUE 2\n')
        self.assertFalse(R.load(self.prepared, str(out), self.command(out)))
        self.assertFalse(out.exists())
        self.assertEqual(self.events(), ['stored', 'miss', 'miss', 'stale'])

    def test_reachable_strong_references_only(self):
        (self.root / 'lib.c').write_text('''
extern int companion(int);
extern int optional(int) __attribute__((weak));
static int helper(int x) { return companion(x); }
int uses_companion(int x) { return helper(x) + 1; }
int unrelated(int x) { return x + 2; }
int weak_user(int x) { return optional ? optional(x) : x; }
''')
        (self.root / 'a.c').write_text('int unrelated(int); int weak_user(int);'
                                       'int main(void) { return unrelated(0) + weak_user(0); }\n')
        (self.root / 'b.c').write_text('int uses_companion(int); int main(void) { return uses_companion(0); }\n')
        for name in ('lib', 'a', 'b'):
            subprocess.run([CC, '-O0', '-ffunction-sections', '-fdata-sections', '-c',
                            str(self.root / f'{name}.c'), '-o', str(self.root / f'{name}.o')], check=True)
        lib = str(self.root / 'lib.o')
        self.assertNotIn('companion', R.reachable_undefined('readelf', lib, [str(self.root / 'a.o')]))
        self.assertNotIn('optional', R.reachable_undefined('readelf', lib, [str(self.root / 'a.o')]))
        self.assertIn('companion', R.reachable_undefined('readelf', lib, [str(self.root / 'b.o')]))


if __name__ == '__main__':
    unittest.main()
