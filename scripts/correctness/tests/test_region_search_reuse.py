"""Indexed search and proof reuse preserve candidate order and proof contexts."""
import copy
import os
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from region_match import matcher as M
from region_match import egg as E
from region_match import search as S
from region_match.compose import pair_plausible, signature
from region_match.equations import build_system
from region_match.mlir_parse import parse_module
from region_match.symexec import execute
from proof_metrics import ProofDeadline


def copy_system(dtype='f64'):
    text = '''module {
  func.func @copy(%n: index, %x: memref<?xTYPE>, %y: memref<?xTYPE>) {
    affine.for %i = 0 to %n {
      %v = affine.load %x[%i] : memref<?xTYPE>
      affine.store %v, %y[%i] : memref<?xTYPE>
    }
    return
  }
}'''.replace('TYPE', dtype)
    functions, aliases = parse_module(text)
    program = execute(functions[0], aliases, None)
    return build_system(program, set(range(len(program.top_ops))))


def specification(name, system):
    return SimpleNamespace(name=name, system=system, sig=signature(system))


class RegionSearchReuse(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, POLYGEIST_NUMERIC_MODEL='relaxed',
                              EQSAT_ABLATION='full', POLYGEIST_SATURATION_TIMEOUT='0',
                              REGION_MATCH_NO_SEARCH_CACHE='0')
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_index_preserves_candidate_order_and_element_types(self):
        app = copy_system()
        specs = [specification('float', copy_system('f32')),
                 specification('first', app), specification('second', copy.deepcopy(app))]
        index = S.Catalog(specs)
        self.assertEqual([s.name for s in index.singles(app)], ['first', 'second'])
        for spec in specs:
            if list(M.enumerate_bindings(app, spec.system)):
                self.assertIn(spec, index.singles(app))

    def test_pair_lookup_is_identical_after_serialization(self):
        app = copy_system()
        specs = [specification('a', app), specification('b', copy_system('f32'))]
        index = pickle.loads(pickle.dumps(S.Catalog(specs)))
        wanted = [(a.name, b.name) for a in specs for b in specs
                  if pair_plausible(signature(app), a.sig, b.sig)]
        self.assertEqual([(a.name, b.name) for a, b in index.pairs(signature(app))], wanted)

    def test_keys_preserve_signed_zero_and_types(self):
        from region_match.equations import FConst
        self.assertNotEqual(S.freeze(0.0), S.freeze(-0.0))
        self.assertNotEqual(S.freeze(FConst(0.0)), S.freeze(FConst(-0.0)))
        value = FConst(1.0)
        key = S.freeze(value)
        value.v = 2.0
        self.assertNotEqual(key, S.freeze(value))
        context = S.Search()
        self.assertNotEqual(context.system_key(copy_system()),
                            context.system_key(copy_system('f32')))

    @S.scoped
    def test_complete_comparison_is_reused_without_result_aliasing(self):
        app = copy_system()
        binding = M.Binding({a: (a, a if a in app.outputs else None,
                                 tuple(range(buffer.rank))) for a, buffer in app.arrays.items()},
                            {p:p for p in M._used_params(app)}, {})
        work = S.current().comparison_work(app, app)
        with patch.object(M, '_compare_systems', wraps=M._compare_systems) as compare:
            first = M.compare_systems(app, app, binding, cache=work)
            self.assertTrue(first.ok)
            first.ok = False
            self.assertTrue(M.compare_systems(app, app, binding, cache=work).ok)
            self.assertEqual(compare.call_count, 1)

    @S.scoped
    def test_timeout_is_not_a_cached_comparison(self):
        app = copy_system()
        result = E.EggResult(False, 0, 0, 0, 0)
        result.timeout = True
        work = S.current().comparison_work(app, app)
        with patch.object(M, '_compare_systems', return_value=M.CompareResult(False, egg=[result])) as compare:
            for _ in range(2):
                M.compare_systems(app, app, M.Binding({}, {}, {}), cache=work)
            self.assertEqual(compare.call_count, 2)

    @S.scoped
    def test_proof_cache_and_graph_do_not_leak_bindings(self):
        a, b = E.Term.In(0), E.Term.In(1)
        self.assertTrue(E.check_equal(a, b, [(a, b)], []).ok)
        self.assertFalse(E.check_equal(a, b, [], []).ok)
        self.assertTrue(E.check_equal(a, b, [(a, b)], []).cached)
        self.assertEqual(S.current().stats['proof_graphs_prepared'], 1)
        self.assertEqual(S.current().stats['proof_graph_reuses'], 1)

    @S.scoped
    def test_failed_proof_restores_graph(self):
        a, b = E.Term.In(0), E.Term.In(1)
        def fail(graph, *args):
            from egglog import union
            graph.register(union(a).with_(b))
            raise ValueError('test interruption')
        with patch.object(E, '_check_equal_graph', side_effect=fail):
            with self.assertRaises(ValueError):
                E.check_equal(a, b, [], [])
        self.assertFalse(E.check_equal(a, b, [], []).ok)

    @S.scoped
    def test_proof_policy_and_ablation_are_in_cache_keys(self):
        a, b = E.Term.In(0), E.Term.In(1)
        self.assertTrue(E.check_equal(a+b, b+a, [], []).ok)
        with patch.dict(os.environ, EQSAT_ABLATION='none'):
            self.assertFalse(E.check_equal(a+b, b+a, [], []).ok)
        with patch.dict(os.environ, POLYGEIST_NUMERIC_MODEL='strict'):
            self.assertFalse(E.check_equal(a+b, b+a, [], []).ok)
        self.assertTrue(E.check_equal(a+b, b+a, [], []).cached)

    @S.scoped
    def test_proof_timeout_is_retried(self):
        with patch.dict(os.environ, POLYGEIST_SATURATION_TIMEOUT='1'), \
                patch('proof_metrics.graph_call', side_effect=ProofDeadline()) as worker:
            for _ in range(2):
                self.assertFalse(E.check_equal(E.Term.In(0), E.Term.In(0), [], []).ok)
            self.assertEqual(worker.call_count, 2)

    def test_scope_releases_all_context(self):
        self.assertIsNone(S.current())
        first = S.scoped(lambda: S.current())()
        second = S.scoped(lambda: S.current())()
        self.assertIsNot(first, second)
        self.assertIsNone(S.current())

    def test_eviction_of_equal_but_distinct_structural_keys(self):
        cache = S.BoundedCache(2)
        for i in range(5):
            key = S.freeze((copy_system(), i))
            cache[key] = i
            self.assertEqual(cache[copy.deepcopy(key)], i)
        self.assertEqual(len(cache), 2)


if __name__ == '__main__':
    unittest.main()
