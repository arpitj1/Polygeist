"""A region search budget bounds each proof, even one native saturation step.

SIGALRM cannot interrupt egglog inside EGraph.run, so the budget must reach
the proof itself: proofs started under proof_metrics.budget run in the
killable worker with the budget's remaining time.
"""
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import proof_metrics as P
from region_match import egg as E


def product(terms):
    out = terms[0]
    for term in terms[1:]:
        out = out * term
    return out


def unprovable_product(k):
    """x0*...*x(k-1) against the reversed product plus x(k).  Associativity
    and commutativity grow the e-graph exponentially in k; the proof can
    never succeed, so saturation runs its whole iteration budget (k=12 takes
    ~26 s in process on the artifact VM, k=14 several minutes)."""
    xs = [E.Term.In(i) for i in range(k)]
    return product(xs), product(xs[::-1]) + E.Term.In(k)


class RegionProofBudget(unittest.TestCase):
    def setUp(self):
        environment = {k: v for k, v in os.environ.items()
                       if k != 'POLYGEIST_SATURATION_TIMEOUT'}
        environment['POLYGEIST_NUMERIC_MODEL'] = 'relaxed'
        self.environment = patch.dict(os.environ, environment, clear=True)
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        P.stop_worker()

    def test_long_saturation_is_cut_off_at_the_budget(self):
        left, right = unprovable_product(14)
        started = time.monotonic()
        with P.budget(3):
            result = E.check_equal(left, right, [], [], iters=10, collect=False)
        elapsed = time.monotonic() - started
        self.assertFalse(result.ok)
        self.assertTrue(result.timeout)
        self.assertLess(elapsed, 3 + 2)  # budget plus process teardown
        self.assertIsNone(P._worker)    # the saturating worker was killed

    def test_proof_within_budget_is_unchanged(self):
        a, b = E.Term.In(0), E.Term.In(1)
        local = E.check_equal(a + b, b + a, [], [], collect=False)
        with P.budget(60):
            bounded = E.check_equal(a + b, b + a, [], [], collect=False)
        self.assertTrue(local.ok)
        self.assertEqual((bounded.ok, bounded.iters, bounded.timeout),
                         (local.ok, local.iters, False))

    def test_worker_graph_reuse_does_not_leak_bindings(self):
        a, b = E.Term.In(0), E.Term.In(1)
        with P.budget(60):
            self.assertTrue(E.check_equal(a, b, [(a, b)], [], collect=False).ok)
            self.assertFalse(E.check_equal(a, b, [], [], collect=False).ok)
            self.assertTrue(E.check_equal(a + b, b + a, [], [], collect=False).ok)

    def test_without_budget_or_deadline_proofs_stay_in_process(self):
        a, b = E.Term.In(0), E.Term.In(1)
        with patch.object(P, 'graph_call', side_effect=AssertionError('worker used')):
            self.assertTrue(E.check_equal(a + b, b + a, [], []).ok)
            with P.budget(0):
                self.assertTrue(E.check_equal(a + b, b + a, [], []).ok)

    def test_limit_is_the_tighter_of_deadline_and_budget(self):
        self.assertEqual(P.proof_seconds(), 0)
        with P.budget(30):
            self.assertTrue(29 < P.proof_seconds() <= 30)
            with patch.dict(os.environ, POLYGEIST_SATURATION_TIMEOUT='10'):
                self.assertEqual(P.proof_seconds(), 10)
            with P.budget(5):
                self.assertTrue(4 < P.proof_seconds() <= 5)
            with P.without_deadline():
                self.assertEqual(P.proof_seconds(), 0)
        with patch.dict(os.environ, POLYGEIST_SATURATION_TIMEOUT='10'):
            self.assertEqual(P.proof_seconds(), 10)

    def test_region_splice_bounds_matching_by_its_budget(self):
        import region_match
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib_v2'))
        import match_v2
        seen = []

        def match_regions(*args, **kwargs):
            seen.append(P.proof_seconds())
            return []
        with patch.object(region_match, 'has_matchable_work', return_value=True), \
                patch.object(region_match, 'load_specs'), \
                patch.object(region_match, 'match_regions', side_effect=match_regions):
            match_v2.splice_region_matches('module {}', [], budget=7)
        self.assertEqual(len(seen), 1)
        self.assertTrue(6 < seen[0] <= 7)
        self.assertEqual(P.proof_seconds(), 0)


if __name__ == '__main__':
    unittest.main()
