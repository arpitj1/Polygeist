"""Conservative candidate indexes and bounded reuse during one matching request.

Indexes only hoist necessary tests already made by the binding search. They
preserve specification order; a lookup never authorizes a library call.
"""
from collections import Counter, OrderedDict, defaultdict
from contextvars import ContextVar
import dataclasses
from functools import wraps
import os
from .affine import Aff
from .equations import F


def freeze(value):
    """Exact immutable keys, including signed floating zero and typed nodes."""
    if isinstance(value, float):
        return ('float', value.hex())
    if isinstance(value, Aff):
        return ('affine', value.terms, value.const)
    if isinstance(value, F):
        return (type(value).__qualname__, freeze(value.key()))
    if dataclasses.is_dataclass(value):
        return (type(value).__module__, type(value).__qualname__,
                tuple((f.name, freeze(getattr(value, f.name)))
                      for f in dataclasses.fields(value)))
    if isinstance(value, dict):
        return frozenset((freeze(k), freeze(v)) for k, v in value.items())
    if isinstance(value, (set, frozenset)):
        return frozenset(map(freeze, value))
    if isinstance(value, (tuple, list)):
        return tuple(map(freeze, value))
    return value


class BoundedCache(OrderedDict):
    def __init__(self, limit=2048):
        super().__init__()
        self.limit = limit

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.move_to_end(key)
        if len(self) > self.limit:
            # popitem may invoke our access-order __getitem__ after unlinking
            # the entry. Eviction must not try to promote that removed entry.
            super().__delitem__(next(iter(self)))


def single_key(system):
    from .matcher import _arr_info, _fun_ops
    return (tuple(sorted(_arr_info(system, a) for a in system.outputs)),
            frozenset(_fun_ops(system)))


class Catalog(list):
    """Picklable indexes, prepared with the validated reference catalog."""
    def __init__(self, specs):
        super().__init__(specs)
        self.single_index = defaultdict(list)
        self.pair_index = defaultdict(list)
        for spec in self:
            self.single_index[single_key(spec.system)].append(spec)
        # Keep the original nested-loop order, including stable tie breaking.
        for first in self:
            if first.sig is None:
                continue
            for second in self:
                if second.sig is not None:
                    self.pair_index[first.sig.funops | second.sig.funops].append((first, second))

    def singles(self, app):
        return self.single_index.get(single_key(app), ())

    def pairs(self, signature):
        from .compose import pair_plausible
        return [pair for pair in self.pair_index.get(signature.funops, ())
                if pair_plausible(signature, pair[0].sig, pair[1].sig)]


class Search:
    def __init__(self):
        self.stats = Counter()
        self.catalogs = {}
        self.system_keys = {}
        self.work = BoundedCache(512)
        self.compositions = BoundedCache(128)
        self.proofs = BoundedCache(4096)
        self.graphs = {}
        self.pairs = BoundedCache(256)

    def catalog(self, specs):
        if isinstance(specs, Catalog):
            return specs
        key = tuple(id(s) for s in specs)
        if key not in self.catalogs:
            self.catalogs[key] = Catalog(specs)
        return self.catalogs[key]

    def system_key(self, system):
        # Systems are immutable after construction during a matching request.
        # Hold the object as well as its key so Python cannot recycle its id.
        key = id(system)
        if key not in self.system_keys:
            semantic = (system.equations, system.outputs, system.arrays,
                        system.params, system.float_params, system.reads, system.atoms)
            self.system_keys[key] = (system, freeze(semantic))
        return self.system_keys[key][1]

    def comparison_work(self, app, spec):
        from .egg import policy_key
        key = (policy_key(), self.system_key(app), self.system_key(spec))
        if key not in self.work:
            self.work[key] = BoundedCache(2048)
        else:
            self.stats['comparison_work_hits'] += 1
        return self.work[key]


_CURRENT = ContextVar('region_matching_search', default=None)


def current():
    return _CURRENT.get()


def scoped(function):
    """Share work across nested/alternative searches, then release it."""
    @wraps(function)
    def run(*args, **kwargs):
        if current() is not None or os.environ.get('REGION_MATCH_NO_SEARCH_CACHE', '0') != '0':
            return function(*args, **kwargs)
        search = Search()
        token = _CURRENT.set(search)
        try:
            return function(*args, **kwargs)
        finally:
            _CURRENT.reset(token)
            from proof_metrics import emit
            emit('region_search_cache', **dict(search.stats))
    return run
