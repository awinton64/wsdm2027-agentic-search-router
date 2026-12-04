"""Winton Labs step-aware experience router (MIT).

ALFWorld and HotpotQA use the router in algorithms/wl_router. WebShop keeps the official
BM25 baseline unchanged until it can be evaluated locally (no untested WebShop changes).
Any router exception falls back to the BM25 baseline's guidance for that call, so an
unexpected hidden-task format degrades to the baseline instead of failing the task.
"""
from algorithms.base import PlanningAlgorithm
from algorithms.baselines.bm25 import create_algorithm as bm25_baseline
from algorithms.wl_router.alfworld import AlfworldRouter
from algorithms.wl_router.hotpotqa import HotpotRouter


class SafeRouter(PlanningAlgorithm):
    requires_corpus = True

    def __init__(self, router, fallback):
        self.router, self.fallback = router, fallback
        self.router_ok = True

    def prepare(self, corpus):
        self.fallback.prepare(corpus)
        try:
            self.router.prepare(corpus)
            self.router_ok = True
        except Exception:
            self.router_ok = False

    def reset(self, initial, corpus):
        self.fallback.reset(initial, corpus)
        if self.router_ok:
            try:
                self.router.reset(initial, corpus)
                self.task_ok = True
                return
            except Exception:
                pass
        self.task_ok = False

    def get_guidance(self, state):
        if self.router_ok and getattr(self, 'task_ok', False):
            try:
                return self.router.get_guidance(state)
            except Exception:
                pass
        return self.fallback.get_guidance(state)


def create_algorithm(config):
    domain = config.get('domain')
    options = config.get('options', {}) or {}
    if domain == 'alfworld':
        return SafeRouter(AlfworldRouter(options.get('alfworld', {})), bm25_baseline(config))
    if domain == 'hotpotqa':
        return SafeRouter(HotpotRouter(options.get('hotpotqa', {})), bm25_baseline(config))
    return bm25_baseline(config)
