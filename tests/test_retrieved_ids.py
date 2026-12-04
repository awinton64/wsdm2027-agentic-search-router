"""retrieved_ids must list exactly the corpus trajectories that shape the guidance.

The organizer FAQ asks for the task_id of every specific corpus row used. Each test
re-derives, independently of the reporting code, which rows feed something the guidance
shows (the ALFWorld plan skeleton and step vote, the HotpotQA type vote and examples) and
checks that the reported IDs are that set: nothing missing, nothing extra, no duplicates.
Corpus-wide statistics (location prior, stage statistics, vocabulary) aggregate every row
and are not a selection of specific trajectories.

Run inside the built image (it has rank_bm25 and the organizer's algorithms package):
  docker run --rm --network none -v "$PWD/tests:/tests:ro" [-v DATA:/data:ro -e WL_DATA_DIR=/data] \
      --entrypoint python IMAGE -m unittest discover -s /tests -v
WL_DATA_DIR (optional) is a directory with <domain>/trajectories.jsonl from the public
corpus; with it the checks also run over real corpus rows and dev questions.
"""
import json
import os
import re
import unittest
from pathlib import Path

from algorithms.base import PlanningInput
from algorithms.methods.router import create_algorithm
from algorithms.wl_router.alfworld import AlfworldRouter, Room
from algorithms.wl_router.common import tokenize
from algorithms.wl_router.hotpotqa import YESNO, HotpotRouter, comparison_options

VOTE_LINE = re.compile(r'(?:\d+ of the|In the) (\d+) most similar solved states')


def load_corpus(domain):
    root = os.environ.get('WL_DATA_DIR')
    path = Path(root) / domain / 'trajectories.jsonl' if root else None
    if not path or not path.is_file():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    # Same row shape the framework passes to prepare() (environments/__init__.py).
    return [{**r, 'actions': [s['action'] for s in r['steps']],
             'observations': [r['initial_observation']] + [s['observation'] for s in r['steps']]} for r in rows]


def state(goal, observation, history=(), available=(), domain='alfworld'):
    return PlanningInput(task_id='unused', goal=goal, observation=observation,
                         available_actions=tuple(available), history=tuple(history), domain=domain)


def dedupe(ids):
    out = []
    for t in ids:
        if t not in out:
            out.append(t)
    return out


class Spy(list):
    """A list that records which indices were read."""

    def __init__(self, items):
        super().__init__(items)
        self.read = set()

    def __getitem__(self, i):
        self.read.add(i)
        return super().__getitem__(i)


def expected_alfworld(router, st, text):
    room = Room(router.goal or st.goal, router.initial or st.observation, router.vocab)
    for row in st.history:
        room.apply(row.get('action', ''), row.get('observation', ''), row.get('valid', True) is not False)
    if room.kind is None:
        return [], None
    scores = router.goal_index.get_scores(tokenize(router.goal))
    ranked = sorted(range(len(router.skeletons)), key=lambda i: (-scores[i], router.skeletons[i][3]))
    same = [i for i in ranked if router.skeletons[i][0] == room.kind][:5]
    skeleton_ids = [router.skeletons[i][3] for i in same]
    tokens = room.tokens()
    scores = router.index.get_scores(tokens)
    ranked = sorted(range(len(router.windows)), key=lambda i: (-scores[i], router.window_ids[i]))[:200]
    top = [i for i in ranked if set(tokens[1:4]) <= set(router.windows[i])][:router.top_windows]
    shown = VOTE_LINE.search(text)
    window_ids = []
    if shown:
        assert len(top) >= 3 and int(shown.group(1)) == len(top), (shown.group(0), len(top))
        window_ids = [router.window_ids[i] for i in top]
    return dedupe(skeleton_ids + window_ids), (top if shown else None)


def expected_hotpot(router, goal):
    scores = router.index.get_scores(tokenize(goal))
    ranked = sorted(range(len(router.corpus)), key=lambda i: (-scores[i], router.corpus[i]['task_id']))
    voters = [i for i in ranked[:15] if router.labels[i]]
    override = comparison_options(goal) or (
        re.search(r'\b(both|same|older|younger|earlier|later|first|longer|taller|larger|more|fewer)\b', goal.lower())
        and YESNO.match(goal))
    if override:
        qtype, voters = 'comparison', []
    else:
        counts = {}
        for i in voters:
            counts[router.labels[i]] = counts.get(router.labels[i], 0) + 1
        qtype = max(counts, key=lambda k: (counts[k], -voters.index(next(j for j in voters
                                                                         if router.labels[j] == k)))) \
            if counts else 'bridge'
    same = [i for i in ranked if router.labels[i] == qtype][:router.examples]
    return dedupe(router.corpus[i]['task_id'] for i in same + voters)


class AlfworldIds(unittest.TestCase):
    def check(self, router, st):
        router.window_next = Spy(router.window_next)
        guidance = router.get_guidance(st)
        read = router.window_next.read
        router.window_next = list(router.window_next)
        want, top = expected_alfworld(router, st, guidance.text)
        got = list(guidance.retrieved_ids)
        self.assertEqual(len(got), len(set(got)), 'duplicate IDs')
        self.assertEqual(set(got), set(want))
        if top is not None:  # the windows actually counted are the ones the oracle expects
            self.assertEqual(read, set(top))
        return guidance

    def test_fifteen_vote_rows_all_reported(self):
        """Regression (review of submission-r1): a vote over 15 distinct trajectories lists all 15, not 5."""
        rows = []
        for n in range(20):
            rows.append({'task_id': f'public-{n:02d}', 'goal': 'put a apple in fridge.',
                         'actions': ['go to cabinet 1'],
                         'observations': ['You are in the middle of a room. Looking quickly around you, '
                                          'you see a cabinet 1, and a fridge 1.',
                                          'You arrive at cabinet 1. On the cabinet 1, you see nothing.']})
        router = AlfworldRouter()
        router.reset(state('put a apple in fridge.', 'You are in the middle of a room.'), rows)
        guidance = self.check(router, state('put a apple in fridge.', 'You are in the middle of a room.'))
        self.assertIn('In the 15 most similar solved states, the next step was "go to PLACE" (15 times).',
                      guidance.text)
        self.assertEqual(set(guidance.retrieved_ids), {f'public-{n:02d}' for n in range(15)})

    def test_unused_vote_not_reported(self):
        """When the vote is computed but not shown, its rows are not listed; the plan's rows still are."""
        rows = [{'task_id': f'public-{n:02d}', 'goal': 'put a apple in fridge.', 'actions': ['open cabinet 1'],
                 'observations': ['You are in the middle of a room. Looking quickly around you, '
                                  'you see a cabinet 1, and a fridge 1.',
                                  'You open the cabinet 1. In it, you see nothing.']}
                for n in range(20)]
        router = AlfworldRouter()
        initial = ('You are in the middle of a room. Looking quickly around you, you see a cabinet 1, '
                   'a countertop 1, and a fridge 1.')
        router.reset(state('put a apple in fridge.', initial), rows)
        # The suggestion is "go to ..."; all 15 windows voted "open PLACE", so no vote line is shown.
        guidance = self.check(router, state('put a apple in fridge.', initial, available=['go to cabinet 1']))
        self.assertIn('Suggested next action', guidance.text)
        self.assertIsNone(VOTE_LINE.search(guidance.text))
        self.assertEqual(set(guidance.retrieved_ids), {f'public-{n:02d}' for n in range(5)})

    def test_router_path_is_live(self):
        algorithm = create_algorithm({'domain': 'alfworld'})
        rows = [{'task_id': 'public-00', 'goal': 'put a apple in fridge.', 'actions': ['go to fridge 1'],
                 'observations': ['You are in the middle of a room. Looking quickly around you, you see a fridge 1.',
                                  'You arrive at fridge 1. The fridge 1 is closed.']}]
        algorithm.prepare(rows)
        st = state('put a apple in fridge.', rows[0]['observations'][0])
        algorithm.reset(st, rows)
        self.assertTrue(algorithm.get_guidance(st).text.startswith('Router guidance'))

    def test_public_corpus(self):
        corpus = load_corpus('alfworld')
        if corpus is None:
            self.skipTest('WL_DATA_DIR not set')
        router = AlfworldRouter()
        router.prepare(corpus)
        calls = wide = 0
        for row in corpus[::25]:  # 40 rows, every prefix of each episode
            initial = row['observations'][0]
            router.reset(state(row['goal'], initial), corpus)
            for k in range(len(row['actions']) + 1):
                history = [{'action': a, 'observation': o, 'valid': True}
                           for a, o in zip(row['actions'][:k], row['observations'][1:k + 1])]
                guidance = self.check(router, state(row['goal'], row['observations'][k], history,
                                                    available=row['actions']))
                calls += 1
                wide += len(guidance.retrieved_ids) > 5
        self.assertGreater(calls, 100)
        self.assertGreater(wide, 0, 'no call exercised more than five IDs')


class HotpotIds(unittest.TestCase):
    def check(self, router, goal, history=()):
        router.reset(state(goal, '', domain='hotpotqa'), router.corpus)
        guidance = router.get_guidance(state(goal, '', history, domain='hotpotqa'))
        got = list(guidance.retrieved_ids)
        self.assertEqual(len(got), len(set(got)), 'duplicate IDs')
        self.assertEqual(set(got), set(expected_hotpot(router, goal)))
        return guidance

    def test_type_vote_rows_reported(self):
        """Regression (review of submission-r1): 15 rows vote on the question type, 2 are shown; all 15 listed."""
        rows = [{'task_id': f'hotpot/bridge/{n:02d}', 'goal': f'Which magazine did the founder of studio {n} edit?',
                 'actions': ['search[studio]', 'finish[x]'], 'observations': ['', '', '']} for n in range(18)]
        rows += [{'task_id': 'hotpot/comparison/a', 'goal': 'Is A older than B?', 'actions': ['finish[yes]'],
                  'observations': ['', '']}]
        router = HotpotRouter()
        router.prepare(rows)
        guidance = self.check(router, 'Which magazine did the founder of the studio edit?')
        self.assertEqual(len(guidance.retrieved_ids), 15)

    def test_comparison_override_lists_examples_only(self):
        rows = [{'task_id': f'hotpot/bridge/{n:02d}', 'goal': f'Is studio {n} older than the magazine?',
                 'actions': ['finish[no]'], 'observations': ['', '']} for n in range(10)]
        rows += [{'task_id': f'hotpot/comparison/{n}', 'goal': f'Who is older, A{n} or B{n}?',
                  'actions': ['finish[A]'], 'observations': ['', '']} for n in range(3)]
        router = HotpotRouter()
        router.prepare(rows)
        guidance = self.check(router, 'Is the studio older than the magazine?')
        self.assertTrue(all('/comparison/' in t for t in guidance.retrieved_ids))
        self.assertEqual(len(guidance.retrieved_ids), 2)

    def test_public_corpus(self):
        corpus = load_corpus('hotpotqa')
        if corpus is None:
            self.skipTest('WL_DATA_DIR not set')
        router = HotpotRouter()
        router.prepare(corpus)
        goals = [r['goal'] for r in corpus[::10]]
        tasks = Path(os.environ['WL_DATA_DIR']) / 'hotpotqa' / 'tasks.jsonl'
        if tasks.is_file():
            goals += [json.loads(line)['goal'] for line in tasks.read_text().splitlines() if line.strip()]
        wide = 0
        for goal in goals:
            guidance = self.check(router, goal, [{'action': 'search[x]', 'observation': 'y', 'valid': True}])
            wide += len(guidance.retrieved_ids) > router.examples
        self.assertGreater(wide, 0, 'no call exercised the type vote')


if __name__ == '__main__':
    unittest.main()
