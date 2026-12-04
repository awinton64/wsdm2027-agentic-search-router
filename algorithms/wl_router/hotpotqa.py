"""HotpotQA branch of the step-aware experience router (Winton Labs, MIT).

Main job: make the agent submit through the tool (finish[...]) instead of answering
in plain text, keep answers short, and stop searching once evidence is in hand.
Retrieval: question-level BM25 for compact solved examples and a type vote, plus
step-level statistics of what solved runs did next at the same stage.
"""
import re
from collections import Counter, defaultdict

from algorithms.base import Guidance, PlanningAlgorithm
from algorithms.wl_router.common import clip, history_alarms, norm_action, tokenize

YESNO = re.compile(r'^\s*(is|are|was|were|do|does|did|can|could|has|have|had|will|would|should)\b', re.I)
SUBMIT = ('HOW TO ANSWER (the only way to score): call the hotpotqa_step tool with action '
          '"finish[<short answer>]". A reply written as plain text, without the tool call, ends the task '
          'and scores 0, even if the answer is right. Never answer in text; always call the tool.')
STYLE = ('Answer style: only the answer span, as worded in the documents: a name, title, date, number, '
         'or yes/no. No sentence, no explanation, no hedging.')


def kind_of_action(action):
    a = norm_action(action)
    for k in ('search', 'read', 'finish'):
        if a.startswith(k):
            return k
    return 'other'


def comparison_options(question):
    q = ' '.join(question.strip().rstrip('?').split())
    if ' or ' not in q:
        return None
    left, right = q.rsplit(' or ', 1)
    for sep in (':', ',', ' between ', ' - ', '--'):
        if sep in left:
            left = left.rsplit(sep, 1)[1]
            break
    else:
        return None
    left, right = left.strip(' ,'), right.strip(' ,')
    if not left or not right or len(left) > 80 or len(right) > 80:
        return None
    return left, right


class HotpotRouter(PlanningAlgorithm):
    def __init__(self, options=None):
        options = options or {}
        self.examples = int(options.get('examples', 2))
        self.nudge_after = int(options.get('nudge_after', 4))
        self.force_after = int(options.get('force_after', 8))
        self.corpus = self.index = None
        self.labels = []
        self.stage = defaultdict(Counter)
        self.goal = ''
        self.cached = None

    def prepare(self, corpus):
        from rank_bm25 import BM25Okapi
        self.corpus = corpus
        self.index = BM25Okapi([tokenize(r['goal']) or ['empty'] for r in corpus])
        self.labels = [('comparison' if '/comparison/' in r['task_id'] else
                        'bridge' if '/bridge/' in r['task_id'] else None) for r in corpus]
        self.stage = defaultdict(Counter)
        for row in corpus:
            n_search = n_read = 0
            last = 'start'
            for action in row['actions']:
                k = kind_of_action(action)
                self.stage[(min(n_search, 4), min(n_read, 3), last)][k] += 1
                self.stage[(min(n_search + n_read, 6), last)][k] += 1
                n_search += k == 'search'
                n_read += k == 'read'
                last = k

    def reset(self, initial, corpus):
        if self.corpus is not corpus:
            self.prepare(corpus)
        self.goal = initial.goal
        self.cached = self.retrieve(initial.goal)

    def retrieve(self, goal):
        scores = self.index.get_scores(tokenize(goal))
        ranked = sorted(range(len(self.corpus)), key=lambda i: (-scores[i], self.corpus[i]['task_id']))
        voters = [i for i in ranked[:15] if self.labels[i]]
        votes = Counter(self.labels[i] for i in voters)
        options = comparison_options(goal)
        if options or re.search(r'\b(both|same|older|younger|earlier|later|first|longer|taller|larger|more|fewer)\b',
                                goal.lower()) and YESNO.match(goal):
            qtype = 'comparison'
            voters = []  # the vote was not used
        else:
            qtype = votes.most_common(1)[0][0] if votes else 'bridge'
        same = [i for i in ranked if self.labels[i] == qtype][:self.examples]
        return qtype, options, same, voters

    def example_text(self, i):
        row = self.corpus[i]
        steps = []
        for a in row['actions']:
            k = kind_of_action(a)
            steps.append('read[<ID from the search results>]' if k == 'read' else clip(a, 90))
        return f'Q: {clip(row["goal"], 160)}\n   Tool calls: ' + ' -> '.join(steps)

    def get_guidance(self, state):
        if self.cached is None or self.goal != state.goal:
            self.goal = state.goal
            self.cached = self.retrieve(state.goal)
        qtype, options, same, voters = self.cached
        history = state.history
        kinds = [kind_of_action(h.get('action', '')) for h in history if h.get('valid', True) is not False]
        n_search, n_read = kinds.count('search'), kinds.count('read')
        last = kinds[-1] if kinds else 'start'
        lines = [SUBMIT, STYLE]
        if YESNO.match(state.goal):
            lines.append('This is a yes/no question: submit finish[yes] or finish[no].')
        elif qtype == 'comparison' and options:
            lines.append(f'Comparison question: search each subject separately, then submit exactly one of '
                         f'"{options[0]}" or "{options[1]}" (copy the chosen name as written in the question).')
        elif qtype == 'comparison':
            lines.append('Comparison question: search each of the two subjects separately, find the compared '
                         'property for both, then submit the answer.')
        else:
            lines.append('Bridge question: first find the intermediate entity the question describes, then '
                         'search that entity by its name to get the final answer. Search result snippets often '
                         'already contain the answer.')
        if same:
            lines.append('Solved examples (format only; their facts are not evidence for this question):\n'
                         + '\n'.join(self.example_text(i) for i in same))
        stats = self.stage.get((min(n_search, 4), min(n_read, 3), last)) or \
            self.stage.get((min(n_search + n_read, 6), last)) or Counter()
        total = sum(stats.values())
        progress = f'Progress: {n_search} searches, {n_read} reads, {len(history)} actions used.'
        if total:
            share = round(100 * stats['finish'] / total)
            progress += f' At this stage, solved runs submitted finish next {share}% of the time.'
        lines.append(progress)
        if len(history) >= self.force_after:
            lines.append('SUBMIT NOW: call hotpotqa_step with finish[<your best answer>]. You have enough '
                         'evidence to give a best answer; an unsubmitted answer scores 0.')
        elif len(history) >= self.nudge_after or n_read >= 2:
            lines.append('If the evidence you already have answers the question, your next tool call must be '
                         'finish[<answer>]. Otherwise make one more targeted search, not a broad one.')
        if qtype == 'bridge' and not YESNO.match(state.goal) and n_search < 2 and len(history) < self.force_after \
                and len(history) >= 1:
            lines.append('Bridge check: the first search usually finds only the intermediate entity. Before '
                         'finish, search that entity by name and answer what the question asks about it; '
                         'submitting the intermediate entity itself is a common mistake.')
        searches = [norm_action(h.get('action', '')) for h in history if kind_of_action(h.get('action', '')) == 'search']
        dupes = [q for q, c in Counter(searches).items() if c > 1]
        if dupes:
            lines.append(f'You repeated the search "{clip(dupes[0], 80)}"; use different keywords or read a result.')
        alarms, _ = history_alarms(history)
        if alarms:
            lines.append('Alerts:\n- ' + '\n- '.join(alarms))
        lines.append('Reminder: every reply must be a hotpotqa_step tool call; end with finish[answer].')
        # retrieved_ids: the examples shown plus every corpus row whose label voted on the question type.
        ids = []
        for i in same + voters:
            if self.corpus[i]['task_id'] not in ids:
                ids.append(self.corpus[i]['task_id'])
        return Guidance('\n'.join(lines), tuple(ids))
