"""ALFWorld branch of the step-aware experience router (Winton Labs, MIT).

Per model call it rebuilds the task state from the current episode's own history,
retrieves similar solved states from the public trajectory library (step level,
BM25 over abstracted state tokens), and turns them into an object-agnostic plan,
a next-step suggestion and history alarms. Nothing here reads the task_id.
"""
import re
from collections import Counter, defaultdict

from algorithms.base import Guidance, PlanningAlgorithm
from algorithms.wl_router.common import clip, history_alarms, majority, norm_action, tokenize

TOOLS = {'heat': 'microwave', 'cool': 'fridge', 'clean': 'sinkbasin'}
LAMPS = ('desklamp', 'floorlamp')
OPENABLE = ('drawer', 'cabinet', 'fridge', 'microwave', 'safe')
TYPE_TEXT = {
    'place': 'put a {obj} in/on a {target}',
    'two': 'put two {obj}s in/on a {target} (two different {obj} objects)',
    'clean': 'clean a {obj} with the sinkbasin, then put it in/on a {target}',
    'heat': 'heat a {obj} with the microwave, then put it in/on a {target}',
    'cool': 'cool a {obj} with the fridge, then put it in/on a {target}',
    'look': 'hold a {obj} and turn on a {target} (look at it under the lamp)',
}
CORPUS_TYPES = {
    'pick_and_place_simple': 'place', 'pick_two_obj_and_place': 'two',
    'pick_clean_then_place_in_recep': 'clean', 'pick_heat_then_place_in_recep': 'heat',
    'pick_cool_then_place_in_recep': 'cool', 'look_at_obj_in_light': 'look',
}
_ART = r'(?:a |an |some |the )?'
GOAL_PATTERNS = [
    ('two', r'(?:put|find) two (\w+)(?: and put them)? (?:in|on|into|onto) ' + _ART + r'(\w+)'),
    ('clean', r'put ' + _ART + r'clean (\w+) (?:in|on|into|onto) ' + _ART + r'(\w+)'),
    ('clean', r'clean ' + _ART + r'(\w+) and put it (?:in|on|into|onto) ' + _ART + r'(\w+)'),
    ('heat', r'put ' + _ART + r'(?:hot|heated|warm) (\w+) (?:in|on|into|onto) ' + _ART + r'(\w+)'),
    ('heat', r'(?:heat|warm) ' + _ART + r'(\w+) and put it (?:in|on|into|onto) ' + _ART + r'(\w+)'),
    ('cool', r'put ' + _ART + r'(?:cool|cold|cooled|chilled) (\w+) (?:in|on|into|onto) ' + _ART + r'(\w+)'),
    ('cool', r'(?:cool|chill) ' + _ART + r'(\w+) and put it (?:in|on|into|onto) ' + _ART + r'(\w+)'),
    ('look', r'look at ' + _ART + r'(\w+) under ' + _ART + r'(desklamp|floorlamp|lamp)'),
    ('look', r'examine ' + _ART + r'(\w+) with ' + _ART + r'(desklamp|floorlamp|lamp)'),
    ('place', r'put ' + _ART + r'(\w+) (?:in|on|into|onto) ' + _ART + r'(\w+)'),
]
ITEM = re.compile(r'\b(?:a|an) ([a-z]+ \d+)')


def parse_goal(goal):
    text = ' '.join(goal.lower().replace('.', ' ').split())
    for kind, pattern in GOAL_PATTERNS:
        m = re.search(pattern, text)
        if m:
            return kind, m.group(1), m.group(2)
    return None, None, None


def fallback_parse(goal, objects, receptacles):
    """Unseen goal phrasing: pick the object and receptacle words from the corpus vocabulary."""
    known = set(objects) | set(receptacles)

    def single(w):
        for cut in (0, 1, 2):
            if cut == 0 or w.endswith('s'):
                stem = w[:-cut] if cut else w
                if stem in known:
                    return stem
        return w
    words = [single(w) for w in re.findall(r'[a-z]+', goal.lower())]
    lamp = next((w for w in words if w in LAMPS), None)
    obj = next((w for w in words if w in objects and w not in LAMPS and w not in receptacles), None)
    target = lamp or next((w for w in reversed(words) if w in receptacles and w != obj), None)
    if not obj or not target:
        return None, None, None
    text = ' '.join(words)
    if lamp:
        kind = 'look'
    elif re.search(r'\b(two|2|both)\b', text):
        kind = 'two'
    elif re.search(r'\b(clean|wash|rinse)', text):
        kind = 'clean'
    elif re.search(r'\b(hot|heat|warm)', text):
        kind = 'heat'
    elif re.search(r'\b(cool|cold|chill)', text):
        kind = 'cool'
    else:
        kind = 'place'
    return kind, obj, target


def kind_of(name):
    return name.rsplit(' ', 1)[0] if name else ''


def items_after(text, marker):
    i = text.find(marker)
    if i < 0:
        return []
    rest = text[i + len(marker):]
    end = rest.find('.')
    rest = rest if end < 0 else rest[:end]
    return ITEM.findall(rest)


class Room:
    """Task state rebuilt from the initial observation plus the episode's own history."""

    def __init__(self, goal, initial_observation, vocab=None):
        self.kind, self.obj, self.target = parse_goal(goal)
        if self.kind is None and vocab:
            self.kind, self.obj, self.target = fallback_parse(goal, *vocab)
        self.receptacles = items_after(initial_observation, 'you see ')
        self.location = None
        self.visited, self.closed, self.opened = set(), set(), set()
        self.contents = {}  # place -> list of item names last seen there
        self.holding = None
        self.processed = set()
        self.placed = []
        self.lamp_on = False
        self.lamp_places = set()
        self.verbs = []

    def observe_place(self, place, observation):
        found = None
        if 'you see nothing' in observation:
            found = []
        elif 'you see ' in observation:
            found = items_after(observation, 'you see ')
        if found is not None:
            self.contents[place] = found
            for item in found:
                if kind_of(item) in LAMPS:
                    self.lamp_places.add(place)

    def apply(self, action, observation, valid=True):
        action, obs = norm_action(action), observation or ''
        self.verbs.append(action.split(' ', 1)[0] if valid else 'invalid')
        if not valid:
            return
        m = re.search(r'You arrive at (?:the )?([a-z]+ \d+)', obs)
        if m:
            self.location = m.group(1)
            self.visited.add(self.location)
            if re.search(r'is closed', obs):
                self.closed.add(self.location)
            self.observe_place(self.location, obs)
            return
        m = re.search(r'You open the ([a-z]+ \d+)', obs)
        if m:
            place = m.group(1)
            self.closed.discard(place)
            self.opened.add(place)
            self.observe_place(place, obs)
            return
        m = re.search(r'You close the ([a-z]+ \d+)', obs)
        if m:
            self.closed.add(m.group(1))
            return
        m = re.search(r'You pick up the ([a-z]+ \d+) from the ([a-z]+ \d+)', obs)
        if m:
            self.holding = m.group(1)
            seen = self.contents.get(m.group(2))
            if seen and m.group(1) in seen:
                seen.remove(m.group(1))
            return
        m = re.search(r'You (?:move|put) the ([a-z]+ \d+) (?:to|in|on) the ([a-z]+ \d+)', obs)
        if m:
            item, place = m.group(1), m.group(2)
            if self.holding == item:
                self.holding = None
            self.contents.setdefault(place, []).append(item)
            if kind_of(item) == self.obj and kind_of(place) == self.target and item not in self.placed:
                self.placed.append(item)
            return
        m = re.search(r'You (heat|cool|clean) the ([a-z]+ \d+) using the ([a-z]+ \d+)', obs)
        if m:
            self.processed.add(m.group(2))
            return
        m = re.search(r'You turn on the ([a-z]+ \d+)', obs)
        if m:
            self.lamp_on = True
            self.lamp_places.add(self.location or '')

    # Derived facts
    def holding_target(self):
        return bool(self.holding) and kind_of(self.holding) == self.obj

    def tool(self):
        kind = TOOLS.get(self.kind)
        if not kind:
            return None
        named = [r for r in self.receptacles if kind_of(r) == kind]
        return named[0] if named else f'{kind} 1'

    def sightings(self, kind):
        out = []
        for place, found in self.contents.items():
            for item in found:
                if kind_of(item) == kind and item not in self.placed and item != self.holding:
                    if self.kind == 'two' and kind_of(place) == self.target:
                        continue  # do not take back an object already delivered
                    out.append((item, place))
        return out

    def phase(self):
        if self.kind is None:
            return 'unknown'
        if self.kind == 'look':
            return 'use_lamp' if self.holding_target() else ('drop' if self.holding else 'find')
        if self.holding and not self.holding_target():
            return 'drop'
        if self.kind == 'two' and len(self.placed) >= 2:
            return 'done'
        if not self.holding_target():
            return 'find'
        if self.kind in TOOLS and self.holding not in self.processed:
            return 'process'
        return 'deliver'

    def tokens(self):
        """Abstract state for step-level retrieval: roles, not object names."""
        here = kind_of(self.location) if self.location else 'start'
        role = ('target' if here == self.target else 'tool' if here == TOOLS.get(self.kind)
                else 'lamp' if self.location in self.lamp_places else 'place')
        visible = self.location and any(kind_of(i) == self.obj for i in self.contents.get(self.location, []))
        toks = [f'type_{self.kind}', f'phase_{self.phase()}', f'at_{role}',
                'obj_here' if visible else 'obj_not_here',
                'closed_here' if self.location in self.closed else 'open_here',
                f'placed_{len(self.placed)}', f'last_{self.verbs[-1] if self.verbs else "none"}']
        if self.sightings(self.obj):
            toks.append('obj_seen')
        return toks

    def abstract_action(self, action):
        a = norm_action(action)
        verb = a.split(' ', 1)[0] if a else ''

        def role(name):
            k = kind_of(name)
            if k == self.obj:
                return 'OBJ'
            if k == self.target:
                return 'TARGET'
            if k == TOOLS.get(self.kind):
                return 'TOOL'
            if k in LAMPS:
                return 'LAMP'
            return 'PLACE'
        names = re.findall(r'([a-z]+ \d+)', a)
        if verb == 'go':
            return f'go to {role(names[0])}' if names else 'go'
        if verb == 'take':
            return 'take OBJ from here' if names and role(names[0]) == 'OBJ' else 'take other object'
        if verb == 'move':
            return f'move held object to {role(names[1]) if len(names) > 1 else "PLACE"}'
        if verb in ('heat', 'cool', 'clean'):
            return f'{verb} OBJ with TOOL'
        if verb in ('open', 'close', 'use', 'examine'):
            return f'{verb} {role(names[0]) if names else "PLACE"}'
        return verb


def ranked_places(room, kind, prior, exclude=()):
    counts = prior.get(kind, Counter())
    total = sum(counts.values()) or 1
    unchecked = [r for r in room.receptacles
                 if r not in exclude and (r not in room.visited or r in room.closed)]
    order = {r: i for i, r in enumerate(room.receptacles)}
    return sorted(unchecked, key=lambda r: (-counts.get(kind_of(r), 0) / total, order[r]))


class AlfworldRouter(PlanningAlgorithm):
    def __init__(self, options=None):
        options = options or {}
        self.top_windows = int(options.get('top_windows', 15))
        self.learn_online = bool(options.get('learn_online', True))
        self.corpus = None
        self.prior = defaultdict(Counter)
        self.windows, self.window_ids, self.window_next = [], [], []
        self.skeletons = []  # (kind, goal tokens, skeleton, task_id)
        self.index = self.goal_index = None
        self.goal = self.initial = ''
        self.last_history = ()
        self.vocab = None

    # Preparation over the public corpus (in memory only)
    def learn_observation(self, observation, weight=1):
        m = re.search(r'(?:You arrive at|You open) (?:the )?([a-z]+ \d+)', observation or '')
        if not m:
            return
        place = kind_of(m.group(1))
        for item in items_after(observation, 'you see '):
            self.prior[kind_of(item)][place] += weight

    def prepare(self, corpus):
        from rank_bm25 import BM25Okapi
        self.corpus = corpus
        self.prior = defaultdict(Counter)
        self.windows, self.window_ids, self.window_next, self.skeletons = [], [], [], []
        for row in corpus:
            kind = CORPUS_TYPES.get(row['task_id'].split('/')[-2].split('-')[0]) if '/' in row['task_id'] else None
            room = Room(row['goal'], row['observations'][0])
            if room.kind is None and kind:
                room.kind = kind
            skeleton = []
            for action, obs in zip(row['actions'], row['observations'][1:]):
                self.windows.append(room.tokens())
                self.window_ids.append(row['task_id'])
                abstract = room.abstract_action(action)
                self.window_next.append(abstract)
                skeleton.append(abstract)
                self.learn_observation(obs)
                m = re.search(r'You pick up the ([a-z]+ \d+) from the ([a-z]+ \d+)', obs)
                if m:
                    self.prior[kind_of(m.group(1))][kind_of(m.group(2))] += 2
                room.apply(action, obs)
            goal_tokens = tokenize(row['goal'])
            self.skeletons.append((room.kind, goal_tokens, skeleton, row['task_id']))
        objects = {kind_of(i) for counts in [self.prior] for i in counts}
        receptacles = {p for c in self.prior.values() for p in c}
        for row in corpus:
            receptacles.update(kind_of(r) for r in items_after(row['observations'][0], 'you see '))
        self.vocab = (objects - receptacles | set(LAMPS), receptacles)
        self.index = BM25Okapi(self.windows)
        self.goal_index = BM25Okapi([s[1] or ['empty'] for s in self.skeletons])

    def reset(self, initial, corpus):
        if self.corpus is not corpus:
            self.prepare(corpus)
        if self.learn_online and self.last_history:
            # In-run learning: object locations observed in earlier tasks of this run.
            for row in self.last_history:
                self.learn_observation(row.get('observation', ''))
        self.last_history = ()
        self.goal = initial.goal
        self.initial = initial.observation

    def skeleton_for(self, room):
        scores = self.goal_index.get_scores(tokenize(self.goal))
        ranked = sorted(range(len(self.skeletons)), key=lambda i: (-scores[i], self.skeletons[i][3]))
        same = [i for i in ranked if self.skeletons[i][0] == room.kind][:5]
        if not same:
            return None, ()
        best, _ = majority([' > '.join(self.skeletons[i][2]) for i in same])
        return best, tuple(self.skeletons[i][3] for i in same)

    def next_votes(self, room):
        tokens = room.tokens()
        scores = self.index.get_scores(tokens)
        ranked = sorted(range(len(self.windows)), key=lambda i: (-scores[i], self.window_ids[i]))[:200]
        # Keep only windows in the same abstract situation (phase, location role, object visibility).
        key = set(tokens[1:4])
        top = [i for i in ranked if key <= set(self.windows[i])][:self.top_windows]
        if len(top) < 3:
            return Counter(), ()
        votes = Counter(self.window_next[i] for i in top)
        ids = []
        for i in top:
            if self.window_ids[i] not in ids:
                ids.append(self.window_ids[i])
        return votes, tuple(ids)  # every trajectory behind the vote, not a sample

    def suggestion(self, room, available):
        avail = set(norm_action(a) for a in available)
        here = room.location
        phase = room.phase()

        def act(text):
            return text, norm_action(text) in avail

        def find(kind):
            seen = room.sightings(kind)
            for item, place in seen:
                if place == here:
                    return act(f'take {item} from {place}')
            if seen:
                return act(f'go to {seen[0][1]}')
            if here in room.closed:
                return act(f'open {here}')
            ranked = ranked_places(room, kind, self.prior, exclude=(here,))
            if ranked:
                return act(f'go to {ranked[0]}')
            return None, False

        if phase == 'drop':
            return act(f'move {room.holding} to {here}') if here else (None, False)
        if phase == 'find':
            return find(room.obj)
        if phase == 'process':
            tool = room.tool()
            if here != tool:
                return act(f'go to {tool}')
            return act(f'{room.kind} {room.holding} with {tool}')
        if phase == 'deliver':
            targets = [r for r in room.receptacles if kind_of(r) == room.target]
            if here in targets:
                if here in room.closed:
                    return act(f'open {here}')
                return act(f'move {room.holding} to {here}')
            if targets:
                return act(f'go to {targets[0]}')
        if phase == 'use_lamp':
            lamps = [p for p in room.lamp_places if p]
            if here in lamps:
                named = [i for i in room.contents.get(here, []) if kind_of(i) in LAMPS]
                return act(f'use {named[0]}' if named else f'use {room.target} 1')
            if lamps:
                return act(f'go to {sorted(lamps)[0]}')
            ranked = ranked_places(room, room.target if room.target in LAMPS else 'desklamp', self.prior,
                                   exclude=(here,))
            if ranked:
                return act(f'go to {ranked[0]}')
        return None, False

    def get_guidance(self, state):
        room = Room(self.goal or state.goal, self.initial or state.observation, self.vocab)
        for row in state.history:
            room.apply(row.get('action', ''), row.get('observation', ''), row.get('valid', True) is not False)
        self.last_history = state.history
        alarms, flags = history_alarms(state.history)
        if room.kind is None:
            text = ('Router guidance: act with exact commands from available_actions; check observations; '
                    'open closed receptacles to see inside; you can hold one object at a time.')
            if alarms:
                text += '\nAlerts:\n- ' + '\n- '.join(alarms)
            return Guidance(text, ())
        skeleton, skeleton_ids = self.skeleton_for(room)
        votes, window_ids = self.next_votes(room)
        obj, target = room.obj, room.target
        lines = ['Router guidance from similar solved tasks (advice; names below are from YOUR room):',
                 'Goal type: ' + TYPE_TEXT[room.kind].format(obj=obj, target=target) + '.']
        if skeleton:
            pretty = (skeleton.replace('OBJ', obj).replace('TARGET', target)
                      .replace('TOOL', TOOLS.get(room.kind, 'tool')).replace('LAMP', 'lamp')
                      .replace('PLACE', 'a likely place'))
            lines.append(f'Solved tasks of this type follow: {pretty}.')
        status = [f'holding {room.holding}' if room.holding else 'holding nothing']
        if room.kind in TOOLS:
            done = room.holding in room.processed if room.holding else False
            status.append(f'{room.kind}ed: {"yes" if done else "no"}')
        if room.kind == 'two':
            status.append(f'{len(room.placed)} of 2 {obj}s delivered'
                          + (f' ({", ".join(room.placed)}; do not take it back)' if room.placed else ''))
        if room.kind == 'look':
            status.append('lamp seen at ' + ', '.join(sorted(p for p in room.lamp_places if p))
                          if any(room.lamp_places) else 'lamp not seen yet')
        if room.location:
            status.append(f'you are at {room.location}')
        lines.append('Progress: ' + '; '.join(status) + '.')
        phase = room.phase()
        if phase == 'drop':
            lines.append(f'You are holding {room.holding}, which is not a {obj}. Put it down here first '
                         '(move it to your current place), then look for the ' + obj + '.')
        if phase in ('find', 'drop'):
            seen = room.sightings(obj)
            if seen:
                lines.append(f'A {obj} was already seen in this task: '
                             + ', '.join(f'{i} at {p}' for i, p in seen[:3]) + '. Go there and take it.')
            ranked = ranked_places(room, obj, self.prior, exclude=(room.location,))
            if ranked:
                shown = [r + (' (closed: open it)' if r in room.closed else ' (open it if closed)'
                              if kind_of(r) in OPENABLE else '') for r in ranked[:6]]
                lines.append(f'Places not checked yet, most likely to hold a {obj} first: ' + ', '.join(shown) + '.')
        if phase == 'use_lamp' and not any(room.lamp_places):
            ranked = ranked_places(room, target if target in LAMPS else 'desklamp', self.prior,
                                   exclude=(room.location,))
            if ranked:
                lines.append('Lamps are usually on: ' + ', '.join(ranked[:5]) + '.')
        suggestion, exact = self.suggestion(room, state.available_actions)
        if suggestion:
            lines.append(('Suggested next action (exact command): "' if exact else 'Suggested next step: ')
                         + suggestion + ('"' if exact else ''))
        # The public trajectories skip some steps, so the step-level vote is shown only as
        # corroboration of the tracked suggestion, never as a competing instruction.
        vote_shown = False
        if suggestion and votes:
            agree = votes.get(room.abstract_action(suggestion), 0)
            if agree >= 3:
                vote_shown = True
                lines.append(f'{agree} of the {sum(votes.values())} most similar solved states took this kind '
                             f'of step next ("{room.abstract_action(suggestion)}").')
        elif votes:
            vote_shown = True
            top, count = majority(list(votes.elements()))
            lines.append(f'In the {sum(votes.values())} most similar solved states, the next step was '
                         f'"{top}" ({count} times).')
        lines.append('Rules: use exact strings from available_actions; open closed receptacles to see inside; '
                     'you hold one object at a time; to put an object down use "move <object> to <receptacle>".')
        if alarms:
            extra = ''
            if flags & {'repeat', 'cycle', 'invalid'} and suggestion:
                extra = f' Do this instead: {suggestion}.'
            lines.append('Alerts:\n- ' + '\n- '.join(alarms) + extra)
        # retrieved_ids: every corpus trajectory behind a displayed plan or vote, and nothing else.
        used = (skeleton_ids if skeleton else ()) + (window_ids if vote_shown else ())
        ids = []
        for t in used:
            if t not in ids:
                ids.append(t)
        return Guidance('\n'.join(lines), tuple(ids))
