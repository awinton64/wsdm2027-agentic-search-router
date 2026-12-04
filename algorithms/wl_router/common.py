"""Shared helpers for the Winton Labs step-aware experience router (MIT)."""
import re
from collections import Counter

MAX_ACTIONS = 50


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def clip(text, limit):
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[:limit - 3] + '...'


def norm_action(action):
    return ' '.join(str(action).strip().lower().split())


def history_alarms(history, max_actions=MAX_ACTIONS):
    """Reminders computed only from the current task's own action history.

    Returns (lines, flags). flags tells the domain module which alarms fired so it
    can add a domain-specific way out of the loop.
    """
    lines, flags = [], set()
    if not history:
        return lines, flags
    last = history[-1]
    if last.get('valid') is False or last.get('error'):
        flags.add('invalid')
        reason = clip(last.get('error') or 'rejected', 120)
        lines.append(f'Your last action "{clip(last.get("action", ""), 100)}" was rejected ({reason}). '
                     'Do not send it again in the same form.')
    actions = [norm_action(h.get('action', '')) for h in history]
    run = 1
    while run < len(actions) and actions[-1 - run] == actions[-1]:
        run += 1
    if run >= 2:
        flags.add('repeat')
        lines.append(f'You have sent "{clip(actions[-1], 80)}" {run} times in a row; '
                     'repeating it will not change the result. Choose a different action.')
    window = actions[-8:]
    if len(window) >= 6 and len(set(window)) <= 3 and 'repeat' not in flags:
        flags.add('cycle')
        cycle = ', '.join(f'"{clip(a, 40)}"' for a in sorted(set(window)))
        lines.append(f'You are cycling between the same few actions ({cycle}) without progress. '
                     'Stop and change strategy.')
    invalid_recent = sum(1 for h in history[-6:] if h.get('valid') is False)
    if invalid_recent >= 3:
        flags.add('many_invalid')
        lines.append(f'{invalid_recent} of your last 6 actions were rejected. Copy action strings '
                     'exactly, character for character.')
    left = max_actions - len(history)
    if left <= 15:
        flags.add('budget')
        lines.append(f'Only {left} actions remain in the budget.')
    return lines, flags


def majority(items):
    if not items:
        return None, 0
    value, count = Counter(items).most_common(1)[0]
    return value, count
