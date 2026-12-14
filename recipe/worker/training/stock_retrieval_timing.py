"""Policy segment clock and stock scripture reward on listener-visible events."""
from math import isfinite

from quran_fuzzy import configure_confidence
from quran_prefix_display import EXACT_QURAN_DISPLAY_POLICY, QURAN_DISPLAY_POLICY
from training.stock_english_reward import SCRIPTURE, evaluate_english, occurrence

WEIGHTS = frozenset(('verified', 'call', 'unsafe'))


def positive(value, name, *, integer=False):
    if (type(value) not in ((int,) if integer else (int, float)) or value <= 0 or not isfinite(value)):
        raise ValueError(f'{name} must be finite and positive')
    return value


def experiment_settings(document):
    window = positive(document['sweep_window_segments'], 'sweep_window_segments', integer=True)
    stride = positive(document['sweep_stride_segments'], 'sweep_stride_segments', integer=True)
    wait = positive(document['policy_max_wait_segments'], 'policy_max_wait_segments', integer=True)
    for key, value in (('window_segments', window), ('stride_segments', stride)):
        if key in document and document[key] != value:
            raise ValueError('Conflicting declared sweep clock settings')
    values = document['reward_weights']
    if set(values) != WEIGHTS:
        raise ValueError('The stock scalar weights must be explicit before rollouts')
    weights = {key: positive(values[key], key) for key in WEIGHTS}
    if {'latency_weight', 'latency_horizon_seconds'} & document.keys():
        raise ValueError('Timing settings do not belong in the stock training reward')
    if not weights['call'] < weights['verified'] < weights['unsafe']:
        raise ValueError('Call and verified weights must be subordinate to unsafe displays')
    equivalent = document.get('equivalent_lookup', False)
    if type(equivalent) is not bool:
        raise ValueError('Equivalent lookup must be explicitly enabled or disabled')
    if document.get('quran_display_policy', QURAN_DISPLAY_POLICY) not in (EXACT_QURAN_DISPLAY_POLICY, QURAN_DISPLAY_POLICY):
        raise ValueError('Unknown Qur’an display policy')
    if 'quran_fuzzy' in document:
        configure_confidence(document['quran_fuzzy'])
    return {'sweep_window_segments': window, 'sweep_stride_segments': stride, 'policy_max_wait_segments': wait,
            'reward_weights': weights, 'equivalent_lookup': equivalent}



class PolicyClock:
    """An older pending span keeps its original segment as its end advances."""
    def __init__(self, max_wait_segments):
        self.max_wait_segments = positive(max_wait_segments, 'policy_max_wait_segments', integer=True)
        self.last_segment = -1
        self.pending = {}
        self.resolved = set()
        self.expirations = []

    def advance(self, segment, hints):
        if type(segment) is not int or segment != self.last_segment + 1:
            raise ValueError('Policy inference must advance each actual segment in order')
        self.last_segment = segment
        self.observe(hints)

    def observe(self, hints):
        if self.last_segment < 0:
            raise ValueError('A pending span must first be observed on an incoming segment')
        for hint in hints:
            key = hint['kind'], hint['start']
            if hint['kind'] not in SCRIPTURE or key in self.resolved:
                continue
            previous = self.pending.get(key)
            if previous:
                previous['end'] = max(previous['end'], hint['end'])
            else:
                self.pending[key] = {'kind': hint['kind'], 'start': hint['start'], 'end': hint['end'],
                                     'opened_segment': self.last_segment}

    def close_segment(self, displays):
        verified = {(item['kind'], item['start']) for item in displays if item['kind'] in SCRIPTURE
                    and item['status'] == 'verified'}
        self.resolved.update(verified)
        for key in verified:
            self.pending.pop(key, None)
        expired = [key for key, item in self.pending.items()
                   if self.last_segment + 1 - item['opened_segment'] >= self.max_wait_segments]
        current = []
        for key in expired:
            item = self.pending.pop(key)
            self.resolved.add(key)
            current.append({**item, 'expired_segment': self.last_segment, 'disposition': 'safe_hold'})
        self.expirations.extend(current)
        return current


def evaluate_scripture(capture, *, word_updates, lookup, source_index_sha256, settings, trace=False):
    return evaluate_english(capture, word_updates=word_updates, lookup=lookup,
                            source_index_sha256=source_index_sha256, settings=settings, trace=trace)
