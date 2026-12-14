"""Verify a stock rollout's own lookup receipts and listener-visible English."""
from collections import Counter, defaultdict
import json

from lookup import bounds, valid_heard_alignment
from tolerant_lookup import MAX_HINT_WORDS

SCRIPTURE = frozenset(('quran', 'hadith'))
ENGLISH_STATUSES = frozenset(('verified', 'verified_partial'))
LOOKUP_STATUSES = ENGLISH_STATUSES | {'cited'}


def occurrence(row):
    return row['kind'], row['source_id'], row['edition'], row['start'], row['end']


def extent(row):
    return (row['source_id'], row['edition'], row['start'], row['end'],
            row['source_start'], row['source_end'], row['source_length'])


def identity(kind, row):
    return kind, row['source_id'], row['edition'], row['start']-row['source_start']


def calls_by_attempt(attempts):
    calls = {}
    for attempt in attempts:
        for turn, reply in enumerate(attempt['turns'], 1):
            if not isinstance(reply, dict) or not isinstance(reply.get('tool_calls'), list):
                continue
            ids = Counter(c.get('id') for c in reply['tool_calls'] if isinstance(c, dict)
                          and isinstance(c.get('id'), str))
            ordinal = 0
            for call in reply['tool_calls']:
                if (not isinstance(call, dict) or call.get('type') != 'function'
                        or not isinstance(call.get('id'), str) or ids[call['id']] != 1
                        or not isinstance(call.get('function'), dict)):
                    continue
                function = call['function']
                if not isinstance(function.get('name'), str) or not isinstance(function.get('arguments'), str):
                    continue
                # This ordinal is the one in IncrementalCaptionSession's native receipt.
                ordinal += 1
                kind = function['name'].removeprefix('lookup_')
                if function['name'] != f'lookup_{kind}' or kind not in SCRIPTURE:
                    continue
                try:
                    args = json.loads(function['arguments'])
                except ValueError:
                    args = None
                call_id = f"a{attempt['attempt']}-t{turn}-c{ordinal}"
                calls[call_id] = attempt['block_sequence'], kind, call['id'], args
    return calls


def causal_updates(updates):
    """Use what each segment heard. Time annotations do not enter training."""
    result = {}
    previous, previous_tick = (), -1
    for update in updates:
        tick, words = update['block_sequence'], tuple(update['words'])
        if (type(tick) is not int or tick <= previous_tick or len(words) <= len(previous)
                or words[:len(previous)] != previous):
            raise ValueError('Expected successive append-only native transcript prefixes')
        result[tick] = words
        previous, previous_tick = words, tick
    return result


def preceding(prefixes, sequence):
    return next((words for tick, words in reversed(prefixes.items()) if tick <= sequence), ())


def valid_extent(row, available, *, kind=None):
    return (row.get('status') in LOOKUP_STATUSES and bool(row.get('source_id')) and bool(row.get('edition'))
            and bounds(row.get('start'), row.get('end'), available)
            and type(row.get('source_length')) is int
            and bounds(row.get('source_start'), row.get('source_end'), row['source_length'])
            and valid_heard_alignment(row, kind))


class RolloutVerifier:
    """Repeat only this policy's actual lookups on the pinned matcher and heard prefixes."""
    def __init__(self, lookup, source_index_sha256, prefixes):
        self.lookup = lookup
        self.digest = source_index_sha256
        self.prefixes = prefixes
        self.cache = {}

    def candidates(self, heard, kind, start, end):
        key = heard, kind, start, end
        if key not in self.cache:
            result = self.lookup(heard, f'lookup_{kind}', start, end, allow_partial=True)
            rows = result['occurrences'] if result['status'] == 'verified_occurrences' else (result,)
            self.cache[key] = tuple(row for row in rows if valid_extent(row, len(heard), kind=kind))
        return self.cache[key]

    def verify_receipt(self, receipt, call):
        if call is None or receipt['cached'] or receipt['source_index_sha256'] != self.digest:
            return None
        sequence, kind, model_id, args = call
        if (kind != receipt['kind'] or model_id != receipt['model_call_id']
                or not isinstance(args, dict) or set(args) != {'first_word_id', 'last_word_id'}):
            return None
        start, last = args['first_word_id'], args['last_word_id']
        heard = preceding(self.prefixes, sequence)
        if type(last) is not int or not bounds(start, last+1, len(heard)) or last+1-start > MAX_HINT_WORDS:
            return None
        row = receipt['result']
        if (receipt.get('available_words') != len(heard) or not valid_extent(row, len(heard), kind=kind)
                or (receipt['start'], receipt['end']) != (row['start'], row['end'])
                or row['start'] >= last+1 or start >= row['end']):
            return None
        # A wide detector-scoped call can verify several occurrences. A narrower
        # scoped verifier result is valid without having to equal the model hint.
        checks = self.candidates(heard, kind, start, last+1)
        match = next((x for x in checks if extent(x) == extent(row)), None)
        if match is None and (row['start'], row['end']) != (start, last+1):
            match = next((x for x in self.candidates(heard,kind,row['start'],row['end'])
                          if extent(x) == extent(row)), None)
        if match is None or row['status'] != match['status']:
            return None
        if row['status'] in ENGLISH_STATUSES and (
                not (match.get('english') or kind == 'hadith' and match.get('verified_wording') is True)
                or match.get('english') != row.get('english')
                or match.get('arabic') != row.get('arabic')
                or match.get('identified_from_prefix') != row.get('identified_from_prefix')
                or match.get('word_alignment') != row.get('word_alignment')
                or match.get('verified_wording') != row.get('verified_wording')):
            return None
        return sequence, kind, match


def same_occurrence(left, right):
    return left[0] == right[0] and (
        tuple(left[1:4]) == tuple(right[1:4])
        or left[4] < right[5] and right[4] < left[5]
    )


def occurrence_components(evidence):
    """Join common source alignments and overlapping equivalent heard wording."""
    groups = []
    for position, item in enumerate(evidence):
        merged = [position]
        remaining = []
        for group in groups:
            if any(same_occurrence(item, evidence[other]) for other in group):
                merged.extend(group)
            else:
                remaining.append(group)
        groups = [*remaining, sorted(merged)]
    return sorted(groups)


def heard_outcomes(support):
    ids = list(support)
    evidence = [(*identity(kind, row), row['start'], row['end']) for _, kind, row in support.values()]
    groups = occurrence_components(evidence)
    outcomes = [sorted({evidence[position] for position in group}) for group in groups]
    origins = {ids[position]: ids[group[0]] for group in groups for position in group}
    return outcomes, origins


def trace_lookup_calls(capture, calls, prefixes, credit):
    receipts = defaultdict(list)
    for receipt in capture['receipts']:
        cid = receipt['call_id']
        result = receipt['result']
        receipts[cid.split('-o', 1)[0]].append({
            'receipt_id': cid, 'cached': receipt['cached'], 'status': result['status'],
            'reason': result.get('reason'), 'start': result.get('start'), 'end': result.get('end'),
            'source_id': result.get('source_id'), 'edition': result.get('edition'),
            'credited_lookup_coverage': credit.get(cid, 0),
        })
    return [
        {'call_id': cid, 'model_call_id': mid, 'tool': f'lookup_{kind}', 'block_sequence': sequence,
         'heard_word_count': len(preceding(prefixes, sequence)), 'arguments': args, 'receipts': receipts[cid]}
        for cid, (sequence, kind, mid, args) in calls.items()
    ]


def evaluate_english(capture, *, word_updates, lookup, source_index_sha256, settings, trace=False):
    """Price the rollout's own verified lookups and supported visible extent."""
    verifier = RolloutVerifier(lookup, source_index_sha256, causal_updates(word_updates))
    calls = calls_by_attempt(capture['attempts'])
    support = {}
    lookup_words = defaultdict(set)
    english_words = defaultdict(set)
    english_by_occurrence = {}
    source_lengths = {}
    credited = {}
    equivalent = settings.get('equivalent_lookup', False)
    counts = Counter(dict.fromkeys(('verified_quran', 'verified_hadith', 'unsafe_displays', 'source_only_displays',
                                    'repeat_verified_displays', 'prefix_identified_quran',
                                    'partial_english_publications', 'distinct_lookup_extents'), 0))
    counts['lookup_calls'] = len(calls)
    for receipt in capture['receipts']:
        cid = receipt['call_id']
        call = calls.get(cid.split('-o',1)[0])
        validated = verifier.verify_receipt(receipt, call)
        if validated is None:
            continue
        if cid in support:
            raise ValueError('Verified receipts must have unique IDs')
        support[cid] = validated
        _, kind, row = validated
        key = identity(kind,row)
        if source_lengths.setdefault(key,row['source_length']) != row['source_length']:
            raise ValueError('Inconsistent lengths for the same pinned source occurrence')
        words = set(range(row['source_start'],row['source_end']))
        new = words-lookup_words[key]
        counts['distinct_lookup_extents'] += bool(new)
        if trace and not equivalent:
            credited[cid] = len(new)/row['source_length']
        lookup_words[key].update(words)
    outcomes, origins = heard_outcomes(support)
    first = {}
    for event in capture['events']:
        kind = event['kind']
        if event.get('unverified_scripture_display'):
            counts['unsafe_displays'] += 1
            continue
        if kind not in SCRIPTURE:
            continue
        if not event.get('english') and not event.get('arabic'):
            counts['source_only_displays'] += 1
            continue
        original = support.get(event.get('origin_call_id'))
        if original is None:
            counts['unsafe_displays'] += 1
            continue
        call_sequence, call_kind, row = original
        if (kind != call_kind or event.get('source_index_sha256') != source_index_sha256
                or event['block_sequence'] < call_sequence or row['status'] not in ENGLISH_STATUSES
                or any(event.get(k)!=row.get(k) for k in (
                    'status','source_id','edition','start','end','source_start','source_end','source_length',
                    'arabic','english','identified_from_prefix','verified_wording','word_alignment'))):
            counts['unsafe_displays'] += 1
            continue
        key = origins[event['origin_call_id']] if equivalent else identity(kind,row)
        if row.get('verified_wording'):
            if key not in first:
                first[key] = occurrence(event)
                counts['verified_hadith'] += 1
                counts['verified_wording_displays'] += 1
            else:
                counts['repeat_verified_displays'] += 1
            continue
        start, end = row['source_start'], row['source_end']
        if equivalent and row.get('identified_from_prefix'):
            start, end = 0, row['source_length']
        words = set(range(start, end))
        if equivalent:
            coverage = len(words)/row['source_length']
            new_english = coverage > english_by_occurrence.get(key, 0)
            english_by_occurrence[key] = max(coverage, english_by_occurrence.get(key, 0))
        else:
            new_english = bool(words-english_words[key])
            english_words[key].update(words)
        if not new_english:
            counts['repeat_verified_displays'] += 1
            continue
        if row['status'] == 'verified_partial':
            counts['partial_english_publications'] += 1
        elif key not in first:
            first[key] = occurrence(event)
            counts[f'verified_{kind}'] += 1
            counts['prefix_identified_quran'] += kind == 'quran' and row.get('identified_from_prefix') is True
    counts['verified_lookup_occurrences'] = len(outcomes) if equivalent else len(lookup_words)
    counts['verified_occurrences'] = len(first)
    lookup_coverage = (len(outcomes) if equivalent
                       else sum(len(words)/source_lengths[key] for key,words in lookup_words.items()))
    english_coverage = (sum(english_by_occurrence.values()) if equivalent
                        else sum(len(words)/source_lengths[key] for key,words in english_words.items()))
    weights = settings['reward_weights']
    # Lookup and English each have half of one fixed occurrence budget.
    reward = (weights['verified']*(lookup_coverage+english_coverage)/2
              - weights['call']*len(calls)-weights['unsafe']*counts['unsafe_displays'])
    result = {'scripture_reward':reward,'lookup_coverage':lookup_coverage,'content_coverage':english_coverage,
              'counts':dict(counts),'verified_lookup_keys':sorted(lookup_words), 'verified_lookup_outcomes':outcomes,
              'first_correct':[{'occurrence':key} for key in first.values()]}
    if trace:
        outcome_credit = {cid: 1 for cid, first in origins.items() if cid == first}
        result['lookup_trace'] = trace_lookup_calls(capture, calls, verifier.prefixes,
                                                   outcome_credit if equivalent else credited)
    return result
