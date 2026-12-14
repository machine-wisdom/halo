import json
import sys
from pathlib import Path
from unittest.mock import patch

import os
import argparse

import live
from citations.prepare import DISPLAY_ARABIC, DISPLAY_ENGLISH, QURAN_DISPLAY_WITHHELD
from eval import without_passages
from index_sources import tanzil_verses


cli = argparse.ArgumentParser(description='Exercise held and verified lookups after --prepare-only.')
cli.add_argument('--public', type=Path, default=Path(os.getenv('NAQL_CACHE',Path.home()/'.cache/naql-halo/v1'))/'sources')
cli.add_argument('--full', type=Path, help='Optional full historical SQLite index')
args = cli.parse_args()
public, full = args.public, args.full
verses = dict(tanzil_verses(public / 'hafs.txt'))
verse = '112:1'
plain = verses[verse].split()
archived = verses['37:181'].split()


def timed_row(episode, words):
    return {
        'episode_id': episode, 'recognizer': live.NANO[0], 'revision': live.NANO[1], 'rate': live.RATE,
        'block_ms': live.BLOCK_MS, 'overlap_ms': live.OVERLAP_MS, 'composite': False,
        'blocks': [
            {'sequence': 0, 'arrival_ms': 10, 'start_ms': 0, 'end_ms': 10, 'speech_boundary': True,
             'end_of_stream': False, 'local_decode_ms': 0, 'words': words},
            {'sequence': 1, 'arrival_ms': 10, 'start_ms': 10, 'end_ms': 10, 'speech_boundary': False,
             'end_of_stream': True, 'local_decode_ms': 0, 'words': []},
        ],
    }


def indexed_words(words):
    return ['مرحبا', *words, 'شكرا']


def tool(call_id, name, first, last, **kwargs):
    return {'id': call_id, 'type': 'function', 'function': {
        'name': name, 'arguments': json.dumps({'first_word_id': first, 'last_word_id': last, **kwargs}),
    }}


def fake_server(expected_mode, replies):
    def respond(payload):
        model = payload['model']
        if isinstance(payload['tool_choice'], dict):
            calls = [tool('parser_preflight', 'lookup_quran', 0, 3)]
        else:
            messages = payload['messages']
            count = len(messages[1]['content'].split('Listener captions:', 1)[0].splitlines()) - 1
            if len(messages) == 2:
                calls = [tool('initial_lookup', 'lookup_quran', 1, count - 2)]
            elif len(messages) == 4:
                result = json.loads(messages[-1]['content'])
                replies.append(result)
                if count == len(plain) + 2 and expected_mode == 'public':
                    assert result['status'] == 'held' and result['reason'] == QURAN_DISPLAY_WITHHELD, result
                    assert result['source_id'] == verse and (result['start'], result['end']) == (1, count - 1)
                    assert not {'arabic', 'english', 'match_arabic'} & result.keys(), result
                else:
                    assert result['status'] == 'verified' and result['arabic'] and result['english'], result
                    if count == len(archived) + 2:
                        assert (result['source_id'], result['arabic'], result['english']) == (
                            '37:181', DISPLAY_ARABIC, DISPLAY_ENGLISH,
                        )
                calls = [
                    tool('cached_relookup', 'lookup_quran', 1, count - 2),
                    tool('blocked_commentary', 'emit_commentary', 1, count - 2, text='Forbidden overlap'),
                    tool('allowed_commentary', 'emit_commentary', count - 1, count - 1, text='Thank you.'),
                ]
            else:
                calls = []
        choice = {'finish_reason': 'tool_calls' if calls else 'stop',
                  'message': {'tool_calls': calls, 'content': None if calls else 'WAIT'}}
        return {'model': model, 'choices': [choice]}

    return respond


public_index, public_mode = live.open_replay_index(public)
assert public_mode == 'public_guarded'
partial = ' '.join(verses['2:255'].split()[:10])
receipt = public_index.lookup(partial, 'lookup_quran', 0, 10, allow_partial=True)
assert receipt['status'] == 'cited' and receipt['source_id'] == '2:255' and 'english' not in receipt, receipt

for source, mode, sections, count in (
    (public, 'public', {'missing-a': plain, 'missing-b': plain, 'archived': archived}, 2),
    (public, 'public', {'archived': archived}, 0),
    (full, 'historical', {'missing-a': plain, 'archived': archived}, 0),
):
    if source is None:
        continue
    replies = []
    sections = {episode: timed_row(episode, indexed_words(words)) for episode, words in sections.items()}
    with patch.object(live, 'transport', return_value=fake_server(mode, replies)):
        # Reuse the pinned public index across independent runs to verify the count resets.
        if source == public:
            original = live.open_replay_index
            with patch.object(live, 'open_replay_index', return_value=(public_index, public_mode)):
                events, metadata = live.generate(sections, source, 'http://localhost:8000', 'mock', 7, 2)
        else:
            events, metadata = live.generate(sections, source, 'http://localhost:8000', 'mock', 7, 2)
    assert set(events) == set(sections) and len(replies) == len(sections)
    assert metadata['quran_display_withheld_count'] == count, metadata
    assert without_passages({**metadata, 'passages': []})['quran_display_withheld_count'] == count
    for episode, emitted in events.items():
        assert any(event.get('english') == 'Thank you.' for event in emitted), emitted
        assert not any(event.get('english') == 'Forbidden overlap' for event in emitted), emitted
        scripture = [event for event in emitted if event['kind'] == 'quran']
        assert scripture, emitted
        if mode == 'public' and episode.startswith('missing-'):
            assert all(event['status'] == 'held' and 'english' not in event and 'arabic' not in event
                       for event in scripture), scripture
        else:
            assert all(event['status'] == 'verified' and event['english'] for event in scripture), scripture
    print(f'{mode}: {len(sections)} completed passages, {count} withheld results, '
          'no commentary over scripture, compact JSON count retained')
