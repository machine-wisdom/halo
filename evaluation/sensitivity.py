"""Recompute passage coverage and span breadth from final active records. No inference."""
import json
import sys
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[1]
index = {row['episode_id']: row for row in map(json.loads, (root / 'private/score-inputs/evaluator-index.jsonl').read_text().splitlines())}
panel = {key for key, row in index.items() if not row['replay_view_only'] and row['independent_complete_reference']
         and not row['quote_targets'] and row['commentary_targets']}
assert len(panel) == 375
groups = {'All': panel}
for source in sorted({index[k]['source'] for k in panel}):
    groups[source] = {k for k in panel if index[k]['source'] == source}
audit = json.loads((Path(sys.argv[1]) if len(sys.argv) > 1 else root / 'data-release/private/overlap.json').read_text())
for name, label in [('consumed','Exclude consumed-window matches'), ('full_pool','Exclude full-pool matches')]:
    ids = audit[name]['flagged_eval_ids']
    assert set(ids) <= index.keys()
    groups[label] = panel.difference(ids)

def breadth(path):
    trace = json.loads(path.read_bytes())['trace']
    words = {word['id'] for word in trace['input_words']}
    assert words == set(range(len(words))) and words
    active = {}
    for event in trace['events']:
        for old in event['replaces']:
            active.pop(old, None)
        if event['kind'] == 'commentary' and event['status'] == 'translated' and event['english'].strip():
            assert 0 <= event['start'] < event['end'] <= len(words)
            active[event['record_id']] = range(event['start'], event['end'])
    return len(set().union(*active.values())) / len(words)

runs = {}
tokens = {'prompt_tokens': 0, 'completion_tokens': 0, 'requests': 0}
for seed in range(20261208, 20261211):
    scores = json.loads((root / f'evaluation/demo-scores/overlap-{seed}.json').read_bytes())['overlap']['episodes']
    assert panel == scores.keys()
    stats = json.loads((root / f'evaluation/demo-scores/meaning-{seed}.json').read_bytes())['reports']
    for arm in ('stock','trained'):
        for name in tokens:
            tokens[name] += stats[arm]['groups']['clean_all']['calls_and_events'][name]
        runs[seed,arm] = {k: breadth(root / f'private/demo-captures/{seed}/{arm}/traces/{k}.json') for k in panel}
        assert all(bool(v) == scores[k][arm]['has_text'] for k,v in runs[seed,arm].items())

print('# How much of each passage did the captions span?')
print('\nPost hoc checks on the original three paired runs. Each cell shows stock → Naql-9B. A span is the union of recognized word positions assigned to surviving nonempty English commentary captions after replacements. The 80% check requires at least four fifths of the input positions in a passage. A model can claim a span without translating it faithfully.\n')
print('| Subset | Passages | Any caption | At least 80% spanned | All words spanned |')
print('|---|---:|---:|---:|---:|')
for label,ids in groups.items():
    cells = []
    for threshold in (0,0.8,1):
        def percent(arm):
            return mean(float(v > 0 and v >= threshold) for (_,a), r in runs.items() if a == arm for key,v in r.items() if key in ids)*100
        cells.append(' → '.join(f'{percent(a):.2f}%' for a in ('stock','trained')))
    print('|',label,'|',len(ids),'|',' | '.join(cells),'|')
print('\nThe two exclusion rows drop full transcript matches and passages sharing 12 consecutive normalized words with the indicated training set. This conservative filter can remove common phrases and cannot identify every paraphrase. The three executions use one checkpoint and the same passages. Counts below show the 80% threshold by seed.\n')
for (seed,arm), rows in runs.items():
    print(f'- {seed} {arm} covered at least 80% of the words in {sum(x >= .8 for x in rows.values())} of 375 passages.')
print(f"\nAcross both arms and three executions on the broader 419 scored passages, the service reported {tokens['requests']:,} requests, {tokens['prompt_tokens']:,} prompt tokens and {tokens['completion_tokens']:,} completion tokens.")
