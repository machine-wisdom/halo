"""Cross-check final commentary with a metric separate from training."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from compare import ARMS, SEEDS, load_panel


def caption(path, key):
    trace = json.loads((path / 'traces' / f'{key}.json').read_bytes())['trace']
    active = {}
    for row in trace['events']:
        for prior in row['replaces']:
            active.pop(prior, None)
        if row['kind'] == 'commentary' and row['status'] == 'translated':
            active[row['record_id']] = row
    return ' '.join(row['english'].strip() for row in sorted(active.values(), key=lambda row: row['start'])).strip(), ' '.join(trace['input_words'])


def references(index):
    refs = {key: row for key, row in load_panel(index).items() if not row['replay_view_only']
            and row['independent_complete_reference'] and not row['quote_targets'] and row['commentary_targets']}
    if len(refs) != 375:
        raise ValueError('Unexpected commentary inventory')
    return refs


def packet(refs, captures, out):
    # Pick examples by ID alone. The reviewer sees no IDs, scores or model labels.
    packets, labels = [], []
    for group in sorted({row['source'] for row in refs.values()}):
        keys = [key for key, row in refs.items() if row['source'] == group]
        for i, key in enumerate(sorted(keys, key=lambda k: sha256(k.encode()).digest())[:12]):
            seed = SEEDS[i % 3]
            arms = list(ARMS)
            if sha256(('order' + key).encode()).digest()[0] % 2:
                arms.reverse()
            (a, src), (b, src2) = [caption(captures/seed/arm, key) for arm in arms]
            if src != src2:
                raise ValueError('Unpaired inputs')
            case = len(packets) + 1
            packets.append(dict(case=case, arabic=src, A=a, B=b))
            labels.append(dict(case=case, seed=seed, episode=key, A=arms[0], B=arms[1]))
    for name, rows in [('blind', packets), ('key', labels)]:
        (out / (name+'.jsonl')).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))


def report(refs, captures, seeds):
    from sacrebleu.metrics import CHRF
    metric = CHRF()
    print('## English commentary coverage and reference overlap\n')
    print('All 375 scored commentary-only passages with complete independent references. '
          'Mean sentence chrF2 compares final English commentary to the full reference on a 0–100 scale. '
          'Missing text scores zero. The last column conditions on both systems providing text, a different subset per seed. '
          'Text overlap can miss valid paraphrases and does not establish correctness.\n')
    print('| Seed | With text, stock → checkpoint | Mean chrF2, stock → checkpoint | Both produced text | Mean chrF2 on those pairs |')
    print('| --- | ---: | ---: | ---: | ---: |')
    for seed in seeds:
        both, scores = [], []
        count = Counter()
        for key, row in refs.items():
            reference = ' '.join(t['reference'].strip() for t in row['commentary_targets'])
            texts = [caption(captures/seed/arm, key)[0] for arm in ARMS]
            count.update(i for i, t in enumerate(texts) if t)
            values = [metric.sentence_score(t,[reference]).score if t else 0 for t in texts]
            scores.append(values)
            if all(texts):
                both.append(values)
        def paired(values):
            return ' → '.join(f'{mean(items):.2f}' for items in zip(*values)) or '—'
        print(f'| {seed} | {count[0]} → {count[1]} | {paired(scores)} | {len(both)} | {paired(both)} |')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('index', type=Path)
    cli.add_argument('captures', type=Path)
    cli.add_argument('--blind-packet', type=Path)
    cli.add_argument('--greedy-only', action='store_true')
    args = cli.parse_args()
    refs = references(args.index)
    if args.blind_packet:
        packet(refs, args.captures, args.blind_packet)
    report(refs, args.captures, ['readback'] if args.greedy_only else SEEDS)
