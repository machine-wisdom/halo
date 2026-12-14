"""Drive stock GRPO policy on the same native session and clock used for scoring."""
from math import isfinite
from statistics import mean
from time import perf_counter_ns

from quran_prefix_display import QuranDisplayMixin, publisher_verse
from quran_detector import lookup_regions
from quotation_caption_session import QuranDisplayReviewSession, ReviewSession, review_system_prompt
from tolerant_lookup import formula_only, words
from training.stock_retrieval_timing import PolicyClock, SCRIPTURE, evaluate_scripture, experiment_settings
from training.streaming_reward import grade_meanings, metrics, project_references


STOCK_EXPLORATION = (
    "On the first and each later incoming audio segment, independently consider whether the heard words "
    "support lookup_quran or lookup_hadith. Use the lookup tool when there is enough evidence to identify "
    "the quotation, with the exact inclusive word IDs that have arrived. Use both tools when separate "
    "heard spans warrant them. "
    "For unsupported wording, leave it open safely or WAIT. "
    "Keep releasing supported commentary on disjoint words. Never emit a guessed scripture translation."
)


def exploratory_prompt():
    return review_system_prompt('tools')+'\n\n'+STOCK_EXPLORATION


def stock_meaning_references(episode, words):
    """Only checked commentary and by-meaning targets enter the meaning scorer."""
    return project_references({**episode, 'quotes': [row for row in episode.get('quotes', ())
                                if row['kind'] == 'hadith_by_meaning'], 'addition_checks': []}, words)


class WholeVerseProposalSession(ReviewSession):
    """Counterfactual renderer for the separately evaluated whole-verse proposal."""

    def _lookup(self, heard, name, start, end, **options):
        result = super()._lookup(heard, name, start, end, **options)
        return publisher_verse(self.index,result) if name == 'lookup_quran' else result


class EquivalentMatchSession(ReviewSession):
    def _lookup(self, heard, name, start, end, **options):
        result = self.index.lookup_equivalent(' '.join(heard), name, start, end, **options)
        if name != 'lookup_quran':
            return result
        if (self.quran_detector and end is not None and result['status'] != 'malformed'
                and result.get('reason') != 'formula_only'):
            result = lookup_regions(self.quran_detector, self.index, heard, start, end, result, **options)
        if result['status'] == 'verified_occurrences':
            rows = [row for row in result['occurrences']
                    if not formula_only(words(' '.join(heard[row['start']:row['end']])))]
            result = ({**result, 'occurrences': rows} if rows
                      else {'status': 'held', 'reason': 'formula_only'})
        return publisher_verse(self.index, result)


class StockEpisodeDriver:
    """Expose an inference opportunity on every supplied original-clock segment."""

    def _session_type(self, equivalent, compare_whole_verse_proposal):
        if equivalent:
            return EquivalentMatchSession
        if compare_whole_verse_proposal:
            return WholeVerseProposalSession
        return ReviewSession

    def __init__(self, episode, index, quotation_config, experiment, *, detector=None, use_detector=True,
                 compare_whole_verse_proposal=False, scripture_display=None):
        settings = experiment_settings(experiment)
        self.episode = episode
        self.now = 0
        self._processing_start_ns = None
        self.policy = PolicyClock(settings['policy_max_wait_segments'])
        self.settings = settings
        session = self._session_type(settings['equivalent_lookup'], compare_whole_verse_proposal)
        display_options = {} if scripture_display is None else {'scripture_display': scripture_display}
        self.session = session(index, config=quotation_config, arm='tools', clock_ms=self.replay_clock_ms,
                               quran_detector=detector, use_quran_detector=use_detector, **display_options)
        self.session.messages[0]['content'] = experiment['system_prompt']
        self.segments = iter(episode['sweep_segments'])
        self.updates = {r['block_sequence']: r for r in episode['word_updates']}
        self.last_available_word_id = -1
        self._new_events_from = 0
        self._saw_end = False

    def replay_clock_ms(self):
        if self._processing_start_ns is not None:
            return self.now + (perf_counter_ns() - self._processing_start_ns) / 1_000_000
        return self.now

    def advance(self):
        if self.session.active:
            raise RuntimeError('Settle outstanding tool responses before the next segment')
        if self._saw_end:
            return False
        segment = next(self.segments, None)
        if segment is None:
            self._saw_end = True
            self.now = max(self.now, self.episode['input_end_at_ms'])
            self._processing_start_ns = perf_counter_ns()
            try:
                self.session.finish(block_sequence=self.episode['end_block_sequence'])
            finally:
                self.now = self.replay_clock_ms()
                self._processing_start_ns = None
            return False
        self.now = max(self.now, segment['available_at_ms'])
        sequence = segment['sequence']
        segment_index = self.policy.last_segment+1
        state = self.updates.get(sequence)
        words = state['words'] if state else self.session.words
        if segment['word_end'] != len(words):
            raise ValueError('Policy segment and available Nano words disagree')
        self.session.advance(words, block_sequence=sequence, allow_empty=True)
        self.policy.advance(segment_index, self.session.marks)
        self.last_available_word_id = len(words)-1
        self.session.messages[-1]['content'] += (
            f"\nAudio segment {segment_index}. Last available word ID "
            f"{self.last_available_word_id}. You may act on these heard words now."
        )
        if self.policy.expirations:
            released = self.policy.expirations[-1]['expired_segment']
            if released == segment_index-1:
                self.session.messages[-1]['content'] += (
                    '\nThe previous segment reached the wait limit for an unsupported span. Leave it '
                    'held unless newly heard evidence supports it and continue eligible commentary.'
                )
        self._new_events_from = len(self.session.timed_events)
        return True

    def request(self):
        return self.session.request()

    def accept(self, response, *, duration_ms, transport_error=False):
        if type(duration_ms) not in (int,float) or not isfinite(duration_ms) or duration_ms < 0:
            raise ValueError('A policy response needs measured finite elapsed time')
        self.now += duration_ms
        before = len(self.session.receipts)
        self._processing_start_ns = perf_counter_ns()
        try:
            result = self.session.accept(response, transport_error=transport_error)
        finally:
            self.now = self.replay_clock_ms()
            self._processing_start_ns = None
        pending = [r for r in self.session.receipts[before:]
                   if r['kind'] in SCRIPTURE and r['result']['status'] in ('held', 'unresolved', 'cited')
                   and type(r.get('hint_start')) is int and type(r.get('hint_end')) is int]
        self.policy.observe({'kind':r['kind'],'start':r['hint_start'],'end':r['hint_end']} for r in pending)
        if not self.session.active:
            display = self.session.timed_events[self._new_events_from:]
            self.policy.close_segment(display)
        return result

    def capture(self):
        captured = self.session.capture()
        captured['policy_clock'] = {'requested_segments': self.policy.last_segment+1,
                                    'max_wait_segments': self.policy.max_wait_segments,
                                    'expired_spans': self.policy.expirations}
        return captured

    def score(self, projected_meanings, score_pairs, *, trace=False):
        capture = self.capture()
        scripture = evaluate_scripture(capture, word_updates=self.episode['word_updates'],
                                       lookup=self.session._lookup, source_index_sha256=self.session.index.digest,
                                       settings=self.settings, trace=trace)
        # Legacy scripture labels, omissions, malformed outcomes and quote-alias
        # comparisons cannot enter this scalar through the commentary scorer.
        refs = {'commentary': projected_meanings['commentary'],
                'quotes': [r for r in projected_meanings['quotes'] if r['kind'] == 'hadith_by_meaning']}
        counts = metrics()
        meanings, _ = grade_meanings(refs,capture['events'],score_pairs,counts)
        components = {kind: mean(scores) if scores else 0 for kind,scores in meanings.items()}
        return {'reward':scripture['scripture_reward']+sum(components.values()),
                'scripture':scripture,'meaning_components':components,
                'meaning_metrics':{k:v for k,v in counts.items() if k.startswith(('commentary_','hadith_by_meaning_'))},
                'policy_clock':capture['policy_clock']}


class EquivalentQuranDisplaySession(QuranDisplayMixin, EquivalentMatchSession):
    """Keep equivalent lookup enabled for reviewed display, including Hadith."""


class StockDisplayEpisodeDriver(StockEpisodeDriver):
    """Replay stock replies with the serving display policy and its evidence."""

    def _session_type(self, equivalent, compare_whole_verse_proposal):
        return EquivalentQuranDisplaySession if equivalent else QuranDisplayReviewSession
