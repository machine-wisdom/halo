"""Use the production incremental session in Halo's sampled episode loop."""

from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from time import monotonic

from halo.environments.environment_base import AsyncEnvironmentBase
from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_SLICES_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome
from halo.environments.registry import register_environment
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

from full_source_index import open_full_index
from incremental_caption import IncrementalCaptionSession, MAX_TURNS, PROMPT, action_tools
from quotation_caption_session import ReviewSession
from training.caption_episode_v3 import positive_quote
from training.commentary_scorer import CommentaryScorer
from training.streaming_reward import grade_streaming, project_references
from training.streaming_inputs import timed_episode
from training.serving_episode_clock import ServingEpisodeClock


ENVIRONMENT_TYPE = "besmellm_caption_incremental"
CAPTURE_KEY = "caption_session_capture"
PRIVATE_EPISODE = "_incremental_caption_episode"
PRIVATE_SESSION = "_incremental_caption_session"
PRIVATE_REFERENCES = "_incremental_caption_references"
SAMPLED_KEY = "caption_sampled_audit"
METRICS_KEY = "caption_streaming_metrics"
VERIFIED_LOOKUP_OUTCOMES_KEY = "caption_verified_lookup_outcomes"
METRIC_PREFIX = "episode/caption_streaming/"


class TimedCaptionRollout:
    """Drive recorded words on the same serial decode and caption clock as DAR replay."""

    def __init__(self, index, updates, end, clock, *, decode_schedule=None, quotation_config=None):
        self.updates = iter(updates)
        self.end = end
        self.clock = clock
        self.origin = clock()
        self.offset_ms = 0
        self.decode_schedule = decode_schedule
        self.next_block = 0
        self.sampled_answers = []
        self.session = (ReviewSession(index, config=quotation_config, arm="tools", clock_ms=self.now_ms)
                        if quotation_config is not None else IncrementalCaptionSession(index, clock_ms=self.now_ms))

    def now_ms(self):
        return round((self.clock() - self.origin) * 1000 + self.offset_ms, 6)

    def advance(self):
        update = next(self.updates, None)
        sequence, available = self.end if update is None else update[:2]
        stamp = self.now_ms()
        ready = max(available, stamp)
        if self.decode_schedule is not None:
            # The audio producer keeps releasing blocks while the worker is busy.
            # Charge queued decodes after the previous policy opportunity settles,
            # including blocks that add no word IDs.
            ready = stamp
            for arrival, elapsed in self.decode_schedule[self.next_block:sequence + 1]:
                ready = round(max(ready, arrival) + elapsed, 6)
            self.next_block = sequence + 1
        self.offset_ms += ready - stamp
        if update is None:
            self.session.finish(block_sequence=sequence)
        else:
            self.session.advance(update[2], block_sequence=sequence)


class CaptionIncrementalEnvironment(AsyncEnvironmentBase):
    system_prompt = PROMPT
    DEFAULT_MAX_TURNS = 256

    def __init__(self, source_path, source_sha256, scorer_dir, *, clock=monotonic,
                 audit_sampled_actions=False, serving_calibration=None, quotation_config=None,
                 stock_experiment=None, **kwargs):
        if kwargs.get("carry_reasoning"):
            raise ValueError("The incremental caption policy uses reasoning off")
        self.index = open_full_index(Path(source_path), source_sha256)
        self.commentary_scorer = CommentaryScorer(scorer_dir)
        self.clock = clock
        self.audit_sampled_actions = audit_sampled_actions
        self.serving_calibration = serving_calibration
        self.quotation_config = quotation_config
        self.stock_experiment = stock_experiment
        super().__init__(**kwargs)

    def get_tools_schema(self):
        return action_tools()

    def _reset_single(self, prompt, context=None):
        episode, updates, end = timed_episode((context or {}).get("record"), prompt)
        if self.stock_experiment is not None:
            from training.stock_runtime import meaning_episode

            episode = meaning_episode(episode)
        if episode.get("split") not in ("training", "validation") or episode.get("source") not in ("DAR", "SAT", "dar", "sat", "ali_jumaa"):
            raise ValueError("Caption training requires an assigned source and split")
        if episode.get("source_index_sha256") != self.index.digest or any(
            quote.get("source_index_sha256") != self.index.digest
            for quote in episode.get("quotes", ()) if positive_quote(quote)
        ):
            raise ValueError("Episode source index digest does not match the loaded index")
        segments = len(episode["sweep_segments"]) if self.stock_experiment else len(updates)
        if segments * MAX_TURNS > self.max_turns:
            raise ValueError("Halo max_turns must allow four turns per word snapshot")
        refs = project_references(episode, updates[-1][2])
        clock = (
            ServingEpisodeClock(self.serving_calibration, wall=self.clock)
            if self.serving_calibration is not None else self.clock
        )
        if self.stock_experiment is None:
            rollout = TimedCaptionRollout(self.index, updates, end, clock, decode_schedule=episode.get("decode_schedule"),
                                         quotation_config=self.quotation_config)
        else:
            from training.stock_runtime import stock_driver

            driver = stock_driver(episode, self.index, self.quotation_config, self.stock_experiment)
            rollout = StockNativeRollout(driver, clock)
        rollout.advance()
        trajectory = self._init_trajectory(rollout.session.request())
        trajectory.info.update({
            PRIVATE_EPISODE: episode,
            PRIVATE_SESSION: rollout,
            PRIVATE_REFERENCES: refs,
            EPISODE_SLICES_KEY: {"caption_source": episode["source"], "caption_split": episode["split"]},
        })
        return trajectory

    def _step_single(self, trajectory, action, context=None):
        rollout = trajectory.info[PRIVATE_SESSION]
        session = rollout.session
        context = context or {}
        assistant = trajectory.last_assistant_message()
        start = len(session.messages)
        cut = context.get("finish_reason") in ENGINE_CUT_FINISH_REASONS
        response = {"content": None if cut else action}
        if not cut and context.get("tool_calls") is not None:
            response["tool_calls"] = context["tool_calls"]
        serving_clock = rollout.clock if isinstance(rollout.clock, ServingEpisodeClock) else None
        if self.stock_experiment is None and serving_clock is not None:
            serving_clock.receive(assistant)
        if self.audit_sampled_actions:
            rollout.sampled_answers.append({
                "received_at_ms": rollout.now_ms(), "effective_action": response,
                "sampled_content": action, "sampled_tool_calls": context.get("tool_calls"),
                "finish_reason": context.get("finish_reason"),
            })
        if self.stock_experiment is not None:
            outcome = rollout.accept(response, assistant)
        else:
            with serving_clock.local_work() if serving_clock is not None else nullcontext():
                outcome = session.accept(response)
        # Reuse Halo's captured token metadata, but only expose the structurally
        # valid assistant message and corresponding tool observations.
        model_view = session.messages[start]
        assistant.content = model_view["content"]
        assistant.tool_calls = deepcopy(model_view.get("tool_calls"))
        assistant.empty = not assistant.tool_calls and outcome in ("empty", "malformed")
        if not session.active:
            rollout.advance()
        done = session.closed
        messages = session.messages if done else session.request()
        for row in messages[start + 1:]:
            trajectory.add_message(Message.from_dict(row))
        if done:
            trajectory.info[COMPLETED_KEY] = True
        return StepOutcome(trajectory, 0.0, done, False, {})

    def _grade_episode(self, trajectory, context=None):
        rollout = trajectory.info[PRIVATE_SESSION]
        session = rollout.session
        if session.active:
            session.accept(None, transport_error=True)
        capture = rollout.driver.capture() if self.stock_experiment is not None else session.capture()
        trajectory.info[CAPTURE_KEY] = capture
        episode = trajectory.info[PRIVATE_EPISODE]
        if self.audit_sampled_actions:
            trajectory.info[SAMPLED_KEY] = {"episode_id": episode["id"], "answers": rollout.sampled_answers}
        if self._cut_short(trajectory):
            trajectory.info[METRICS_KEY] = {"infra_failure": 1}
            return self._invalid_grade(trajectory, "caption rollout interrupted by infrastructure")
        if self.stock_experiment is None:
            grade = grade_streaming(
                episode, trajectory.info[PRIVATE_REFERENCES], capture, session.words,
                self.commentary_scorer.score_streaming,
            )
        else:
            from training.stock_runtime import grade_stock

            grade = grade_stock(rollout.driver, trajectory.info[PRIVATE_REFERENCES], self.commentary_scorer.score_streaming)
            trajectory.info[METRICS_KEY] = {**grade["scripture"]["counts"], "reward": grade["reward"],
                                          **grade["meaning_components"]}
            trajectory.info[VERIFIED_LOOKUP_OUTCOMES_KEY] = grade["scripture"]["verified_lookup_outcomes"]
            return EpisodeGrade(grade["normalized"])
        trajectory.info[METRICS_KEY] = grade
        return EpisodeGrade(grade["normalized"])

    def rollout_metrics(self, trajectory):
        return {
            **super().rollout_metrics(trajectory),
            **{f"{METRIC_PREFIX}{key}": float(value) for key, value in trajectory.info.get(METRICS_KEY, {}).items()},
        }


class StockNativeRollout:
    """Adapt Halo's per-response serving work to the reviewed stock driver."""

    def __init__(self, driver, clock):
        self.driver, self.clock = driver, clock
        self.session = driver.session
        self.sampled_answers = []
        self.request_start = clock()

    def now_ms(self):
        return self.driver.replay_clock_ms()

    def advance(self):
        self.driver.advance()
        self.request_start = self.clock()

    def accept(self, response, assistant):
        if isinstance(self.clock, ServingEpisodeClock):
            self.clock.receive(assistant)
        duration = max(0, (self.clock() - self.request_start) * 1000)
        outcome = self.driver.accept(response, duration_ms=duration)
        self.request_start = self.clock()
        return outcome


def build_environment(config):
    return CaptionIncrementalEnvironment(**config)


register_environment(ENVIRONMENT_TYPE, build_environment)
