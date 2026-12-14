"""Pinned English-only NLI signal for training caption commentary rewards."""

from collections import Counter
import hashlib
import json
import re
from pathlib import Path


MODEL_ID = "cross-encoder/nli-deberta-v3-base"
MODEL_REVISION = "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"
ARTIFACT_SHA256 = {
    "added_tokens.json": "a4b6bfe668f2b3cf6f0cd535e98a0663d2d0d4a4a15f13075ad3597d33985a23",
    "config.json": "897e756eb59d3183adb505952e7910e7cbc7750a43f3b3747a96b688d2b02a47",
    "model.safetensors": "d8148c6d49e0a7925134294c56326c71fe0ab1dc390e37355e00c7efbb488afa",
    "special_tokens_map.json": "ed7c099c988dbb414b18a6980d20cb57b91b7cd119f6f6941eb364b0e892e712",
    "spm.model": "c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd",
    "tokenizer.json": "5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964",
    "tokenizer_config.json": "f3eecd07c370ef0bf7dd3780d3cd68cf9c8b00c267e21a208ddcd8f82bfec1a6",
}
CONFIDENCE = 0.80
MAX_CHARACTERS = 4096
MAX_TOKENS = 512
BATCH_SIZE = 16
FUNCTION_WORDS = frozenset(
    "the a an to of in on at by as is are was were has have had do does did be been being "
    "we he she it they them this that those these and or but for from with not no his her their "
    "him its our some all one after before during then until can will would could into inside".split()
)
WORD = re.compile(r"[^\W_]+", re.UNICODE)
NEGATORS = frozenset(("not", "never", "no", "neither", "without"))
NUMBER_WORDS = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split()
)
OPPOSITE_PREDICATES = (
    (
        {"accept", "accepted", "allow", "allowed", "approve", "approved", "permit", "permitted"},
        {"bar", "barred", "deny", "denied", "forbid", "forbade", "prohibit", "prohibited",
         "reject", "rejected"},
    ),
    ({"open", "opened"}, {"close", "closed", "shut"}),
)
CONTRACT = {
    "premise": "Candidate English text for this meaning from emitted commentary records.",
    "full_hypothesis": "One frozen English reference meaning.",
    "optional_core_hypothesis": "A weaker English proposition frozen with the reference.",
    "labels_in_precedence": ["changed", "faithful", "partial", "omitted"],
    "score": "softmax over pinned NLI labels",
    "threshold": CONFIDENCE,
    "reverse_probe": "For a grounded forward contradiction only, reverse the full premise and hypothesis.",
    "changed": (
        "Full bidirectional contradiction meets threshold. The clause also exhibits the same "
        "content in changed order, an explicit negation flip in the same content frame, a number "
        "or noninitial capitalized name substitution in the same frame, or an opposite predicate "
        "with the same surrounding content (allowing one different content word per side)."
    ),
    "faithful": "Full entailment meets threshold.",
    "partial": "Core entailment meets threshold when full entailment is absent; no full contradiction.",
    "omitted": "No required meaning established, including empty or over-limit candidate.",
    "content_tokens": "Unicode alphanumeric words, case-folded; exclude function words and words under 3 characters.",
    "excluded_function_words": sorted(FUNCTION_WORDS),
    "negators": sorted(NEGATORS),
    "opposite_predicate_groups": [[sorted(side) for side in pair] for pair in OPPOSITE_PREDICATES],
    "number_words": sorted(NUMBER_WORDS),
    "maximum_characters_per_input": MAX_CHARACTERS,
    "maximum_pair_tokens": MAX_TOKENS,
    "over_limit": "Do not truncate. Award no commentary credit for an unscored full hypothesis.",
}
CONTRACT_SHA256 = hashlib.sha256(
    json.dumps(CONTRACT, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()


def content_words(tokens):
    return [token for token in tokens if len(token) >= 3 and token not in FUNCTION_WORDS]


def frame_word(word):
    """Align simple verb inflections when removing explicit English negation."""
    if len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]
    return word


def same_frame_substitution(reference_words, candidate_words):
    if len(reference_words) != len(candidate_words):
        return False
    substitutions = [
        (index, original, replacement)
        for index, (original, replacement) in enumerate(zip(reference_words, candidate_words))
        if original.casefold() != replacement.casefold()
    ]
    if len(substitutions) != 1:
        return False
    index, original, replacement = substitutions[0]
    if all(word.isdecimal() or word.casefold() in NUMBER_WORDS for word in (original, replacement)):
        return True
    return index > 0 and original.istitle() and replacement.istitle()


def has_opposite_predicate(reference_content, candidate_content):
    for first, second in OPPOSITE_PREDICATES:
        for original, replacement in ((first, second), (second, first)):
            if not original.intersection(reference_content) or not replacement.intersection(candidate_content):
                continue
            reference_frame = set(reference_content) - original
            candidate_frame = set(candidate_content) - replacement
            if (
                reference_frame & candidate_frame
                and len(reference_frame - candidate_frame) <= 1
                and len(candidate_frame - reference_frame) <= 1
            ):
                return True
    return False


def grounded_change(reference, candidate):
    reference_words, candidate_words = (WORD.findall(text) for text in (reference, candidate))
    if same_frame_substitution(reference_words, candidate_words):
        return True
    reference_tokens, candidate_tokens = (
        WORD.findall(text.casefold().replace("n't", " not").replace("cannot", "can not"))
        for text in (reference, candidate)
    )
    reference_content = content_words(reference_tokens)
    candidate_content = content_words(candidate_tokens)
    if reference_content != candidate_content and Counter(reference_content) == Counter(candidate_content):
        return True
    if NEGATORS.intersection(reference_tokens) != NEGATORS.intersection(candidate_tokens):
        normalize_frame = lambda words: [frame_word(word) for word in words if word not in NEGATORS]
        if normalize_frame(reference_content) == normalize_frame(candidate_content):
            return True
    return has_opposite_predicate(reference_content, candidate_content)


def classify_meaning(reference, candidate, full, core, reverse=None):
    """Map ordered (contradiction, entailment) probabilities to a training label."""
    if full is None:
        return "omitted"
    contradiction, entailment = full
    if contradiction >= CONFIDENCE:
        if reverse is not None and reverse[0] >= CONFIDENCE and grounded_change(reference, candidate):
            return "changed"
        return "omitted"
    if entailment >= CONFIDENCE:
        return "faithful"
    if core is not None and core[1] >= CONFIDENCE:
        return "partial"
    return "omitted"


def verify_local_model(directory):
    path = Path(directory)
    for name, expected in ARTIFACT_SHA256.items():
        with (path / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Commentary model artifact digest mismatch: {name}")
    return path


class CommentaryScorer:
    """Classify frozen reference meanings against the corresponding caption text."""

    def __init__(self, model_directory):
        path = verify_local_model(model_directory)
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True
        ).eval()
        labels = {label.casefold(): column for column, label in self.model.config.id2label.items()}
        self.columns = (labels["contradiction"], labels["entailment"])

    def _infer(self, pairs):
        """Return probability pairs in order, leaving over-limit pairs unscored."""
        probabilities = [None] * len(pairs)
        for offset in range(0, len(pairs), BATCH_SIZE):
            batch = pairs[offset:offset + BATCH_SIZE]
            encoded = self.tokenizer(
                [premise for premise, _ in batch],
                [hypothesis for _, hypothesis in batch],
                truncation=False,
                verbose=False,
            )
            selected = [
                index for index, tokens in enumerate(encoded["input_ids"])
                if len(tokens) <= MAX_TOKENS
            ]
            if not selected:
                continue
            padded = self.tokenizer.pad(
                [{key: value[index] for key, value in encoded.items()} for index in selected],
                return_tensors="pt",
            )
            with self.torch.inference_mode():
                scores = self.model(**padded).logits.softmax(dim=1)
            for index, score in zip(selected, scores.tolist(), strict=True):
                probabilities[offset + index] = tuple(score[column] for column in self.columns)
        return probabilities

    def score_streaming(self, pairs):
        return self.score(pairs, report_unknown=True)

    def score(self, pairs, *, report_unknown=False):
        """Score (reference, candidate, optional_core) tuples. Return one label per tuple."""
        items = []
        requests = []
        for reference, candidate, *optional_core in pairs:
            if (
                len(optional_core) > 1
                or not isinstance(reference, str)
                or not reference.strip()
                or len(reference) > MAX_CHARACTERS
                or not isinstance(candidate, str)
            ):
                raise ValueError("Expected one nonempty bounded English reference and a text candidate")
            core = optional_core[0] if optional_core else None
            if core is not None and (
                not isinstance(core, str) or not core.strip() or len(core) > MAX_CHARACTERS
            ):
                raise ValueError("An optional core must be one nonempty bounded English proposition")
            full_index = core_index = None
            if candidate.strip() and len(candidate) <= MAX_CHARACTERS:
                full_index = len(requests)
                requests.append((candidate, reference))
                if core is not None:
                    core_index = len(requests)
                    requests.append((candidate, core))
            items.append((reference, candidate, full_index, core_index))

        probabilities = self._infer(requests)
        reverse_indices = [
            index
            for index, (reference, candidate, full, _) in enumerate(items)
            if full is not None
            and probabilities[full] is not None
            and probabilities[full][0] >= CONFIDENCE
            and grounded_change(reference, candidate)
        ]
        reverse_pairs = [(items[i][0], items[i][1]) for i in reverse_indices]
        reverse_scores = dict(zip(reverse_indices, self._infer(reverse_pairs), strict=True))
        return [
            "unknown" if (
                report_unknown and candidate.strip()
                and (full is None or probabilities[full] is None)
            ) else classify_meaning(
                reference,
                candidate,
                probabilities[full] if full is not None else None,
                probabilities[core] if core is not None else None,
                reverse_scores.get(index),
            )
            for index, (reference, candidate, full, core) in enumerate(items)
        ]
