"""PTE speaking drill state machine, local sentence/topic banks, and timing cues.

Practice-only fluency partner for TrackMate Voice (Gemini 4 Live).
NEVER states or implies a PTE score, band, or pass/fail judgement — scored
mocks live in the practice portal.
"""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

log = logging.getLogger('trackmate-voice.pte')

VALID_DRILLS = ('repeat_sentence', 'read_aloud', 'describe_image')

NO_SCORING_RULE = (
    'NEVER state, estimate, or imply a PTE score, band, numeric rating, or pass/fail judgement. '
    'Give descriptive, encouraging feedback only in 2 to 3 short sentences.'
)

PORTAL_DISCLAIMER = (
    'Mention once that this is practice only and scored mocks live in your practice portal.'
)

# Curated local bank of everyday academic & workplace sentences (strictly 8-14 words each),
# grouped into 3 tiers so difficulty ramps gently across rounds within a session.
REPEAT_SENTENCE_BANK: dict[int, tuple[str, ...]] = {
    1: (
        'The campus library closes early on Friday afternoons.',
        'Please submit your project report before Tuesday morning.',
        'Walking after dinner improves both sleep and focus.',
        'The new train reduces our commute by fifteen minutes.',
        'Students must bring identification to the examination hall.',
        'Our team reviews customer feedback every Monday morning.',
        'Clear charts make financial trends easier to understand.',
        'The museum offers free guided tours every Sunday.',
    ),
    2: (
        'Coastal cities are investing heavily in public transport to cut congestion.',
        'Before signing any contract, finance carefully checks all project delivery milestones.',
        'Short breaks during study sessions significantly improve long-term memory and focus.',
        'The annual conference brings together engineers and educators from twelve countries.',
        'Remote workers use clear agendas to keep virtual meetings short and productive.',
        'Modern weather forecasts are much more accurate thanks to satellite imaging.',
        'Local farmers adapted to low rainfall by planting drought-tolerant crops.',
        'Clear documentation helps new engineers contribute safely during their first week.',
    ),
    3: (
        'Although installation costs remain high, solar panels typically pay for themselves within six years.',
        'The university committee recommended expanding scholarship funding for part-time students in healthcare fields.',
        'Careful preparation before an interview lowers nervousness and leads to clearer structured answers.',
        'Urban planners increasingly design shaded walkways to encourage cycling in warm tropical climates.',
        'Small improvements in warehouse tracking can prevent costly delays across global supply chains.',
        'Participants in the nutrition study recorded their daily meals and exercise every evening.',
        'Despite tight budget limits, the hospital completed its emergency ward renovation before schedule.',
        'Effective leaders listen carefully to opposing views before finalizing major changes to policy.',
    ),
}

# Classic PTE Describe Image topics (bar chart, line graph, pie chart, process, table, photo).
DESCRIBE_IMAGE_BANK: tuple[dict[str, str], ...] = (
    {
        'id': 'commute_bar',
        'kind': 'bar chart',
        'prompt': (
            'A bar chart comparing how residents in a city commute to work across four modes: '
            'public train at 45 percent, bus at 25 percent, private car at 20 percent, and cycling or walking at 10 percent.'
        ),
    },
    {
        'id': 'renewables_line',
        'kind': 'line graph',
        'prompt': (
            'A line graph showing renewable electricity generation from 2015 to 2025, where solar rises sharply '
            'from 5 percent to 32 percent, wind grows steadily from 12 percent to 24 percent, and coal declines from 55 percent to 22 percent.'
        ),
    },
    {
        'id': 'coffee_process',
        'kind': 'process diagram',
        'prompt': (
            'A five-step process diagram showing how coffee goes from farm to cup: harvesting ripe cherries, '
            'drying the beans in the sun, roasting at high heat, grinding to size, and brewing with hot water.'
        ),
    },
    {
        'id': 'household_pie',
        'kind': 'pie chart',
        'prompt': (
            'A pie chart breaking down average monthly household spending: housing at 38 percent, food at 22 percent, '
            'transport at 15 percent, utilities and internet at 10 percent, healthcare at 8 percent, and leisure at 7 percent.'
        ),
    },
    {
        'id': 'library_photo',
        'kind': 'photograph',
        'prompt': (
            'A photograph of a bright modern university library with floor-to-ceiling windows, students studying '
            'in small groups around wooden tables in the foreground, and tall bookshelves stretching across the background.'
        ),
    },
    {
        'id': 'sleep_table',
        'kind': 'comparison table',
        'prompt': (
            'A table comparing average nightly sleep hours across four age groups: teenagers averaging 7.2 hours, '
            'adults in their twenties at 6.8 hours, adults in their forties at 6.5 hours, and retirees averaging 7.6 hours.'
        ),
    },
    {
        'id': 'recycling_process',
        'kind': 'process diagram',
        'prompt': (
            'A four-stage plastic recycling diagram: curbside collection, sorting by plastic type at a facility, '
            'shredding and washing into clean pellets, and moulding those pellets into new bottles and packaging.'
        ),
    },
    {
        'id': 'ecommerce_line',
        'kind': 'line graph',
        'prompt': (
            'A line graph tracking online retail share of total shopping from 2018 to 2026: electronics climbing '
            'from 35 percent to 62 percent, clothing rising from 20 percent to 41 percent, and groceries growing from 6 percent to 19 percent.'
        ),
    },
)

# Regex patterns to detect forbidden PTE score / band / pass-fail judgements in feedback.
_SCORE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r'\b(?:pte\s+)?score\s*(?:is|of|around|about|:)?\s*\d+', re.IGNORECASE),
    re.compile(r'\b\d{1,2}\s*(?:out of|/)\s*(?:90|100|10|9)\b', re.IGNORECASE),
    re.compile(r'\bband\s*(?:score\s*)?\d(?:\.\d)?\b', re.IGNORECASE),
    re.compile(r'\b(?:you\s+)?(?:passed|failed|pass/fail|failing\s+score|passing\s+score)\b', re.IGNORECASE),
    re.compile(r'\b(?:65|79|50)\+(?=$|\s|[.,!?;])'),
)


def contains_score_language(text: str) -> bool:
    """Return True if text appears to state or imply a PTE score, band, or pass/fail judgement."""
    if not text:
        return False
    return any(p.search(text) for p in _SCORE_PATTERNS)


_DIGIT_WORDS: dict[str, str] = {
    '0': 'zero',
    '1': 'one',
    '2': 'two',
    '3': 'three',
    '4': 'four',
    '5': 'five',
    '6': 'six',
    '7': 'seven',
    '8': 'eight',
    '9': 'nine',
    '10': 'ten',
    '11': 'eleven',
    '12': 'twelve',
    '13': 'thirteen',
    '14': 'fourteen',
    '15': 'fifteen',
    '16': 'sixteen',
    '17': 'seventeen',
    '18': 'eighteen',
    '19': 'nineteen',
    '20': 'twenty',
    '30': 'thirty',
    '40': 'forty',
    '50': 'fifty',
    '60': 'sixty',
    '70': 'seventy',
    '80': 'eighty',
    '90': 'ninety',
    '100': 'hundred',
}


def _norm_words(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9'\s]", ' ', (text or '').lower())
    out: list[str] = []
    for raw in cleaned.split():
        tok = raw.strip("'")
        if not tok:
            continue
        out.append(_DIGIT_WORDS.get(tok, tok))
    return out


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def _phonetic_skeleton(word: str) -> str:
    """Fold English voicing/digraph confusions into a coarse consonant skeleton."""
    w = re.sub(r'[^a-z]', '', (word or '').lower())
    w = w.replace('tion', 'xn').replace('sion', 'xn')
    w = w.replace('ph', 'f').replace('ck', 'k').replace('ch', 'x').replace('sh', 'x')
    w = re.sub(r'c(?=[eiy])', 's', w)
    w = re.sub(r'g(?=[eiy])', 'j', w)
    w = w.replace('c', 'k').replace('q', 'k').replace('z', 's')
    w = w.translate(str.maketrans('bdgv', 'ptkf'))
    cons = re.sub(r'[aeiouy]', '', w)
    return re.sub(r'(.)\1+', r'\1', cons)


def are_phonetically_close(expected: str, heard: str) -> bool:
    """Deterministic phonetic-closeness test for single-word acoustic near-misses.

    Designed to catch room-distance consonant/voicing confusions (e.g. coastal/postal,
    coastal/costal, congestion/condition, cut/gut) while strictly rejecting real word
    substitutions (milestones/contracts, campus/closest, before/by, coastal/coordinates).
    """
    a = re.sub(r'[^a-z]', '', (expected or '').lower())
    b = re.sub(r'[^a-z]', '', (heard or '').lower())
    if not a or not b or a == b:
        return False
    max_len = max(len(a), len(b))
    if abs(len(a) - len(b)) > max(2, max_len // 3):
        return False

    char_dist = _levenshtein(a, b)
    char_sim = difflib.SequenceMatcher(None, a, b).ratio()
    skel_a = _phonetic_skeleton(a)
    skel_b = _phonetic_skeleton(b)
    skel_dist = _levenshtein(skel_a, skel_b)
    skel_sim = difflib.SequenceMatcher(None, skel_a, skel_b).ratio() if (skel_a or skel_b) else 0.0

    if max_len <= 4:
        return (char_dist == 1) or (skel_a == skel_b and len(skel_a) >= 2)
    return (char_sim >= 0.65) and (skel_dist <= 1 or skel_sim >= 0.70)


def reconcile_repeat_diff(
    target: str,
    moonshine_heard: str,
    gemini_heard: str = '',
) -> dict[str, Any]:
    """Deterministically reconcile local Moonshine ASR (authoritative) with Gemini's spoken_text.

    Guardrail:
    - Missing, extra, reordered words, and non-phonetically-close substitutions are ALWAYS
      confirmed errors (Moonshine stays authoritative; Gemini's context-conditioned caption
      cannot erase them).
    - A single-word substitution is softened to a clarity tip ONLY when BOTH:
      (a) Moonshine's word is phonetically close to the target word, AND
      (b) Gemini's spoken_text matched the exact target word at that target position.
    - Clarity tips returned to Gemini are capped at 1 (the first) so feedback stays short.
    - exact_match stays False unless BOTH confirmed errors and all clarity tips are empty.
    """
    target_words = _norm_words(target)
    moon_words = _norm_words(moonshine_heard)
    gem_words = _norm_words(gemini_heard)

    # Exact target indices that Gemini's spoken_text matched cleanly
    gemini_matched_indices: set[int] = set()
    if gem_words:
        gem_matcher = difflib.SequenceMatcher(a=target_words, b=gem_words)
        for tag, i1, i2, _j1, _j2 in gem_matcher.get_opcodes():
            if tag == 'equal':
                gemini_matched_indices.update(range(i1, i2))

    matcher = difflib.SequenceMatcher(a=target_words, b=moon_words)
    missing: list[str] = []
    extra: list[str] = []
    substitutions: list[dict[str, str]] = []
    all_clarity_tips: list[dict[str, str]] = []
    matched = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'equal':
            matched += i2 - i1
        elif tag == 'delete':
            missing.extend(target_words[i1:i2])
        elif tag == 'insert':
            extra.extend(moon_words[j1:j2])
        elif tag == 'replace':
            t_chunk = target_words[i1:i2]
            h_chunk = moon_words[j1:j2]
            # Narrow clarity-tip exception: single-word substitution only
            if (
                len(t_chunk) == 1
                and len(h_chunk) == 1
                and i1 in gemini_matched_indices
                and are_phonetically_close(t_chunk[0], h_chunk[0])
            ):
                all_clarity_tips.append(
                    {
                        'word': t_chunk[0],
                        'note': f"'{t_chunk[0]}' came through a bit unclear at this distance",
                    }
                )
                continue

            pair_n = min(len(t_chunk), len(h_chunk))
            for k in range(pair_n):
                substitutions.append({'expected': t_chunk[k], 'heard': h_chunk[k]})
            if len(t_chunk) > pair_n:
                missing.extend(t_chunk[pair_n:])
            if len(h_chunk) > pair_n:
                extra.extend(h_chunk[pair_n:])

    # Detect reordered words cleanly (words present in both missing and extra)
    missing_set = set(missing)
    reordered = sorted(missing_set.intersection(extra))

    has_confirmed_errors = bool(missing or extra or substitutions)
    has_clarity_tips = bool(all_clarity_tips)
    exact_match = bool(target_words) and not has_confirmed_errors and not has_clarity_tips
    capped_tips = all_clarity_tips[:1]

    return {
        'ok': True,
        'source': 'dual_ear_reconciled',
        'target': target,
        'moonshine_heard': moonshine_heard,
        'gemini_heard': gemini_heard,
        'heard': moonshine_heard,
        'exact_match': exact_match,
        'matched_words': matched,
        'total_words': len(target_words),
        'confirmed_errors': {
            'missing_words': missing,
            'extra_words': extra,
            'substitutions': substitutions,
            'reordered_words': reordered,
        },
        'missing_words': missing,
        'extra_words': extra,
        'substitutions': substitutions,
        'clarity_tips': capped_tips,
        'total_clarity_tips': len(all_clarity_tips),
    }


def compute_repeat_diff(target: str, heard: str, source: str = 'live_transcript') -> dict[str, Any]:
    """Compute exact deterministic word-level diff between target and heard Repeat Sentence."""
    target_words = _norm_words(target)
    heard_words = _norm_words(heard)
    matcher = difflib.SequenceMatcher(a=target_words, b=heard_words)

    missing: list[str] = []
    extra: list[str] = []
    substitutions: list[dict[str, str]] = []
    matched = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'equal':
            matched += i2 - i1
        elif tag == 'delete':
            missing.extend(target_words[i1:i2])
        elif tag == 'insert':
            extra.extend(heard_words[j1:j2])
        elif tag == 'replace':
            t_chunk = target_words[i1:i2]
            h_chunk = heard_words[j1:j2]
            pair_n = min(len(t_chunk), len(h_chunk))
            for k in range(pair_n):
                substitutions.append({'expected': t_chunk[k], 'heard': h_chunk[k]})
            if len(t_chunk) > pair_n:
                missing.extend(t_chunk[pair_n:])
            if len(h_chunk) > pair_n:
                extra.extend(h_chunk[pair_n:])

    exact_match = bool(target_words) and target_words == heard_words
    return {
        'ok': True,
        'source': source,
        'target': target,
        'heard': heard,
        'exact_match': exact_match,
        'matched_words': matched,
        'total_words': len(target_words),
        'missing_words': missing,
        'extra_words': extra,
        'substitutions': substitutions,
    }


def normalize_drill_name(raw: str) -> str:
    """Map spoken drill aliases to canonical drill id, or '' if unspecified."""
    cleaned = re.sub(r'[^a-z\s]', ' ', (raw or '').lower())
    cleaned = ' '.join(cleaned.split())
    if not cleaned or cleaned in ('ask', 'menu', 'choose', 'unspecified', 'none'):
        return ''
    if 'repeat' in cleaned or 'sentence' in cleaned or cleaned in ('default', 'rs'):
        return 'repeat_sentence'
    if 'read' in cleaned or 'aloud' in cleaned or cleaned == 'ra':
        return 'read_aloud'
    if 'describe' in cleaned or 'image' in cleaned or 'chart' in cleaned or 'picture' in cleaned or cleaned == 'di':
        return 'describe_image'
    return ''


def normalize_difficulty(raw: str) -> str:
    """Map spoken difficulty cues to 'easy' | 'medium' | 'hard' | 'harder' | ''."""
    cleaned = re.sub(r'[^a-z0-9\s]', ' ', (raw or '').lower())
    cleaned = ' '.join(cleaned.split())
    if not cleaned or cleaned in ('auto', 'same', 'keep', 'none'):
        return ''
    if any(
        tok in cleaned
        for tok in ('easy', 'easier', 'short', 'too long', 'simpler', 'simple', 'lower', 'down', 'tier 1')
    ) or cleaned == '1':
        return 'easy'
    if any(tok in cleaned for tok in ('harder', 'longer', 'step up', 'more challenging', 'increase')) or cleaned == 'up':
        return 'harder'
    if any(tok in cleaned for tok in ('medium', 'moderate', 'normal', 'mid', 'tier 2')) or cleaned == '2':
        return 'medium'
    if any(tok in cleaned for tok in ('hard', 'difficult', 'tier 3')) or cleaned == '3':
        return 'hard'
    return ''


@dataclass(frozen=True)
class DescribeTimingConfig:
    prep_sec: float = 25.0
    speak_sec: float = 40.0


class PteDrillManager:
    """Session-scoped PTE speaking drill state machine and Describe Image timer."""

    def __init__(
        self,
        timing: DescribeTimingConfig | None = None,
        on_cue: Callable[[str], Awaitable[None]] | None = None,
        wait_for_speech_done: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self.timing = timing or DescribeTimingConfig()
        self._on_cue = on_cue
        self._wait_for_speech_done = wait_for_speech_done

        self.active: bool = False
        self.drill_type: str | None = None
        self.round_num: int = 0
        self.current_tier: int = 1
        self.locked_tier: int | None = None
        self.portal_disclaimer_spoken: bool = False
        self.current_item: dict[str, Any] | None = None
        self.describe_phase: str = 'idle'  # idle | prep | speaking
        self.describe_speak_started_at: float | None = None

        self._used_repeat_ids: set[tuple[int, int]] = set()
        self._used_image_ids: set[str] = set()
        self.history: list[dict[str, Any]] = []
        self._timer_task: asyncio.Task[None] | None = None

    def set_callbacks(
        self,
        on_cue: Callable[[str], Awaitable[None]] | None,
        wait_for_speech_done: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._on_cue = on_cue
        self._wait_for_speech_done = wait_for_speech_done

    @property
    def is_describe_timer_running(self) -> bool:
        return self.active and self.drill_type == 'describe_image' and self.describe_phase in (
            'prep',
            'speaking',
        )

    def _cancel_timer(self) -> None:
        if self._timer_task is not None:
            if not self._timer_task.done():
                self._timer_task.cancel()
            self._timer_task = None
        self.describe_phase = 'idle'
        self.describe_speak_started_at = None

    def _consume_disclaimer_flag(self) -> bool:
        if not self.portal_disclaimer_spoken:
            self.portal_disclaimer_spoken = True
            return True
        return False

    def _resolve_repeat_tier(self, round_num: int, difficulty: str = '') -> int:
        norm = normalize_difficulty(difficulty)
        if norm == 'easy':
            self.locked_tier = 1
            self.current_tier = 1
            return 1
        if norm == 'medium':
            self.locked_tier = 2
            self.current_tier = 2
            return 2
        if norm == 'hard':
            self.locked_tier = 3
            self.current_tier = 3
            return 3
        if norm == 'harder':
            stepped = min(3, self.current_tier + 1)
            self.locked_tier = stepped
            self.current_tier = stepped
            return stepped

        if self.locked_tier is not None:
            self.current_tier = self.locked_tier
            return self.locked_tier

        # Default gentle difficulty ramp: rounds 1-2 -> tier 1, 3-4 -> tier 2, 5+ -> tier 3
        if round_num <= 2:
            tier = 1
        elif round_num <= 4:
            tier = 2
        else:
            tier = 3
        self.current_tier = tier
        return tier

    def _pick_repeat_sentence(self, round_num: int, difficulty: str = '') -> dict[str, Any]:
        tier = self._resolve_repeat_tier(round_num, difficulty=difficulty)

        pool = REPEAT_SENTENCE_BANK[tier]
        for idx, sentence in enumerate(pool):
            key = (tier, idx)
            if key not in self._used_repeat_ids:
                self._used_repeat_ids.add(key)
                return {
                    'tier': tier,
                    'sentence': sentence,
                    'word_count': len(sentence.split()),
                }

        # Wrap cleanly if all sentences in tier were used
        self._used_repeat_ids = {k for k in self._used_repeat_ids if k[0] != tier}
        self._used_repeat_ids.add((tier, 0))
        sentence = pool[0]
        return {
            'tier': tier,
            'sentence': sentence,
            'word_count': len(sentence.split()),
        }

    def _pick_describe_image(self) -> dict[str, str]:
        for item in DESCRIBE_IMAGE_BANK:
            if item['id'] not in self._used_image_ids:
                self._used_image_ids.add(item['id'])
                return dict(item)
        self._used_image_ids.clear()
        first = DESCRIBE_IMAGE_BANK[0]
        self._used_image_ids.add(first['id'])
        return dict(first)

    def _schedule_describe_timer(self, round_num: int) -> None:
        self._cancel_timer()
        self.describe_phase = 'prep'
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._timer_task = loop.create_task(
            self._run_describe_timer(round_num),
            name=f'pte_describe_timer_{round_num}',
        )

    async def _run_describe_timer(self, round_num: int) -> None:
        try:
            if self._wait_for_speech_done is not None:
                await self._wait_for_speech_done()
            if not self.active or self.drill_type != 'describe_image' or self.round_num != round_num:
                return

            log.info('[PTE] Describe Image round %d: %.0fs prep started', round_num, self.timing.prep_sec)
            await asyncio.sleep(self.timing.prep_sec)

            if not self.active or self.drill_type != 'describe_image' or self.round_num != round_num:
                return

            self.describe_phase = 'speaking'
            self.describe_speak_started_at = time.monotonic()
            log.info('[PTE] Describe Image round %d: prep done -> BEGIN (%.0fs speak window)', round_num, self.timing.speak_sec)
            if self._on_cue is not None:
                await self._on_cue(
                    '[PTE_TIMER_CUE] The 25-second preparation time is finished. '
                    'Say only "Begin." clearly in English, then stay completely silent while John speaks for up to 40 seconds.'
                )

            await asyncio.sleep(self.timing.speak_sec)

            if not self.active or self.drill_type != 'describe_image' or self.round_num != round_num:
                return

            self.describe_phase = 'idle'
            log.info('[PTE] Describe Image round %d: %.0fs speaking window ended', round_num, self.timing.speak_sec)
            if self._on_cue is not None:
                await self._on_cue(
                    '[PTE_TIMER_CUE] The 40-second speaking window is up. '
                    'Politely say "Time is up" and give short, descriptive, score-free feedback (2 to 3 sentences) '
                    'on structure (overview, key details, conclusion), fluency, and whether John filled the time. '
                    'Then ask if he wants another Describe Image topic or to stop the drill.'
                )
        except asyncio.CancelledError:
            return

    def start_drill(self, drill: str = '', difficulty: str = '') -> dict[str, Any]:
        """Enter PTE speaking drill mode, either asking which drill or starting one directly."""
        self._cancel_timer()
        self.active = True
        self.current_tier = 1
        self.locked_tier = None
        normalized = normalize_drill_name(drill)
        disclaimer_needed = self._consume_disclaimer_flag()

        if not normalized:
            self.drill_type = None
            self.round_num = 0
            self.current_item = None
            log.info('[PTE] Drill session opened (awaiting drill choice)')
            return {
                'ok': True,
                'active': True,
                'drill_type': None,
                'ask_user_to_choose': True,
                'options': list(VALID_DRILLS),
                'default_drill': 'repeat_sentence',
                'portal_disclaimer_needed': disclaimer_needed,
                'portal_disclaimer': PORTAL_DISCLAIMER if disclaimer_needed else '',
                'no_scoring_rule': NO_SCORING_RULE,
                'instructions': (
                    'Ask John which PTE drill he wants: Repeat Sentence, Read Aloud, or Describe Image '
                    '(and mention that Repeat Sentence is the default if he has no preference). '
                    + (f'{PORTAL_DISCLAIMER} ' if disclaimer_needed else '')
                    + 'Once he chooses (or says default/start), call next_pte_item with that drill.'
                ),
            }

        self.drill_type = normalized
        self.round_num = 0
        return self._build_next_round(disclaimer_needed=disclaimer_needed, difficulty=difficulty)

    def next_item(self, drill: str = '', difficulty: str = '') -> dict[str, Any]:
        """Advance to the next drill round (or switch/default drill or adjust difficulty)."""
        normalized = normalize_drill_name(drill)
        if not self.active:
            return self.start_drill(normalized or 'repeat_sentence', difficulty=difficulty)

        if normalized and normalized != self.drill_type:
            self.drill_type = normalized
            self.round_num = 0
            self.current_tier = 1
            self.locked_tier = None
        elif not self.drill_type:
            self.drill_type = 'repeat_sentence'
            self.round_num = 0

        disclaimer_needed = self._consume_disclaimer_flag()
        return self._build_next_round(disclaimer_needed=disclaimer_needed, difficulty=difficulty)

    def _build_next_round(self, disclaimer_needed: bool, difficulty: str = '') -> dict[str, Any]:
        self._cancel_timer()
        self.round_num += 1
        drill = self.drill_type or 'repeat_sentence'

        if drill == 'repeat_sentence':
            item = self._pick_repeat_sentence(self.round_num, difficulty=difficulty)
            self.current_item = item
            self.history.append(
                {
                    'round': self.round_num,
                    'drill_type': 'repeat_sentence',
                    'item': dict(item),
                }
            )
            log.info(
                '[PTE] Repeat Sentence round %d (tier=%d, locked=%s, words=%d, difficulty=%r)',
                self.round_num,
                item['tier'],
                self.locked_tier,
                item['word_count'],
                difficulty,
            )
            return self._repeat_sentence_payload(
                item=item,
                round_num=self.round_num,
                disclaimer_needed=disclaimer_needed,
                is_retry=False,
            )

        if drill == 'read_aloud':
            self.current_item = {'round': self.round_num}
            self.history.append(
                {
                    'round': self.round_num,
                    'drill_type': 'read_aloud',
                    'item': dict(self.current_item),
                }
            )
            log.info('[PTE] Read Aloud round %d', self.round_num)
            return {
                'ok': True,
                'active': True,
                'drill_type': 'read_aloud',
                'round': self.round_num,
                'portal_disclaimer_needed': disclaimer_needed,
                'portal_disclaimer': PORTAL_DISCLAIMER if disclaimer_needed else '',
                'no_scoring_rule': NO_SCORING_RULE,
                'instructions': (
                    (f'{PORTAL_DISCLAIMER} ' if disclaimer_needed else '')
                    + 'Invite John to read his sentence from the portal or app aloud whenever he is ready, then listen silently until he finishes. '
                    'After he reads it, comment in 2 to 3 short sentences ONLY on clarity, pacing, phrasing, '
                    'and obvious mispronunciations you actually heard — never invent or guess errors you did not clearly hear. '
                    'Then ask if he wants to read another sentence or stop the drill. '
                    + NO_SCORING_RULE
                ),
            }

        # describe_image
        topic = self._pick_describe_image()
        self.current_item = topic
        self.history.append(
            {
                'round': self.round_num,
                'drill_type': 'describe_image',
                'item': dict(topic),
            }
        )
        self._schedule_describe_timer(self.round_num)
        log.info('[PTE] Describe Image round %d (topic=%s)', self.round_num, topic['id'])
        return {
            'ok': True,
            'active': True,
            'drill_type': 'describe_image',
            'round': self.round_num,
            'topic_id': topic['id'],
            'image_kind': topic['kind'],
            'topic': topic['prompt'],
            'prep_seconds': int(self.timing.prep_sec),
            'speak_seconds': int(self.timing.speak_sec),
            'portal_disclaimer_needed': disclaimer_needed,
            'portal_disclaimer': PORTAL_DISCLAIMER if disclaimer_needed else '',
            'no_scoring_rule': NO_SCORING_RULE,
            'instructions': (
                (f'{PORTAL_DISCLAIMER} ' if disclaimer_needed else '')
                + f"Present this Describe Image topic briefly: {topic['prompt']} "
                f"Tell John he has {int(self.timing.prep_sec)} seconds to think and you will stay silent until you say Begin. "
                'Then stay completely silent during preparation until you receive the [PTE_TIMER_CUE] Begin message '
                '(unless John explicitly says stop drill). '
                'Once John finishes speaking (or when [PTE_TIMER_CUE] Time is up arrives), give 2 to 3 short sentences '
                'of descriptive feedback on structure (overview, key details, conclusion), fluency, and whether he filled the 35 to 40 second window. '
                + NO_SCORING_RULE
            ),
        }

    def _repeat_sentence_payload(
        self,
        item: dict[str, Any],
        round_num: int,
        disclaimer_needed: bool,
        is_retry: bool,
    ) -> dict[str, Any]:
        lead = 'Retrying that exact sentence. ' if is_retry else ''
        return {
            'ok': True,
            'active': True,
            'drill_type': 'repeat_sentence',
            'round': round_num,
            'is_retry': is_retry,
            'difficulty_tier': item['tier'],
            'difficulty_locked': self.locked_tier is not None,
            'sentence': item['sentence'],
            'word_count': item['word_count'],
            'portal_disclaimer_needed': disclaimer_needed,
            'portal_disclaimer': PORTAL_DISCLAIMER if disclaimer_needed else '',
            'no_scoring_rule': NO_SCORING_RULE,
            'instructions': (
                (f'{PORTAL_DISCLAIMER} ' if disclaimer_needed else '')
                + lead
                + f"Speak ONLY this exact sentence once at a natural steady pace, then wait patiently and silently until John finishes repeating it (do NOT interrupt mid-sentence): \"{item['sentence']}\". "
                'After John finishes repeating it, ALWAYS call evaluate_repeat_sentence BEFORE giving feedback, and base your 2 to 3 short sentences of feedback strictly on the returned word diff (NEVER say perfect if exact_match is false). '
                'Mention he can say "retry" to try the same sentence again or "next" to move on. '
                + NO_SCORING_RULE
            ),
        }

    def retry_item(self, which: str = 'current') -> dict[str, Any]:
        """Re-serve the current, previous, first, or numbered item without advancing."""
        if not self.active or not self.history:
            return {
                'ok': False,
                'error': 'No active PTE drill item to retry yet. Call start_pte_drill first.',
            }

        key = (which or 'current').strip().lower()
        chosen = self.history[-1]
        if key in ('first', '1', 'round 1'):
            chosen = self.history[0]
        elif key in ('previous', 'prev', 'before', 'last failed', 'earlier'):
            chosen = self.history[-2] if len(self.history) >= 2 else self.history[-1]
        elif key.isdigit():
            idx = int(key) - 1
            if 0 <= idx < len(self.history):
                chosen = self.history[idx]

        drill = chosen['drill_type']
        item = dict(chosen['item'])
        round_num = int(chosen['round'])
        self.drill_type = drill
        self.current_item = item
        self._cancel_timer()

        if drill == 'repeat_sentence':
            log.info('[PTE] Retrying Repeat Sentence round %d (which=%r)', round_num, which)
            return self._repeat_sentence_payload(
                item=item,
                round_num=round_num,
                disclaimer_needed=False,
                is_retry=True,
            )

        if drill == 'read_aloud':
            log.info('[PTE] Retrying Read Aloud round %d (which=%r)', round_num, which)
            return {
                'ok': True,
                'active': True,
                'drill_type': 'read_aloud',
                'round': round_num,
                'is_retry': True,
                'portal_disclaimer_needed': False,
                'portal_disclaimer': '',
                'no_scoring_rule': NO_SCORING_RULE,
                'instructions': (
                    'Let John retry reading his Read Aloud sentence from the portal or app whenever he is ready, '
                    'then listen silently and comment briefly ONLY on clarity, pacing, phrasing, and clear mispronunciations. '
                    + NO_SCORING_RULE
                ),
            }

        # Describe Image retry
        self._schedule_describe_timer(round_num)
        log.info('[PTE] Retrying Describe Image round %d (topic=%s)', round_num, item.get('id'))
        return {
            'ok': True,
            'active': True,
            'drill_type': 'describe_image',
            'round': round_num,
            'is_retry': True,
            'topic_id': item['id'],
            'image_kind': item['kind'],
            'topic': item['prompt'],
            'prep_seconds': int(self.timing.prep_sec),
            'speak_seconds': int(self.timing.speak_sec),
            'no_scoring_rule': NO_SCORING_RULE,
            'instructions': (
                f"Retrying this Describe Image topic: {item['prompt']} "
                f"Tell John he has {int(self.timing.prep_sec)} seconds to think and stay silent until [PTE_TIMER_CUE] Begin. "
                + NO_SCORING_RULE
            ),
        }

    def evaluate_repeat(
        self,
        heard: str,
        source: str = 'live_transcript',
        gemini_heard: str = '',
    ) -> dict[str, Any]:
        """Deterministically evaluate a Repeat Sentence attempt against the active sentence."""
        if not self.active or self.drill_type != 'repeat_sentence' or not self.current_item:
            return {'ok': False, 'error': 'No active Repeat Sentence item to evaluate.'}
        target = str(self.current_item.get('sentence', ''))

        if source == 'local_moonshine_asr':
            diff = reconcile_repeat_diff(
                target=target,
                moonshine_heard=heard,
                gemini_heard=gemini_heard,
            )
        else:
            diff = compute_repeat_diff(target, heard, source=source)
            diff['confirmed_errors'] = {
                'missing_words': diff['missing_words'],
                'extra_words': diff['extra_words'],
                'substitutions': diff['substitutions'],
                'reordered_words': sorted(set(diff['missing_words']).intersection(diff['extra_words'])),
            }
            diff['clarity_tips'] = []
            diff['total_clarity_tips'] = 0

        diff['round'] = self.round_num
        diff['no_scoring_rule'] = NO_SCORING_RULE

        has_errors = bool(
            diff['missing_words'] or diff['extra_words'] or diff['substitutions']
        )
        has_tips = bool(diff['clarity_tips'])

        if diff['exact_match']:
            diff['feedback_guidance'] = (
                'Exact word match! Praise accuracy and comment briefly on pacing/fluency in 2 short sentences, '
                'then ask if John is ready for the next sentence. ' + NO_SCORING_RULE
            )
        elif not has_errors and has_tips:
            tip_word = diff['clarity_tips'][0]['word']
            diff['feedback_guidance'] = (
                f"Very close, NOT an exact match — DO NOT call it 'perfect' or say 'you nailed it'. "
                f"There are NO confirmed word errors; report ONLY this articulation/clarity tip: "
                f"'{tip_word}' came through a bit unclear at this distance — NEVER claim John said a different word. "
                'Keep it to 2 short sentences and ask if he wants to retry or move to the next sentence. '
                + NO_SCORING_RULE
            )
        else:
            tip_clause = ''
            if has_tips:
                tip_word = diff['clarity_tips'][0]['word']
                tip_clause = (
                    f" You may also briefly note that '{tip_word}' sounded slightly unclear at this distance "
                    '(never say he substituted another word for it).'
                )
            diff['feedback_guidance'] = (
                "Confirmed word error(s) — DO NOT call it 'perfect' or say 'you nailed it'. "
                'Report ONLY the exact confirmed_errors (missing_words, substitutions, extra_words) plus a brief fluency note in 2 to 3 short sentences.'
                + tip_clause
                + ' Then ask if he wants to retry this sentence or move to the next one. '
                + NO_SCORING_RULE
            )
        return diff

    def finish_describe_speaking(self) -> float | None:
        """Mark a Describe Image answer completed before timeout; returns elapsed seconds if speaking."""
        if self.describe_phase != 'speaking':
            return None
        elapsed = (
            time.monotonic() - self.describe_speak_started_at
            if self.describe_speak_started_at is not None
            else None
        )
        self._cancel_timer()
        return elapsed

    def stop_drill(self) -> dict[str, Any]:
        """Exit PTE speaking drill mode cleanly so no drill state leaks into normal chat."""
        was_active = self.active
        prev_drill = self.drill_type
        completed_rounds = self.round_num
        self.reset()
        log.info('[PTE] Drill stopped (was_active=%s, prev=%s, rounds=%d)', was_active, prev_drill, completed_rounds)
        return {
            'ok': True,
            'active': False,
            'was_active': was_active,
            'previous_drill': prev_drill,
            'completed_rounds': completed_rounds,
            'message': (
                'PTE speaking drill ended cleanly. Return to normal TrackMate companion conversation '
                'and do not prompt for further drill rounds unless John asks again.'
            ),
        }

    def detach_session(self) -> None:
        """Detach session-bound callbacks/timers without losing drill progress, round, or tier lock."""
        self._cancel_timer()
        self._on_cue = None
        self._wait_for_speech_done = None

    def resume_summary(self) -> dict[str, Any] | None:
        """Return compact deterministic drill state for re-seeding after a cloud WebSocket drop."""
        if not self.active:
            return None
        drill_label = {
            'repeat_sentence': 'Repeat Sentence',
            'read_aloud': 'Read Aloud',
            'describe_image': 'Describe Image',
        }.get(self.drill_type or '', 'PTE drill')
        tier_note = (
            f'locked_tier={self.locked_tier}'
            if self.locked_tier is not None
            else f'current_tier={self.current_tier}'
        )
        cur_text = ''
        if self.current_item:
            if 'sentence' in self.current_item:
                cur_text = f' current_sentence="{self.current_item["sentence"]}"'
            elif 'prompt' in self.current_item:
                cur_text = f' current_topic="{self.current_item["prompt"]}"'
        if self.drill_type and self.round_num > 0:
            ann = f'Back — still in {drill_label}, round {self.round_num}. Ready to retry or move on?'
        elif self.drill_type:
            ann = f'Back — {drill_label} is active.'
        else:
            ann = 'Back — which PTE drill would you like: Repeat Sentence, Read Aloud, or Describe Image?'
        ctx = (
            f'PTE Speaking Drill mode is ALREADY ACTIVE in local memory: '
            f'drill_type={self.drill_type or "unselected"}, round={self.round_num}, {tier_note}, '
            f'portal_disclaimer_spoken={self.portal_disclaimer_spoken}.{cur_text} '
            'Continue calling PTE drill tools normally (remember strict no-scoring rules).'
        )
        return {
            'active': True,
            'announcement': ann,
            'context': ctx,
            'drill_type': self.drill_type,
            'round': self.round_num,
            'locked_tier': self.locked_tier,
        }

    def reset(self) -> None:
        """Clear all drill state and cancel any active Describe Image timer."""
        self._cancel_timer()
        self.active = False
        self.drill_type = None
        self.round_num = 0
        self.current_tier = 1
        self.locked_tier = None
        self.current_item = None
        self.history.clear()
        self.describe_phase = 'idle'
        self.describe_speak_started_at = None
