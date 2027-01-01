"""Transparent solo-piano MIDI event tokenizer (v3 Compact Vocabulary + Top-80 Composers).

Token layout (default config, vocab_size = 262; 257 when include_length_tokens=False;
288 when include_profile_tokens=True):
  - Special tokens (3): PAD=0, BOS=1, EOS=2
  - Style / Composer control tokens (81, IDs 3..83): STYLE_UNCOND (ID 3) +
    Top-80 canonical piano composers (COMPOSER_BACH..COMPOSER_YOSHIMATSU, IDs 4..83)
  - NOTE_ON (88, IDs 84..171): MIDI pitches 21..108 (A0..C8)
  - DURATION (32, IDs 172..203): log-snapped 10ms-grid bins covering 20ms..4000ms
  - VELOCITY (16, IDs 204..219): evenly spaced centers across MIDI velocity 16..112
  - TIME_SHIFT (35, IDs 220..254): piecewise 10ms-grid bins covering 10ms..2000ms
  - PEDAL (2, IDs 255..256): PEDAL_OFF, PEDAL_ON for sustain pedal (CC64)
  - Optional static global Length-bucket control tokens (5, IDs 257..261 when
    include_length_tokens=True): LENGTH_UNSPEC, LENGTH_SHORT (<3m),
    LENGTH_MEDIUM (3-6m), LENGTH_LONG (6-10m), LENGTH_EPIC (>=10m)
  - Optional static musical Profile control tokens (26, IDs 262..287 when
    include_profile_tokens=True): PACE (4), TEXTURE (4), VOICING (4),
    DYNAMICS (4), HARMONY (4), ENERGY (6), each starting with *_UNSPEC
"""

from __future__ import annotations

import heapq
import re
import unicodedata
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mido

TOKENIZER_VERSION = "v3"
PIANO_MIN_PITCH = 21
PIANO_MAX_PITCH = 108
SUSTAIN_CC = 64

PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
NUM_SPECIAL_TOKENS = 3

# Top-80 canonical piano composers ranked across MAESTRO + ATEPP + Aria-MIDI (excluding Yaskawa).
COMPOSER_TOKEN_NAMES: tuple[str, ...] = (
    "COMPOSER_BACH",
    "COMPOSER_BEETHOVEN",
    "COMPOSER_CHOPIN",
    "COMPOSER_SCHUBERT",
    "COMPOSER_LISZT",
    "COMPOSER_CZERNY",
    "COMPOSER_SCHUMANN",
    "COMPOSER_MOZART",
    "COMPOSER_SATIE",
    "COMPOSER_SCARLATTI",
    "COMPOSER_SCRIABIN",
    "COMPOSER_RACHMANINOFF",
    "COMPOSER_HAYDN",
    "COMPOSER_TCHAIKOVSKY",
    "COMPOSER_DEBUSSY",
    "COMPOSER_BRAHMS",
    "COMPOSER_PROKOFIEV",
    "COMPOSER_BARTOK",
    "COMPOSER_GRIEG",
    "COMPOSER_MENDELSSOHN",
    "COMPOSER_CLEMENTI",
    "COMPOSER_GURLITT",
    "COMPOSER_MOSZKOWSKI",
    "COMPOSER_SHOSTAKOVICH",
    "COMPOSER_HELLER",
    "COMPOSER_ALKAN",
    "COMPOSER_LYADOV",
    "COMPOSER_BORTKIEWICZ",
    "COMPOSER_WEBER",
    "COMPOSER_HANDEL",
    "COMPOSER_RAVEL",
    "COMPOSER_SIBELIUS",
    "COMPOSER_BARBER",
    "COMPOSER_FAURE",
    "COMPOSER_KAPUSTIN",
    "COMPOSER_KABALEVSKY",
    "COMPOSER_HUMMEL",
    "COMPOSER_BURGMULLER",
    "COMPOSER_DVORAK",
    "COMPOSER_MEDTNER",
    "COMPOSER_FRANCK",
    "COMPOSER_CRAMER",
    "COMPOSER_CHAMINADE",
    "COMPOSER_ELGAR",
    "COMPOSER_ALBENIZ",
    "COMPOSER_THALBERG",
    "COMPOSER_GLASS",
    "COMPOSER_TURINA",
    "COMPOSER_MOMPOU",
    "COMPOSER_POULENC",
    "COMPOSER_REGER",
    "COMPOSER_BUSONI",
    "COMPOSER_BOWEN",
    "COMPOSER_GRETCHANINOV",
    "COMPOSER_PEJACEVIC",
    "COMPOSER_BLUMENFELD",
    "COMPOSER_FIELD",
    "COMPOSER_SAINT_SAENS",
    "COMPOSER_BERTINI",
    "COMPOSER_SCHOENBERG",
    "COMPOSER_BERG",
    "COMPOSER_BEYER",
    "COMPOSER_BONIS",
    "COMPOSER_GLAZUNOV",
    "COMPOSER_GLIERE",
    "COMPOSER_CIMAROSA",
    "COMPOSER_REINECKE",
    "COMPOSER_MERIKANTO",
    "COMPOSER_MACDOWELL",
    "COMPOSER_GOEDICKE",
    "COMPOSER_FARRENC",
    "COMPOSER_VILLA_LOBOS",
    "COMPOSER_STRAUSS",
    "COMPOSER_LANGE",
    "COMPOSER_GOTTSCHALK",
    "COMPOSER_ARENSKY",
    "COMPOSER_GRANADOS",
    "COMPOSER_LIGETI",
    "COMPOSER_LYAPUNOV",
    "COMPOSER_YOSHIMATSU",
)
STYLE_TOKEN_NAMES: tuple[str, ...] = ("STYLE_UNCOND", *COMPOSER_TOKEN_NAMES)
NAMED_COMPOSER_STYLES: frozenset[str] = frozenset(COMPOSER_TOKEN_NAMES)

STYLE_TOKEN_OFFSET = NUM_SPECIAL_TOKENS
STYLE_UNCOND_TOKEN_ID = STYLE_TOKEN_OFFSET
_STYLE_NAME_TO_ID: dict[str, int] = {
    name: STYLE_TOKEN_OFFSET + idx for idx, name in enumerate(STYLE_TOKEN_NAMES)
}

# Piecewise 10ms-grid time-shift bins (35 bins, 10ms..2000ms):
#   10..120 step 10 (12), 140..240 step 20 (6), 280..400 step 40 (4),
#   450..600 step 50 (4), 700..1000 step 100 (4), 1200..2000 step 200 (5).
DEFAULT_TIME_SHIFT_BINS_MS: tuple[int, ...] = (
    10,
    20,
    30,
    40,
    50,
    60,
    70,
    80,
    90,
    100,
    110,
    120,
    140,
    160,
    180,
    200,
    220,
    240,
    280,
    320,
    360,
    400,
    450,
    500,
    550,
    600,
    700,
    800,
    900,
    1000,
    1200,
    1400,
    1600,
    1800,
    2000,
)

LENGTH_TOKEN_NAMES: tuple[str, ...] = (
    "LENGTH_UNSPEC",
    "LENGTH_SHORT",
    "LENGTH_MEDIUM",
    "LENGTH_LONG",
    "LENGTH_EPIC",
)
# Global piece duration bucket upper bounds in milliseconds: <3m, 3-6m, 6-10m, >=10m.
LENGTH_BUCKET_BOUNDS_MS: tuple[tuple[str, int], ...] = (
    ("LENGTH_SHORT", 180_000),
    ("LENGTH_MEDIUM", 360_000),
    ("LENGTH_LONG", 600_000),
)
_LENGTH_ALIAS_TO_NAME: dict[str, str] = {name.lower(): name for name in LENGTH_TOKEN_NAMES}
_LENGTH_ALIAS_TO_NAME.update(
    {
        "unspec": "LENGTH_UNSPEC",
        "unspecified": "LENGTH_UNSPEC",
        "none": "LENGTH_UNSPEC",
        "short": "LENGTH_SHORT",
        "medium": "LENGTH_MEDIUM",
        "mid": "LENGTH_MEDIUM",
        "long": "LENGTH_LONG",
        "epic": "LENGTH_EPIC",
        "extended": "LENGTH_EPIC",
    }
)

PACE_TOKEN_NAMES: tuple[str, ...] = (
    "PACE_UNSPEC",
    "PACE_SLOW",
    "PACE_MODERATE",
    "PACE_FAST",
)
TEXTURE_TOKEN_NAMES: tuple[str, ...] = (
    "TEXTURE_UNSPEC",
    "TEXTURE_LINEAR",
    "TEXTURE_BALANCED",
    "TEXTURE_CHORDAL",
)
VOICING_TOKEN_NAMES: tuple[str, ...] = (
    "VOICING_UNSPEC",
    "VOICING_BLENDED",
    "VOICING_BALANCED",
    "VOICING_CANTABILE",
)
DYNAMICS_TOKEN_NAMES: tuple[str, ...] = (
    "DYNAMICS_UNSPEC",
    "DYNAMICS_SOFT",
    "DYNAMICS_MODERATE",
    "DYNAMICS_BOLD",
)
HARMONY_TOKEN_NAMES: tuple[str, ...] = (
    "HARMONY_UNSPEC",
    "HARMONY_DIATONIC",
    "HARMONY_COLORFUL",
    "HARMONY_CHROMATIC",
)
ENERGY_TOKEN_NAMES: tuple[str, ...] = (
    "ENERGY_UNSPEC",
    "ENERGY_STEADY",
    "ENERGY_ARCH",
    "ENERGY_VALLEY",
    "ENERGY_RISE",
    "ENERGY_FADE",
)

PROFILE_GROUP_ORDER: tuple[str, ...] = (
    "pace",
    "texture",
    "voicing",
    "dynamics",
    "harmony",
    "energy",
)
PROFILE_TOKEN_GROUPS: dict[str, tuple[str, ...]] = {
    "pace": PACE_TOKEN_NAMES,
    "texture": TEXTURE_TOKEN_NAMES,
    "voicing": VOICING_TOKEN_NAMES,
    "dynamics": DYNAMICS_TOKEN_NAMES,
    "harmony": HARMONY_TOKEN_NAMES,
    "energy": ENERGY_TOKEN_NAMES,
}
PROFILE_TOKEN_NAMES: tuple[str, ...] = tuple(
    name for group in PROFILE_GROUP_ORDER for name in PROFILE_TOKEN_GROUPS[group]
)


def _build_profile_alias_maps() -> dict[str, dict[str, str]]:
    extra_aliases: dict[str, dict[str, str]] = {
        "pace": {"mid": "PACE_MODERATE", "medium": "PACE_MODERATE"},
        "dynamics": {"mid": "DYNAMICS_MODERATE", "medium": "DYNAMICS_MODERATE"},
        "harmony": {"colourful": "HARMONY_COLORFUL"},
    }
    maps: dict[str, dict[str, str]] = {}
    for group in PROFILE_GROUP_ORDER:
        names = PROFILE_TOKEN_GROUPS[group]
        prefix = f"{group}_"
        unspec_name = names[0]
        group_map: dict[str, str] = {
            "unspec": unspec_name,
            "unspecified": unspec_name,
            "none": unspec_name,
        }
        for name in names:
            lower_name = name.lower()
            group_map[lower_name] = name
            group_map[lower_name.removeprefix(prefix)] = name
        group_map.update(extra_aliases.get(group, {}))
        maps[group] = group_map
    return maps


_PROFILE_ALIAS_TO_NAME: dict[str, dict[str, str]] = _build_profile_alias_maps()

# 120 BPM (500,000 us/beat) with 500 ticks/beat gives exactly 1 tick per millisecond.
MIDI_TEMPO_US_PER_BEAT = 500_000
MIDI_TICKS_PER_BEAT = 500

_LATIN_ASCII_TRANSLATION = str.maketrans(
    {
        "ł": "l",
        "Ł": "L",
        "ø": "o",
        "Ø": "O",
        "đ": "d",
        "Đ": "D",
        "ß": "ss",
        "æ": "ae",
        "Æ": "AE",
        "œ": "oe",
        "Œ": "OE",
    }
)
_WORD_RE = re.compile(r"[a-z]+")
_UNCOND_ALIASES: frozenset[str] = frozenset(
    {"style_uncond", "uncond", "unconditional", "none", "unknown"}
)

# Verified composer transliteration and spelling aliases (lowercase canonical keys).
_COMPOSER_ALIAS_MAP: dict[str, str] = {
    "rachmaninoff": "rachmaninoff",
    "rachmaninov": "rachmaninoff",
    "rachmaninow": "rachmaninoff",
    "rakhmaninov": "rachmaninoff",
    "rakhmaninoff": "rachmaninoff",
    "rachmaninof": "rachmaninoff",
    "rachmoninoff": "rachmaninoff",
    "rachmanioff": "rachmaninoff",
    "rachmaninff": "rachmaninoff",
    "tchaikovsky": "tchaikovsky",
    "tschaikowsky": "tchaikovsky",
    "tschaikowski": "tchaikovsky",
    "tchaikowsky": "tchaikovsky",
    "tchaikovski": "tchaikovsky",
    "tschaikovsky": "tchaikovsky",
    "tchaikoski": "tchaikovsky",
    "tchaikovskiy": "tchaikovsky",
    "czajkowski": "tchaikovsky",
    "czajko": "tchaikovsky",
    "chaikovsky": "tchaikovsky",
    "prokofiev": "prokofiev",
    "prokofieff": "prokofiev",
    "prokofjew": "prokofiev",
    "prokofjev": "prokofiev",
    "prokofiew": "prokofiev",
    "prokofief": "prokofiev",
    "scriabin": "scriabin",
    "skrjabin": "scriabin",
    "skryabin": "scriabin",
    "scriabine": "scriabin",
    "skriabin": "scriabin",
    "skriabine": "scriabin",
    "shostakovich": "shostakovich",
    "schostakowitsch": "shostakovich",
    "shostakovitch": "shostakovich",
    "chostakovitch": "shostakovich",
    "schostakovich": "shostakovich",
    "mussorgsky": "mussorgsky",
    "mussorgski": "mussorgsky",
    "moussorgski": "mussorgsky",
    "moussorgsky": "mussorgsky",
    "stravinsky": "stravinsky",
    "strawinsky": "stravinsky",
    "glazunov": "glazunov",
    "glasunov": "glazunov",
    "lyadov": "lyadov",
    "liadov": "lyadov",
    "ljadov": "lyadov",
    "liadow": "lyadov",
    "lyadow": "lyadov",
    "lyapunov": "lyapunov",
    "ljapunov": "lyapunov",
    "liapunov": "lyapunov",
    "medtner": "medtner",
    "metner": "medtner",
    "kabalevsky": "kabalevsky",
    "kabalewski": "kabalevsky",
    "kabalevski": "kabalevsky",
    "kabalewskij": "kabalevsky",
    "kabalewsky": "kabalevsky",
    "kabalevsy": "kabalevsky",
    "kabalevesky": "kabalevsky",
    "kabalevskij": "kabalevsky",
    "balakirev": "balakirev",
    "balakirew": "balakirev",
    "borodin": "borodin",
    "borodine": "borodin",
    "rimsky-korsakov": "rimsky_korsakov",
    "rimsky_korsakov": "rimsky_korsakov",
    "korsakov": "rimsky_korsakov",
    "rimsky-korsakow": "rimsky_korsakov",
    "rimski-korsakow": "rimsky_korsakov",
    "arensky": "arensky",
    "arenskij": "arensky",
    "arenski": "arensky",
    "bortkiewicz": "bortkiewicz",
    "bortkevich": "bortkiewicz",
    "bortkievitcz": "bortkiewicz",
    "bortkievich": "bortkiewicz",
    "bortkewicz": "bortkiewicz",
    "bortkiewich": "bortkiewicz",
    "bortkiewitcz": "bortkiewicz",
    "bortkievicz": "bortkiewicz",
    "blumenfeld": "blumenfeld",
    "blumenfield": "blumenfeld",
    "blumenfeild": "blumenfeld",
    "gretchaninov": "gretchaninov",
    "grechaninov": "gretchaninov",
    "gretchaninoff": "gretchaninov",
    "maykapar": "maykapar",
    "maikapar": "maykapar",
    "myaskovsky": "myaskovsky",
    "miaskovsky": "myaskovsky",
    "miaskowsky": "myaskovsky",
    "miaskowski": "myaskovsky",
    "khachaturian": "khachaturian",
    "chatschaturjan": "khachaturian",
    "goedicke": "goedicke",
    "gedike": "goedicke",
    "gliere": "gliere",
    "glier": "gliere",
    "handel": "handel",
    "haendel": "handel",
    "mendelssohn": "mendelssohn",
    "mendelssohn-bartholdy": "mendelssohn",
    "mendelssohn_bartholdy": "mendelssohn",
    "hensel": "hensel",
    "hensel-mendelssohn": "hensel",
    "hensel_mendelssohn": "hensel",
    "mendelssohn-hensel": "hensel",
    "mendelssohn_hensel": "hensel",
    "debussy": "debussy",
    "debussey": "debussy",
    "debussi": "debussy",
    "chopin": "chopin",
    "szopen": "chopin",
    "schubert": "schubert",
    "szubert": "schubert",
    "mozart": "mozart",
    "mocart": "mozart",
    "bach": "bach",
    "bakh": "bach",
    "saint-saens": "saint_saens",
    "saint_saens": "saint_saens",
    "saintsaens": "saint_saens",
    "saens": "saint_saens",
    "villa-lobos": "villa_lobos",
    "villa_lobos": "villa_lobos",
    "villalobos": "villa_lobos",
    "schoenberg": "schoenberg",
    "schonberg": "schoenberg",
    "moszkowski": "moszkowski",
    "moszkowsky": "moszkowski",
    "burgmuller": "burgmuller",
    "burgmuler": "burgmuller",
    "szymanowski": "szymanowski",
    "szymanoswski": "szymanowski",
    "szymansowski": "szymanowski",
    "szymanowsky": "szymanowski",
    "paderewski": "paderewski",
    "paderewsky": "paderewski",
    "kuhlau": "kuhlau",
    "kuhlaun": "kuhlau",
    "diabelli": "diabelli",
    "diabell": "diabelli",
    "hummel": "hummel",
    "hummell": "hummel",
    "chaminade": "chaminade",
    "chaminaude": "chaminade",
    "pejacevic": "pejacevic",
    "pejacovic": "pejacevic",
    "bonis": "bonis",
    "mel_bonis": "bonis",
    "mel-bonis": "bonis",
    "melbonis": "bonis",
    "nielsen": "nielsen",
    "nielson": "nielsen",
    "liebermann": "liebermann",
    "lieberman": "liebermann",
    "dussek": "dussek",
    "dusik": "dussek",
    "lemoine": "lemoine",
    "lemoin": "lemoine",
    "mereaux": "mereaux",
    "mereaux-athilat": "mereaux",
    "mereaux_athilat": "mereaux",
    "cramer": "cramer",
    "cramer-bulow": "cramer",
    "cramer_bulow": "cramer",
    "strauss": "strauss",
    "strauss-grunfeld": "strauss",
    "strauss_grunfeld": "strauss",
    "schumann": "schumann",
    "schumann-wieck": "clara_schumann",
    "schumann_wieck": "clara_schumann",
    "clara_schumann": "clara_schumann",
    "clara-schumann": "clara_schumann",
    "o'halloran": "ohalloran",
    "ohalloran": "ohalloran",
    "coleridge-taylor": "coleridge_taylor",
    "coleridge_taylor": "coleridge_taylor",
    "castelnuovo-tedesco": "castelnuovo_tedesco",
    "castelnuovo_tedesco": "castelnuovo_tedesco",
    "d'indy": "d_indy",
    "d_indy": "d_indy",
}

# Adjacent word pairs identifying multi-word or hyphenated canonical surnames.
_COMPOUND_WORD_PAIRS: dict[tuple[str, str], str] = {
    ("saint", "saens"): "saint_saens",
    ("villa", "lobos"): "villa_lobos",
    ("rimsky", "korsakov"): "rimsky_korsakov",
    ("rimsky", "korsakow"): "rimsky_korsakov",
    ("rimski", "korsakow"): "rimsky_korsakov",
    ("coleridge", "taylor"): "coleridge_taylor",
    ("castelnuovo", "tedesco"): "castelnuovo_tedesco",
    ("d", "indy"): "d_indy",
    ("o", "halloran"): "ohalloran",
    ("mel", "bonis"): "bonis",
    ("mendelssohn", "bartholdy"): "mendelssohn",
    ("cramer", "bulow"): "cramer",
    ("strauss", "grunfeld"): "strauss",
    ("mereaux", "athilat"): "mereaux",
}


def _normalize_ascii_lower(text: str) -> str:
    translated = text.translate(_LATIN_ASCII_TRANSLATION)
    decomposed = unicodedata.normalize("NFKD", translated)
    ascii_only = decomposed.encode("ascii", "ignore").decode("ascii")
    return ascii_only.strip().lower()


def normalize_composer_name(composer: str | None) -> str:
    """Normalize a composer name, style token, or alias to a canonical lowercase key.

    Returns ``""`` for ``None``, blank strings, and explicit unconditional/unknown aliases.
    Handles MAESTRO/ATEPP slash-delimited credits (primary composer before ``/``),
    ``"Last, First"`` ordering, diacritics, verified transliterations, hyphenated surnames,
    and distinct-composer disambiguation (e.g. Clara Schumann vs Robert Schumann,
    Fanny Hensel/Mendelssohn vs Felix Mendelssohn vs Adolf von Henselt,
    Karol Szymanowski vs Maria Szymanowska).
    """
    if composer is None:
        return ""
    normalized = _normalize_ascii_lower(composer)
    if not normalized or normalized in _UNCOND_ALIASES:
        return ""

    primary = normalized.split("/")[0].strip()
    if not primary or primary in _UNCOND_ALIASES:
        return ""
    if primary.startswith("composer_"):
        primary = primary[len("composer_") :]
        if not primary or primary in _UNCOND_ALIASES:
            return ""

    words = _WORD_RE.findall(primary)
    if not words:
        return ""
    word_set = set(words)

    # Preserve distinct composers that share a surname or hyphenated form.
    if "schumann" in word_set and ("clara" in word_set or "wieck" in word_set):
        return "clara_schumann"
    if "hensel" in word_set or ("fanny" in word_set and "mendelssohn" in word_set):
        return "hensel"

    direct = _COMPOSER_ALIAS_MAP.get(primary)
    if direct is not None:
        return direct

    for idx in range(len(words) - 1):
        compound = _COMPOUND_WORD_PAIRS.get((words[idx], words[idx + 1]))
        if compound is not None:
            return compound

    surname_part = primary.split(",")[0].strip() if "," in primary else primary
    direct_surname = _COMPOSER_ALIAS_MAP.get(surname_part)
    if direct_surname is not None:
        return direct_surname

    surname_words = _WORD_RE.findall(surname_part)
    if not surname_words:
        return ""
    last = surname_words[-1]
    return _COMPOSER_ALIAS_MAP.get(last, last)


def composer_to_style_name(composer: str | None) -> str:
    """Map a composer name or style alias to its canonical style token name.

    Resolves all Top-80 canonical composers (including transliterations and aliases) to
    ``COMPOSER_<NAME>`` and maps blank, unconditional, or unmapped composers directly to
    ``STYLE_UNCOND``.
    """
    canonical = normalize_composer_name(composer)
    if not canonical:
        return "STYLE_UNCOND"
    candidate = f"COMPOSER_{canonical.upper()}"
    return candidate if candidate in _STYLE_NAME_TO_ID else "STYLE_UNCOND"


def composer_to_style_token(composer: str | None) -> int:
    """Map a composer name or style alias to its style token ID."""
    return _STYLE_NAME_TO_ID[composer_to_style_name(composer)]


def style_to_token(style: str | None) -> int:
    """Resolve a style token name, short alias, or composer name to its style token ID."""
    return composer_to_style_token(style)


def resolve_length_name(length: str | None) -> str:
    """Resolve a length bucket name or short alias to its canonical LENGTH_* token name."""
    if length is None:
        return "LENGTH_UNSPEC"
    normalized = _normalize_ascii_lower(length)
    if not normalized:
        return "LENGTH_UNSPEC"
    resolved = _LENGTH_ALIAS_TO_NAME.get(normalized)
    if resolved is None:
        raise ValueError(
            f"Unknown length '{length}'; expected one of unspec, short, medium, long, epic"
        )
    return resolved


def resolve_profile_name(group: str, value: str | None) -> str:
    """Resolve a musical profile group and alias to its canonical <GROUP>_<VALUE> token name."""
    group_key = _normalize_ascii_lower(group)
    alias_map = _PROFILE_ALIAS_TO_NAME.get(group_key)
    if alias_map is None:
        expected_groups = ", ".join(PROFILE_GROUP_ORDER)
        raise ValueError(f"Unknown profile group '{group}'; expected one of {expected_groups}")
    if value is None:
        return PROFILE_TOKEN_GROUPS[group_key][0]
    normalized = _normalize_ascii_lower(value)
    if not normalized:
        return PROFILE_TOKEN_GROUPS[group_key][0]
    resolved = alias_map.get(normalized)
    if resolved is None:
        prefix = f"{group_key}_"
        expected_values = ", ".join(
            name.lower().removeprefix(prefix) for name in PROFILE_TOKEN_GROUPS[group_key]
        )
        raise ValueError(
            f"Unknown {group_key} value '{value}'; expected one of {expected_values}"
        )
    return resolved


def _build_duration_bins_ms(
    num_bins: int,
    min_ms: int,
    max_ms: int,
    step_ms: int,
) -> tuple[int, ...]:
    """Build strictly increasing non-linear duration bins in [min_ms, max_ms].

    Starts with fine ``step_ms`` granularity at short durations and transitions smoothly
    to logarithmic spacing up to ``max_ms``.
    """
    grid = (
        step_ms
        if (
            min_ms % step_ms == 0
            and max_ms % step_ms == 0
            and min_ms + (num_bins - 1) * step_ms <= max_ms
        )
        else 1
    )
    bins = [min_ms]
    for idx in range(1, num_bins - 1):
        prev = bins[-1]
        remaining_steps = num_bins - idx
        target = prev * ((max_ms / prev) ** (1.0 / remaining_steps))
        snapped = round(target / grid) * grid
        lower_bound = prev + grid
        upper_bound = max_ms - (remaining_steps - 1) * grid
        bins.append(max(lower_bound, min(upper_bound, snapped)))
    bins.append(max_ms)
    return tuple(bins)


def _build_velocity_bins(
    num_bins: int,
    min_velocity: int,
    max_velocity: int,
) -> tuple[int, ...]:
    """Build evenly spaced MIDI velocity bin centers across [min_velocity, max_velocity]."""
    if num_bins == 1:
        return (round((min_velocity + max_velocity) / 2.0),)
    span = max_velocity - min_velocity
    return tuple(round(min_velocity + idx * span / (num_bins - 1)) for idx in range(num_bins))


def _nearest_bin_index(bins: tuple[int, ...], value: float) -> int:
    """Return index of nearest value in strictly increasing ``bins`` (ties favor lower bin)."""
    if value <= bins[0]:
        return 0
    if value >= bins[-1]:
        return len(bins) - 1
    idx = bisect_left(bins, value)
    if bins[idx] == value:
        return idx
    lower = bins[idx - 1]
    upper = bins[idx]
    return idx - 1 if (value - lower) <= (upper - value) else idx


@dataclass(frozen=True)
class TokenizerConfig:
    """Serializable configuration for v3 PianoTokenizer."""

    version: str = TOKENIZER_VERSION
    min_pitch: int = PIANO_MIN_PITCH
    max_pitch: int = PIANO_MAX_PITCH
    num_duration_bins: int = 32
    min_duration_ms: int = 20
    max_duration_ms: int = 4000
    default_duration_ms: int = 250
    num_velocity_bins: int = 16
    min_velocity: int = 16
    max_velocity: int = 112
    time_step_ms: int = 10
    time_shift_bins_ms: tuple[int, ...] = DEFAULT_TIME_SHIFT_BINS_MS
    sustain_threshold: int = 64
    include_length_tokens: bool = True
    include_profile_tokens: bool = False

    def __post_init__(self) -> None:
        if self.version != TOKENIZER_VERSION:
            raise ValueError(
                f"Unsupported tokenizer version '{self.version}'; expected '{TOKENIZER_VERSION}'"
            )
        if not (0 <= self.min_pitch <= self.max_pitch <= 127):
            raise ValueError(f"Invalid pitch range: {self.min_pitch}..{self.max_pitch}")
        if self.num_duration_bins < 2:
            raise ValueError(f"num_duration_bins must be >= 2, got {self.num_duration_bins}")
        if self.min_duration_ms < 1:
            raise ValueError(f"min_duration_ms must be >= 1, got {self.min_duration_ms}")
        if self.max_duration_ms < self.min_duration_ms + self.num_duration_bins - 1:
            raise ValueError(
                "max_duration_ms must be >= min_duration_ms + num_duration_bins - 1"
            )
        if not (self.min_duration_ms <= self.default_duration_ms <= self.max_duration_ms):
            raise ValueError(
                f"default_duration_ms ({self.default_duration_ms}) must be in "
                f"[{self.min_duration_ms}, {self.max_duration_ms}]"
            )
        if self.num_velocity_bins < 1 or self.num_velocity_bins > 127:
            raise ValueError(f"num_velocity_bins must be in 1..127, got {self.num_velocity_bins}")
        if not (1 <= self.min_velocity <= self.max_velocity <= 127):
            raise ValueError(
                f"Invalid velocity range: {self.min_velocity}..{self.max_velocity}"
            )
        if self.num_velocity_bins > (self.max_velocity - self.min_velocity + 1):
            raise ValueError(
                f"num_velocity_bins ({self.num_velocity_bins}) exceeds velocity range span "
                f"[{self.min_velocity}, {self.max_velocity}]"
            )
        if self.time_step_ms < 1:
            raise ValueError(f"time_step_ms must be >= 1, got {self.time_step_ms}")
        if not self.time_shift_bins_ms:
            raise ValueError("time_shift_bins_ms must be non-empty")
        prev_ms = 0
        for shift_ms in self.time_shift_bins_ms:
            if not isinstance(shift_ms, int) or shift_ms <= prev_ms:
                raise ValueError(
                    "time_shift_bins_ms must contain strictly increasing positive integers"
                )
            prev_ms = shift_ms
        if not (1 <= self.sustain_threshold <= 127):
            raise ValueError(f"sustain_threshold must be in 1..127, got {self.sustain_threshold}")
        if self.include_profile_tokens and not self.include_length_tokens:
            raise ValueError("include_profile_tokens=True requires include_length_tokens=True")

    @property
    def num_styles(self) -> int:
        return len(STYLE_TOKEN_NAMES)

    @property
    def num_pitches(self) -> int:
        return self.max_pitch - self.min_pitch + 1

    @property
    def num_time_shifts(self) -> int:
        return len(self.time_shift_bins_ms)

    @property
    def max_time_shift_ms(self) -> int:
        return self.time_shift_bins_ms[-1]

    @property
    def num_lengths(self) -> int:
        return len(LENGTH_TOKEN_NAMES) if self.include_length_tokens else 0

    @property
    def num_profile_tokens(self) -> int:
        return len(PROFILE_TOKEN_NAMES) if self.include_profile_tokens else 0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["time_shift_bins_ms"] = list(self.time_shift_bins_ms)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TokenizerConfig:
        version = payload.get("version")
        if version != TOKENIZER_VERSION:
            raise ValueError(
                f"Unsupported tokenizer version '{version}'; expected '{TOKENIZER_VERSION}'"
            )
        data = dict(payload)
        if "time_shift_bins_ms" in data and data["time_shift_bins_ms"] is not None:
            data["time_shift_bins_ms"] = tuple(int(ms) for ms in data["time_shift_bins_ms"])
        return cls(**data)


class PianoTokenizer:
    """Deterministic, inspectable v3 compact MIDI tokenizer for 88-key solo piano."""

    def __init__(self, config: TokenizerConfig | None = None) -> None:
        self.config = config or TokenizerConfig()

        self.pad_id = PAD_TOKEN_ID
        self.bos_id = BOS_TOKEN_ID
        self.eos_id = EOS_TOKEN_ID

        self.style_offset = STYLE_TOKEN_OFFSET
        self.style_uncond_id = STYLE_UNCOND_TOKEN_ID
        self.note_on_offset = self.style_offset + self.config.num_styles
        self.duration_offset = self.note_on_offset + self.config.num_pitches
        self.velocity_offset = self.duration_offset + self.config.num_duration_bins
        self.time_shift_offset = self.velocity_offset + self.config.num_velocity_bins
        self.pedal_off_id = self.time_shift_offset + self.config.num_time_shifts
        self.pedal_on_id = self.pedal_off_id + 1
        self.length_offset = self.pedal_on_id + 1
        self.has_length_tokens = self.config.include_length_tokens
        if self.has_length_tokens:
            self.length_unspec_id: int | None = self.length_offset
            self.length_short_id: int | None = self.length_offset + 1
            self.length_medium_id: int | None = self.length_offset + 2
            self.length_long_id: int | None = self.length_offset + 3
            self.length_epic_id: int | None = self.length_offset + 4
        else:
            self.length_unspec_id = None
            self.length_short_id = None
            self.length_medium_id = None
            self.length_long_id = None
            self.length_epic_id = None
        self.profile_offset = self.length_offset + self.config.num_lengths
        self.has_profile_tokens = self.config.include_profile_tokens
        if self.has_profile_tokens:
            profile_group_offsets: dict[str, int] = {}
            profile_unspec_ids: dict[str, int] = {}
            cursor = self.profile_offset
            for group in PROFILE_GROUP_ORDER:
                profile_group_offsets[group] = cursor
                profile_unspec_ids[group] = cursor
                cursor += len(PROFILE_TOKEN_GROUPS[group])
            self.profile_group_offsets: dict[str, int] = profile_group_offsets
            self.profile_unspec_ids: dict[str, int] = profile_unspec_ids
        else:
            self.profile_group_offsets = {}
            self.profile_unspec_ids = {}
        self.vocab_size = self.profile_offset + self.config.num_profile_tokens

        self._duration_bins_ms = _build_duration_bins_ms(
            num_bins=self.config.num_duration_bins,
            min_ms=self.config.min_duration_ms,
            max_ms=self.config.max_duration_ms,
            step_ms=self.config.time_step_ms,
        )
        self._velocity_bins = _build_velocity_bins(
            num_bins=self.config.num_velocity_bins,
            min_velocity=self.config.min_velocity,
            max_velocity=self.config.max_velocity,
        )
        self._time_shift_bins_ms = self.config.time_shift_bins_ms
        self._id_to_name = self._build_token_names()
        self._name_to_id = {name: idx for idx, name in enumerate(self._id_to_name)}

    @property
    def duration_bins_ms(self) -> tuple[int, ...]:
        """Strictly increasing duration bin centers in milliseconds."""
        return self._duration_bins_ms

    @property
    def velocity_bins(self) -> tuple[int, ...]:
        """Strictly increasing MIDI velocity bin centers."""
        return self._velocity_bins

    @property
    def time_shift_bins_ms(self) -> tuple[int, ...]:
        """Strictly increasing time-shift bin values in milliseconds."""
        return self._time_shift_bins_ms

    @property
    def prefix_length(self) -> int:
        """Number of static conditioning prefix tokens before BOS (1, 2, or 8)."""
        return (
            1
            + int(self.has_length_tokens)
            + (len(PROFILE_GROUP_ORDER) if self.has_profile_tokens else 0)
        )

    def _build_token_names(self) -> list[str]:
        names = ["PAD", "BOS", "EOS", *STYLE_TOKEN_NAMES]
        for pitch in range(self.config.min_pitch, self.config.max_pitch + 1):
            names.append(f"NOTE_ON_{pitch}")
        for duration_ms in self._duration_bins_ms:
            names.append(f"DURATION_{duration_ms}ms")
        for vel_bin in range(self.config.num_velocity_bins):
            names.append(f"VELOCITY_{vel_bin}")
        for shift_ms in self._time_shift_bins_ms:
            names.append(f"TIME_SHIFT_{shift_ms}ms")
        names.extend(["PEDAL_OFF", "PEDAL_ON"])
        if self.has_length_tokens:
            names.extend(LENGTH_TOKEN_NAMES)
        if self.has_profile_tokens:
            names.extend(PROFILE_TOKEN_NAMES)
        return names

    def token_to_name(self, token_id: int) -> str:
        """Return a human-readable event name for a token ID."""
        if not (0 <= token_id < self.vocab_size):
            raise ValueError(f"Token ID {token_id} out of range [0, {self.vocab_size})")
        return self._id_to_name[token_id]

    def name_to_token(self, name: str) -> int:
        """Return the token ID for an event name."""
        if name not in self._name_to_id:
            raise KeyError(f"Unknown token name: {name}")
        return self._name_to_id[name]

    def composer_to_style_name(self, composer: str | None) -> str:
        """Map a composer name or style alias to its canonical style token name."""
        return composer_to_style_name(composer)

    def composer_to_style_token(self, composer: str | None) -> int:
        """Map a composer name or style alias to its style token ID."""
        return self._name_to_id[composer_to_style_name(composer)]

    def style_to_token(self, style: str | None) -> int:
        """Resolve a style token name, short alias, or composer name to its style token ID."""
        return self.composer_to_style_token(style)

    def is_style_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a style/composer control token."""
        return self.style_offset <= token_id < self.note_on_offset

    def is_named_composer_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is one of the named ``COMPOSER_*`` tokens."""
        return (self.style_offset + 1) <= token_id < self.note_on_offset

    def is_note_on_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a NOTE_ON token."""
        return self.note_on_offset <= token_id < self.duration_offset

    def is_duration_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a DURATION token."""
        return self.duration_offset <= token_id < self.velocity_offset

    def is_velocity_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a VELOCITY token."""
        return self.velocity_offset <= token_id < self.time_shift_offset

    def is_time_shift_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a TIME_SHIFT token."""
        return self.time_shift_offset <= token_id < self.pedal_off_id

    def is_pedal_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a sustain pedal token."""
        return token_id in (self.pedal_off_id, self.pedal_on_id)

    def is_length_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a static global piece-length bucket token."""
        return self.has_length_tokens and (
            self.length_offset <= token_id < self.length_offset + len(LENGTH_TOKEN_NAMES)
        )

    def is_profile_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a static musical profile conditioning token."""
        return self.has_profile_tokens and (
            self.profile_offset <= token_id < self.profile_offset + len(PROFILE_TOKEN_NAMES)
        )

    def is_prefix_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a static prefix token (style, length, or profile)."""
        return (
            self.is_style_token(token_id)
            or self.is_length_token(token_id)
            or self.is_profile_token(token_id)
        )

    def length_to_name(self, length: str | None) -> str:
        """Resolve a length bucket alias to its canonical LENGTH_* token name."""
        return resolve_length_name(length)

    def length_to_token(self, length: str | None) -> int:
        """Resolve a length bucket alias to its token ID (requires include_length_tokens=True)."""
        if not self.has_length_tokens:
            raise ValueError("Tokenizer does not include LENGTH_* tokens")
        return self._name_to_id[resolve_length_name(length)]

    def profile_to_name(self, group: str, value: str | None) -> str:
        """Resolve a profile group and alias to its canonical <GROUP>_<VALUE> token name."""
        return resolve_profile_name(group, value)

    def profile_to_token(self, group: str, value: str | None) -> int:
        """Resolve a profile group and alias to its token ID (requires profile tokens)."""
        if not self.has_profile_tokens:
            raise ValueError("Tokenizer does not include profile tokens")
        return self._name_to_id[resolve_profile_name(group, value)]

    def profile_unspec_tokens(self) -> tuple[int, ...]:
        """Return all 6 *_UNSPEC profile token IDs in PROFILE_GROUP_ORDER."""
        if not self.has_profile_tokens:
            raise ValueError("Tokenizer does not include profile tokens")
        return tuple(self.profile_unspec_ids[group] for group in PROFILE_GROUP_ORDER)

    def profiles_to_tokens(
        self, profiles: Mapping[str, str | None] | None = None
    ) -> tuple[int, ...]:
        """Resolve a mapping of profile group -> alias into 6 token IDs in prefix order."""
        if not self.has_profile_tokens:
            raise ValueError("Tokenizer does not include profile tokens")
        if profiles is None:
            return self.profile_unspec_tokens()
        normalized_profiles: dict[str, str | None] = {}
        for raw_group, value in profiles.items():
            group_key = _normalize_ascii_lower(raw_group)
            if group_key not in PROFILE_TOKEN_GROUPS:
                expected_groups = ", ".join(PROFILE_GROUP_ORDER)
                raise ValueError(
                    f"Unknown profile group '{raw_group}'; expected one of {expected_groups}"
                )
            normalized_profiles[group_key] = value
        return tuple(
            self._name_to_id[resolve_profile_name(group, normalized_profiles.get(group))]
            for group in PROFILE_GROUP_ORDER
        )

    def duration_ms_to_length_token(self, duration_ms: float) -> int:
        """Map a piece's total duration in milliseconds to its static LENGTH_* bucket token ID."""
        if not self.has_length_tokens:
            raise ValueError("Tokenizer does not include LENGTH_* tokens")
        if duration_ms <= 0.0:
            assert self.length_unspec_id is not None
            return self.length_unspec_id
        for bucket_name, upper_ms in LENGTH_BUCKET_BOUNDS_MS:
            if duration_ms < upper_ms:
                return self._name_to_id[bucket_name]
        assert self.length_epic_id is not None
        return self.length_epic_id

    def duration_ms_to_bin(self, duration_ms: float) -> int:
        """Quantize a note duration in milliseconds to the nearest non-linear duration bin."""
        return _nearest_bin_index(self._duration_bins_ms, duration_ms)

    def bin_to_duration_ms(self, duration_bin: int) -> int:
        """Map a duration bin index back to its representative duration in milliseconds."""
        if not (0 <= duration_bin < self.config.num_duration_bins):
            raise ValueError(
                f"Duration bin {duration_bin} out of range [0, {self.config.num_duration_bins})"
            )
        return self._duration_bins_ms[duration_bin]

    def velocity_to_bin(self, velocity: int) -> int:
        """Quantize a MIDI note-on velocity (1..127) to the nearest velocity bin index."""
        clamped = max(1, min(127, int(velocity)))
        return _nearest_bin_index(self._velocity_bins, clamped)

    def bin_to_velocity(self, velocity_bin: int) -> int:
        """Map a velocity bin index back to its representative MIDI velocity."""
        if not (0 <= velocity_bin < self.config.num_velocity_bins):
            raise ValueError(
                f"Velocity bin {velocity_bin} out of range [0, {self.config.num_velocity_bins})"
            )
        return self._velocity_bins[velocity_bin]

    def time_shift_ms_to_bin(self, delta_ms: float) -> int:
        """Quantize a time shift in milliseconds to the nearest piecewise TIME_SHIFT bin index."""
        return _nearest_bin_index(self._time_shift_bins_ms, delta_ms)

    def time_shift_bin_to_ms(self, shift_bin: int) -> int:
        """Map a time-shift bin index back to its duration in milliseconds."""
        if not (0 <= shift_bin < self.config.num_time_shifts):
            raise ValueError(
                f"Time-shift bin {shift_bin} out of range [0, {self.config.num_time_shifts})"
            )
        return self._time_shift_bins_ms[shift_bin]

    def time_shift_token_to_ms(self, token_id: int) -> int:
        """Return the shift duration in milliseconds for a TIME_SHIFT token ID."""
        if not self.is_time_shift_token(token_id):
            raise ValueError(
                f"Token ID {token_id} is not a TIME_SHIFT token "
                f"[{self.time_shift_offset}, {self.pedal_off_id})"
            )
        return self._time_shift_bins_ms[token_id - self.time_shift_offset]

    def _append_time_shift(self, tokens: list[int], delta_ms: int) -> int:
        """Append greedy max-bin TIME_SHIFT chunks plus nearest remainder; return emitted ms."""
        if delta_ms <= 0:
            return 0
        max_bin_idx = len(self._time_shift_bins_ms) - 1
        max_bin_ms = self._time_shift_bins_ms[max_bin_idx]
        max_token_id = self.time_shift_offset + max_bin_idx
        emitted_ms = 0
        remaining = int(delta_ms)
        while remaining >= max_bin_ms:
            tokens.append(max_token_id)
            emitted_ms += max_bin_ms
            remaining -= max_bin_ms
        if remaining > 0:
            bin_idx = self.time_shift_ms_to_bin(remaining)
            tokens.append(self.time_shift_offset + bin_idx)
            emitted_ms += self._time_shift_bins_ms[bin_idx]
        return emitted_ms

    def encode_midi(
        self,
        midi: mido.MidiFile,
        add_bos: bool = True,
        add_eos: bool = True,
        style: str | None = None,
    ) -> list[int]:
        """Convert an in-memory mido.MidiFile into a deterministic v3 token ID sequence.

        Notes are paired from MIDI note-on/note-off intervals into canonical
        ``(optional TIME_SHIFT, optional VELOCITY, NOTE_ON, DURATION)`` events.
        When ``style`` is provided, its style token is emitted immediately after BOS
        (or at index 0 when ``add_bos=False``); when ``style`` is ``None``, no style
        token is emitted so datasets can inject or drop style prefixes dynamically.
        """
        pedal_events: list[tuple[int, int, int]] = []
        note_events: list[tuple[int, int, int, int, int]] = []
        active_notes: dict[int, tuple[float, int, int, int]] = {}

        abs_time_sec = 0.0
        event_seq = 0
        min_pitch = self.config.min_pitch
        max_pitch = self.config.max_pitch
        step_ms = self.config.time_step_ms

        for msg in midi:
            abs_time_sec += float(msg.time)
            if msg.is_meta:
                continue

            abs_time_ms = abs_time_sec * 1000.0
            step = round(abs_time_ms / step_ms)

            if msg.type == "note_on":
                if not (min_pitch <= msg.note <= max_pitch):
                    continue
                pitch = int(msg.note)
                velocity = int(msg.velocity)
                if velocity == 0:
                    active = active_notes.pop(pitch, None)
                    if active is not None:
                        onset_ms, onset_step, onset_vel, onset_seq = active
                        dur_bin = self.duration_ms_to_bin(abs_time_ms - onset_ms)
                        note_events.append((onset_step, pitch, onset_seq, onset_vel, dur_bin))
                else:
                    existing = active_notes.get(pitch)
                    if existing is not None:
                        onset_ms, onset_step, onset_vel, onset_seq = existing
                        if abs_time_ms > onset_ms:
                            dur_bin = self.duration_ms_to_bin(abs_time_ms - onset_ms)
                            note_events.append((onset_step, pitch, onset_seq, onset_vel, dur_bin))
                            active_notes[pitch] = (abs_time_ms, step, velocity, event_seq)
                        else:
                            # Exact simultaneous duplicate note_on on the same pitch.
                            active_notes[pitch] = (
                                onset_ms,
                                onset_step,
                                max(onset_vel, velocity),
                                onset_seq,
                            )
                    else:
                        active_notes[pitch] = (abs_time_ms, step, velocity, event_seq)
                event_seq += 1
            elif msg.type == "note_off":
                if not (min_pitch <= msg.note <= max_pitch):
                    continue
                pitch = int(msg.note)
                active = active_notes.pop(pitch, None)
                if active is not None:
                    onset_ms, onset_step, onset_vel, onset_seq = active
                    dur_bin = self.duration_ms_to_bin(abs_time_ms - onset_ms)
                    note_events.append((onset_step, pitch, onset_seq, onset_vel, dur_bin))
                event_seq += 1
            elif msg.type == "control_change" and msg.control == SUSTAIN_CC:
                pedal_state = 1 if msg.value >= self.config.sustain_threshold else 0
                pedal_events.append((step, event_seq, pedal_state))
                event_seq += 1

        # Close any unclosed notes at EOF cleanly.
        eof_ms = abs_time_sec * 1000.0
        for pitch, (onset_ms, onset_step, onset_vel, onset_seq) in active_notes.items():
            raw_duration = eof_ms - onset_ms
            effective_duration = (
                raw_duration if raw_duration > 0.0 else float(self.config.default_duration_ms)
            )
            dur_bin = self.duration_ms_to_bin(effective_duration)
            note_events.append((onset_step, pitch, onset_seq, onset_vel, dur_bin))

        # Canonical order at identical onset step: pedal (0) -> note (1, sorted by pitch).
        timeline: list[tuple[int, int, int, int, int, int]] = []
        for step, seq, pedal_state in pedal_events:
            timeline.append((step, 0, seq, seq, pedal_state, 0))
        for step, pitch, seq, velocity, dur_bin in note_events:
            timeline.append((step, 1, pitch, seq, velocity, dur_bin))
        timeline.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

        tokens: list[int] = [self.bos_id] if add_bos else []
        if style is not None:
            tokens.append(self.composer_to_style_token(style))

        last_event_step = 0
        emitted_ms = 0
        current_velocity_bin: int | None = None
        sustain_pedal_on = False

        for step, event_kind, pitch_or_seq, _, value, dur_bin in timeline:
            if event_kind == 0:
                new_pedal_on = bool(value)
                if new_pedal_on == sustain_pedal_on:
                    continue
                if step > last_event_step:
                    target_ms = step * step_ms
                    if target_ms > emitted_ms:
                        emitted_ms += self._append_time_shift(tokens, target_ms - emitted_ms)
                    last_event_step = step
                tokens.append(self.pedal_on_id if new_pedal_on else self.pedal_off_id)
                sustain_pedal_on = new_pedal_on
                continue

            if step > last_event_step:
                target_ms = step * step_ms
                if target_ms > emitted_ms:
                    emitted_ms += self._append_time_shift(tokens, target_ms - emitted_ms)
                last_event_step = step

            vel_bin = self.velocity_to_bin(value)
            if vel_bin != current_velocity_bin:
                tokens.append(self.velocity_offset + vel_bin)
                current_velocity_bin = vel_bin

            pitch_index = pitch_or_seq - min_pitch
            tokens.append(self.note_on_offset + pitch_index)
            tokens.append(self.duration_offset + dur_bin)

        if add_eos:
            tokens.append(self.eos_id)
        return tokens

    def encode_midi_file(
        self,
        midi_path: str | Path,
        add_bos: bool = True,
        add_eos: bool = True,
        style: str | None = None,
    ) -> list[int]:
        """Load a MIDI file from disk and encode it to v3 token IDs."""
        midi = mido.MidiFile(str(midi_path))
        return self.encode_midi(midi, add_bos=add_bos, add_eos=add_eos, style=style)

    def decode_to_midi(self, token_ids: Sequence[int]) -> mido.MidiFile:
        """Decode a v3 token ID sequence into a playable Acoustic Grand Piano MidiFile.

        Schedules exact ``note_off`` ticks from ``DURATION`` tokens, prevents overlapping
        same-pitch stuck notes, gracefully handles malformed/unpaired ``NOTE_ON`` (using
        ``default_duration_ms``) or stray ``DURATION`` tokens, ignores PAD/BOS/style/length/
        profile control tokens, and stops on EOS.
        """
        midi = mido.MidiFile(ticks_per_beat=MIDI_TICKS_PER_BEAT)
        track = mido.MidiTrack()
        midi.tracks.append(track)

        track.append(mido.MetaMessage("set_tempo", tempo=MIDI_TEMPO_US_PER_BEAT, time=0))
        track.append(mido.Message("program_change", program=0, time=0))

        default_duration_ticks = self.config.default_duration_ms
        current_tick = 0
        last_emitted_tick = 0
        current_velocity = self.bin_to_velocity(self.config.num_velocity_bins // 2)
        sustain_pedal_on = False

        # Active notes map pitch -> generation note_id; off_heap stores (end_tick, pitch, note_id).
        active_note_id: dict[int, int] = {}
        off_heap: list[tuple[int, int, int]] = []
        next_note_id = 0
        pending_note: tuple[int, int, int] | None = None  # (onset_tick, pitch, velocity)

        def emit(msg: mido.Message, event_tick: int) -> None:
            nonlocal last_emitted_tick
            delta = event_tick - last_emitted_tick
            track.append(msg.copy(time=delta))
            last_emitted_tick = event_tick

        def flush_due_note_offs(up_to_tick: int) -> None:
            while off_heap and off_heap[0][0] <= up_to_tick:
                end_tick, pitch, note_id = heapq.heappop(off_heap)
                if active_note_id.get(pitch) != note_id:
                    continue
                emit(mido.Message("note_off", note=pitch, velocity=0, time=0), end_tick)
                del active_note_id[pitch]

        def flush_pending_note(duration_ticks: int) -> None:
            nonlocal pending_note, next_note_id
            if pending_note is None:
                return
            onset_tick, pitch, velocity = pending_note
            pending_note = None

            flush_due_note_offs(onset_tick)
            if pitch in active_note_id:
                emit(mido.Message("note_off", note=pitch, velocity=0, time=0), onset_tick)
                del active_note_id[pitch]

            emit(mido.Message("note_on", note=pitch, velocity=velocity, time=0), onset_tick)
            note_id = next_note_id
            next_note_id += 1
            end_tick = onset_tick + duration_ticks
            active_note_id[pitch] = note_id
            heapq.heappush(off_heap, (end_tick, pitch, note_id))

        for raw_token in token_ids:
            token_id = int(raw_token)
            if not (0 <= token_id < self.vocab_size):
                raise ValueError(f"Token ID {token_id} out of range [0, {self.vocab_size})")

            if self.is_duration_token(token_id):
                if pending_note is not None:
                    duration_ticks = self.bin_to_duration_ms(token_id - self.duration_offset)
                    flush_pending_note(duration_ticks)
                continue

            # Any non-DURATION token finalizes an unpaired NOTE_ON with default duration.
            if pending_note is not None:
                flush_pending_note(default_duration_ticks)

            if token_id in (self.pad_id, self.bos_id) or self.is_prefix_token(token_id):
                continue
            if token_id == self.eos_id:
                break

            if self.is_note_on_token(token_id):
                pitch = self.config.min_pitch + (token_id - self.note_on_offset)
                pending_note = (current_tick, pitch, current_velocity)
            elif self.is_velocity_token(token_id):
                vel_bin = token_id - self.velocity_offset
                current_velocity = self.bin_to_velocity(vel_bin)
            elif self.is_time_shift_token(token_id):
                current_tick += self.time_shift_token_to_ms(token_id)
            elif token_id == self.pedal_off_id and sustain_pedal_on:
                flush_due_note_offs(current_tick)
                emit(
                    mido.Message("control_change", control=SUSTAIN_CC, value=0, time=0),
                    current_tick,
                )
                sustain_pedal_on = False
            elif token_id == self.pedal_on_id and not sustain_pedal_on:
                flush_due_note_offs(current_tick)
                emit(
                    mido.Message("control_change", control=SUSTAIN_CC, value=127, time=0),
                    current_tick,
                )
                sustain_pedal_on = True

        # Flush any trailing unpaired NOTE_ON, then let all active notes finish cleanly.
        if pending_note is not None:
            flush_pending_note(default_duration_ticks)

        while off_heap:
            end_tick, pitch, note_id = heapq.heappop(off_heap)
            if active_note_id.get(pitch) != note_id:
                continue
            emit(mido.Message("note_off", note=pitch, velocity=0, time=0), end_tick)
            del active_note_id[pitch]

        final_tick = max(last_emitted_tick, current_tick)
        if sustain_pedal_on:
            emit(
                mido.Message("control_change", control=SUSTAIN_CC, value=0, time=0),
                final_tick,
            )

        track.append(mido.MetaMessage("end_of_track", time=final_tick - last_emitted_tick))
        return midi

    def decode_to_file(self, token_ids: Sequence[int], output_path: str | Path) -> Path:
        """Decode a token sequence and save it as a .mid file."""
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        midi = self.decode_to_midi(token_ids)
        midi.save(str(dest))
        return dest
