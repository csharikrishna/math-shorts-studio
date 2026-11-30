"""Conversational and Socratic dialogue orchestration adapted from Podcastfy patterns."""

from __future__ import annotations

import re
import os
from dataclasses import dataclass

from studio.creative.models import NarrationMode, SpeakerRole


@dataclass(frozen=True)
class SpeakerIdentity:
    role: SpeakerRole
    label: str
    kokoro_voice: str
    edge_voice: str
    rate: str = "-4%"


@dataclass(frozen=True)
class DialogueProfile:
    mode: NarrationMode
    description: str
    speakers: tuple[SpeakerIdentity, ...]
    prompt_rules: str
    max_turn_words: int = 38


DIALOGUE_PROFILES: dict[NarrationMode, DialogueProfile] = {
    "single_educator": DialogueProfile(
        mode="single_educator",
        description="Single warm, curious educator walking through concrete intuition to mechanism.",
        speakers=(SpeakerIdentity("narrator", "Educator", "am_michael", "en-US-AndrewNeural", "-4%"),),
        prompt_rules=(
            "Single speaker (`speaker='narrator'`). Speak directly to a curious listener without greetings "
            "or dramatic cliches. Explain WHY every step follows from the visual state."
        ),
        max_turn_words=45,
    ),
    "conversational_explainer": DialogueProfile(
        mode="conversational_explainer",
        description="Accessible narrator explaining with concrete relatable everyday framing.",
        speakers=(SpeakerIdentity("educator", "Explainer", "af_bella", "en-US-EmmaNeural", "-3%"),),
        prompt_rules=(
            "Single speaker (`speaker='educator'`). Crisp conversational phrasing, active verbs, zero textbook stiffness."
        ),
        max_turn_words=40,
    ),
    "socratic": DialogueProfile(
        mode="socratic",
        description="Teacher and thoughtful learner resolving genuine misconceptions step by step.",
        speakers=(
            SpeakerIdentity("educator", "Teacher", "am_michael", "en-US-AndrewNeural", "-4%"),
            SpeakerIdentity("learner", "Learner", "af_bella", "en-US-AvaNeural", "-2%"),
        ),
        prompt_rules=(
            "Alternating `educator` and `learner` turns. Learner raises specific mathematical doubts or wrong guesses "
            "(NEVER empty 'Great question!' or 'Totally!'). Educator answers through visual actions and concrete numbers."
        ),
        max_turn_words=34,
    ),
    "discussion": DialogueProfile(
        mode="discussion",
        description="Two analytical peers examining multiple interpretations and edge cases.",
        speakers=(
            SpeakerIdentity("host_a", "Host A", "am_michael", "en-US-AndrewNeural", "-4%"),
            SpeakerIdentity("host_b", "Host B", "bm_george", "en-GB-RyanNeural", "-3%"),
        ),
        prompt_rules=(
            "Two-person analytical discussion (`host_a` and `host_b`). Zero small-talk greetings, zero artificial agreement; "
            "each turn advances the mathematical derivation, tests an assumption, or contrasts perspectives."
        ),
        max_turn_words=36,
    ),
    "documentary": DialogueProfile(
        mode="documentary",
        description="Measured documentary narrator suited for conceptual long-form arcs.",
        speakers=(SpeakerIdentity("narrator", "Narrator", "bm_george", "en-US-AndrewNeural", "-5%"),),
        prompt_rules=(
            "Single documentary narrator (`speaker='narrator'`). Clear rhetorical cadence with earned pauses between scenes; "
            "never melodramatic or vague."
        ),
        max_turn_words=48,
    ),
    "technical_instructor": DialogueProfile(
        mode="technical_instructor",
        description="Precise technical instructor highlighting invariants, assumptions, and derivations.",
        speakers=(SpeakerIdentity("educator", "Instructor", "am_adam", "en-US-BrianNeural", "-3%"),),
        prompt_rules=(
            "Single speaker (`speaker='educator'`). State assumptions explicitly, connect each formula symbol to visual objects."
        ),
        max_turn_words=44,
    ),
}

BANNED_CLICHES: tuple[str, ...] = (
    "welcome to a mathematical journey",
    "welcome to this episode",
    "welcome to the channel",
    "unlocking profound",
    "mathematical relationships that last forever",
    "game-changer",
    "revolutionize",
    "unlock the secret",
    "great question",
    "that's a fantastic point",
    "i couldn't agree more",
    "stay tuned",
    "after a quick break",
    "let's dive right in",
    "without further ado",
    "treacherous mountain range",
    "beautifully illustrating",
)

_SCRATCHPAD_RE = re.compile(r"```(?:scratchpad|plaintext)?.*?```|\[(?:pause|chuckle|laughs?|sighs?|music).*?\]", re.I | re.S)
_RAW_IDENT_RE = re.compile(r"\b[a-zA-Z]+_[a-zA-Z0-9_]+\b")


def detect_banned_cliches(text: str) -> list[str]:
    low = text.lower()
    return [phrase for phrase in BANNED_CLICHES if phrase in low]


def detect_unpronounced_identifiers(text: str) -> list[str]:
    """Detect raw code/underscore tokens like x_dot or mat_a in spoken prose (excluding bookmarks)."""
    from studio.audio.tts import BOOKMARK_RE

    stripped = BOOKMARK_RE.sub(" ", text)
    return sorted(set(_RAW_IDENT_RE.findall(stripped)))


def detect_narrative_anti_patterns(beats: list[object]) -> list[str]:
    """Check sequence of beats for repeated formulaic phrasing or abrupt transition overuse."""
    issues: list[str] = []
    seen_openings: list[str] = []
    for idx, b in enumerate(beats, 1):
        txt = (b if isinstance(b, str) else str(getattr(b, "spoken_text", "") or getattr(b, "narration", ""))).strip()
        words = txt.lower().split()
        if len(words) >= 5:
            stem = " ".join(words[:5])
            if stem in seen_openings:
                issues.append(f"beat {idx}: repeats identical 5-word opening stem {stem!r}; vary natural transitions.")
            seen_openings.append(stem)
        raw_ids = detect_unpronounced_identifiers(txt)
        if raw_ids:
            issues.append(f"beat {idx}: contains raw code/underscore identifier(s) {raw_ids} in spoken text; write speakable words (e.g. 'x dot').")
    return issues


def clean_spoken_text(text: str) -> str:
    """Strip scratchpad/stage tags cleanly while keeping *emphasis* and <bookmark/> cues."""
    out = _SCRATCHPAD_RE.sub(" ", text)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


def format_dialogue_instructions(mode: NarrationMode) -> str:
    prof = DIALOGUE_PROFILES.get(mode, DIALOGUE_PROFILES["single_educator"])
    sp_desc = ", ".join(f"{s.role} ({s.label})" for s in prof.speakers)
    return (
        f"NARRATION MODE: {prof.mode} — {prof.description}\n"
        f"ALLOWED SPEAKERS: {sp_desc}\n"
        f"DIALOGUE RULES: {prof.prompt_rules}\n"
        f"ANTI-FILLER POLICY: Never use greetings, host banter, empty agreement, or phrases like: "
        + "; ".join(f'"{c}"' for c in BANNED_CLICHES[:8])
    )


def is_kokoro_voice(value: str | None) -> bool:
    """Recognize Kokoro English voice identifiers, not Edge neural voice names."""
    return isinstance(value, str) and re.fullmatch(r"[ab][fm]_[a-z0-9_]+", value) is not None


def resolve_speaker_voices(
    narration_mode: NarrationMode | str = "single_educator",
    voice_override: str | None = None,
) -> dict[str, tuple[str, str]]:
    """Build case-insensitive speaker->(kokoro_voice, edge_voice) mapping without clobbering across profiles.

    Earlier code iterated every DialogueProfile blindly into one dict, overwriting
    `single_educator`/`socratic` voices with later profiles (`documentary`/`technical_instructor`).
    """
    prof = DIALOGUE_PROFILES.get(narration_mode, DIALOGUE_PROFILES["single_educator"])  # type: ignore[arg-type]
    kokoro_override = voice_override if is_kokoro_voice(voice_override) else os.environ.get("STUDIO_KOKORO_VOICE")
    if kokoro_override and not is_kokoro_voice(kokoro_override):
        raise ValueError("STUDIO_KOKORO_VOICE must be an English Kokoro voice ID, e.g. af_heart.")
    edge_override = None if is_kokoro_voice(voice_override) else voice_override
    mapping: dict[str, tuple[str, str]] = {}
    # Seed lower-priority fallbacks first, then overlay the active profile's speakers cleanly
    for fallback_prof in DIALOGUE_PROFILES.values():
        for sp in fallback_prof.speakers:
            key = sp.role.lower()
            if key not in mapping:
                mapping[key] = (sp.kokoro_voice, sp.edge_voice)
                mapping[sp.role] = (sp.kokoro_voice, sp.edge_voice)
    for sp in prof.speakers:
        pair = (kokoro_override or sp.kokoro_voice, edge_override or sp.edge_voice)
        mapping[sp.role.lower()] = pair
        mapping[sp.role] = pair
        if sp.label:
            mapping[sp.label.lower()] = pair
    # Normalize common narrator synonyms cleanly without falling back to wrong profile
    default_pair = (kokoro_override or prof.speakers[0].kokoro_voice, edge_override or prof.speakers[0].edge_voice) if prof.speakers else (kokoro_override or "am_michael", edge_override or "en-US-AndrewNeural")
    for alias in ("narrator", "host", "default"):
        if alias not in mapping or kokoro_override:
            mapping[alias] = default_pair
    return mapping


def merge_consecutive_speaker_turns(turns: list[tuple[SpeakerRole, str]]) -> list[tuple[SpeakerRole, str]]:
    """Reconcile consecutive identical speaker turns cleanly (adapted from Podcastfy alternation guard)."""
    merged: list[tuple[SpeakerRole, str]] = []
    for role, text in turns:
        cleaned = clean_spoken_text(text)
        if not cleaned:
            continue
        if merged and merged[-1][0] == role:
            prev_role, prev_text = merged[-1]
            merged[-1] = (prev_role, f"{prev_text} {cleaned}".strip())
        else:
            merged.append((role, cleaned))
    return merged
