"""One DashScope output format for calls and recorded replies."""

SAMPLE_RATE = 24_000


def output_audio_config(voice_id: str) -> dict:
    if not voice_id.strip():
        raise ValueError("Missing voice identity")
    return {"voice": voice_id, "format": {"type": "pcm", "sample_rate": SAMPLE_RATE}}


def validate_output_session(session: dict, voice_id: str) -> None:
    """Accept partial acknowledgements, never an explicitly different speaker/format."""
    output = (session.get("audio") or {}).get("output") or {}
    # The nested field takes precedence over the legacy session.voice.
    actual = output.get("voice", session.get("voice", voice_id))
    if actual != voice_id:
        raise ValueError("Unexpected output voice")
    fmt = output.get("format") or {}
    if (fmt.get("type", "pcm") != "pcm" or fmt.get("sample_rate", SAMPLE_RATE) != SAMPLE_RATE
            or fmt.get("channels", 1) != 1 or fmt.get("sample_format", "s16le") != "s16le"):
        raise ValueError("Unexpected output audio format")
