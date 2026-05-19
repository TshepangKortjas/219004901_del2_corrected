"""Formatting helpers."""

def seconds_to_mmss(seconds: float) -> str:
    seconds = max(0, int(round(float(seconds))))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def format_segment(segment) -> str:
    start, end, score = segment
    return f"{seconds_to_mmss(start)} - {seconds_to_mmss(end)} (score={score:.3f})"
