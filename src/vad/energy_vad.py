import numpy as np


def detect_speech(
    audio,
    sample_rate=16000,
    threshold_db=-40,
    frame_duration_ms=30,
    merge_gap_seconds=0.3,
    max_chunk_seconds=30
):
    """
    Energy-based VAD.

    Returns speech intervals as dictionaries containing
    start and end times in seconds.
    """
    frame_size = int(sample_rate * frame_duration_ms / 1000)

    if frame_size <= 0:
        raise ValueError("Invalid frame duration.")

    intervals = []
    active_start = None

    for start in range(0, len(audio), frame_size):
        frame = audio[start:start + frame_size]

        if len(frame) == 0:
            continue

        rms = np.sqrt(np.mean(frame ** 2))
        energy_db = 20 * np.log10(max(rms, 1e-10))

        frame_start = start / sample_rate
        frame_end = min((start + len(frame)) / sample_rate,
                        len(audio) / sample_rate)

        if energy_db >= threshold_db:
            if active_start is None:
                active_start = frame_start
            active_end = frame_end
        elif active_start is not None:
            intervals.append((active_start, active_end))
            active_start = None

    if active_start is not None:
        intervals.append((active_start, len(audio) / sample_rate))

    # Merge nearby speech intervals
    merged = []

    for start, end in intervals:
        if merged and start - merged[-1][1] <= merge_gap_seconds:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    # Split intervals into chunks of at most 30 seconds
    chunks = []

    for start, end in merged:
        current = start

        while current < end:
            chunk_end = min(current + max_chunk_seconds, end)

            chunks.append({
                "start": round(current, 3),
                "end": round(chunk_end, 3)
            })

            current = chunk_end

    return chunks
