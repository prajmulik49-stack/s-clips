"""Step 1 tests: the analyzer finds a known pulse, and every failure mode still yields a usable map."""
import numpy as np
import pytest
import soundfile as sf

from engine.music.analysis import MusicError, analyze_music, summary


@pytest.fixture(scope="module")
def click_track(tmp_path_factory):
    """22 s of a 100 BPM kick on every beat + accented bar (downbeat) — known ground truth."""
    sr, bpm, dur = 22050, 100.0, 22.0
    y = np.zeros(int(sr * dur), np.float32)
    beat = 60 / bpm
    for k in range(int(dur / beat)):
        i = int((0.30 + k * beat) * sr)
        t = np.arange(int(0.12 * sr)) / sr
        amp = 1.0 if k % 4 == 0 else 0.55
        pulse = amp * np.sin(2 * np.pi * (60 + 90 * np.exp(-t / 0.03)) * t) * np.exp(-t / 0.06)
        y[i:i + len(t)] += pulse.astype(np.float32)[: len(y) - i]
    p = tmp_path_factory.mktemp("m") / "click.wav"
    sf.write(p, y, sr)
    return p


def test_finds_a_known_pulse_and_downbeat(click_track):
    mm = analyze_music(click_track, use_whisper=False, cache=False, log=lambda *a: None)
    ibi = np.median(np.diff(mm.beatmap.beats))
    assert ibi == pytest.approx(0.6, abs=0.01)
    # beats sit on the true click times (0.30 + 0.6k) to within ~30 ms
    true = 0.30 + 0.6 * np.arange(30)
    err = [np.min(np.abs(true - b)) for b in mm.beatmap.beats[:25]]
    assert np.median(err) < 0.03
    # the accented click is the downbeat: its time is a bar start
    assert np.min(np.abs(mm.beatmap.bar_starts[:3] - 0.30)) < 0.05 or \
        np.min(np.abs((mm.beatmap.bar_starts[0] - 0.30) % 2.4)) < 0.05
    assert not mm.fallbacks and mm.drift_pct < 3
    assert len(mm.energy) >= 22 * 30 - 2 and mm.sections and "tempo" in summary(mm)


def test_corrupt_file_raises_a_clean_musicerror_and_never_invents_music(tmp_path):
    bad = tmp_path / "broken.mp3"
    bad.write_bytes(b"\x00\x01not audio at all" * 50)
    with pytest.raises(MusicError):
        analyze_music(bad, use_whisper=False, cache=False, log=lambda *a: None)


def test_missing_and_none_raise_musicerror(tmp_path):
    with pytest.raises(MusicError):
        analyze_music(tmp_path / "nope.mp3", use_whisper=False, cache=False)
    with pytest.raises(MusicError):
        analyze_music(None, use_whisper=False, cache=False)


def test_too_short_song_raises(tmp_path):
    p = tmp_path / "short.wav"
    sf.write(p, np.zeros(22050 * 2, np.float32), 22050)
    with pytest.raises(MusicError):
        analyze_music(p, use_whisper=False, cache=False)


def test_fallback_1_silence_does_not_crash(tmp_path):
    p = tmp_path / "silence.wav"
    sf.write(p, np.zeros(22050 * 8, np.float32), 22050)
    mm = analyze_music(p, use_whisper=False, cache=False, log=lambda *a: None)
    assert any("fallback 1" in f for f in mm.fallbacks)
    assert len(mm.beatmap.beats) >= 8
