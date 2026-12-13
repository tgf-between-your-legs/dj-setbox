"""Tier-2 local audio + synced-lyric deep analysis, wordplay matcher, and transition WAV previewer.

Works in two seamless modes:
1. Local audio files (.wav via stdlib `wave`; .mp3/.flac/.m4a/.aac via `miniaudio`, `ffmpeg`, or
   Windows Media Foundation `mfreadwrite.dll` when on Windows): extracts per-section 12-bin
   chromagrams & true harmonic keys, sub-bass fundamental pitch (Hz), loudness, and renders
   pitch-locked (phase-vocoder) + EQ/FX-choreographed `.wav` transition previews.
2. Streamed / missing-file fallback: fetches time-synced lyrics via LRCLIB (optional) and renders
   an ANLZ-sonified `.wav` transition preview from the 150 fps 3-band waveform, beat grid, vocal
   envelope, and Camelot harmony so every transition can still be heard before opening rekordbox.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .. import rbcore
from .features import EMO_VALENCE, MIC_KICK, MIC_SNARE, MIC_SUB, ROW_VOCAL, TrackFeatures

DEEP_VERSION = 2
PREVIEW_SR = 22050
LAST_DECODE_ERRORS: dict[str, str] = {}

NOTE_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_KEY_TO_SEMI = {
    "C": 0, "B#": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "Fb": 4,
    "F": 5, "E#": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11,
}
# Krumhansl-Kessler / EDM-weighted tonic+fifth+third key templates
_MAJOR_PROFILE = np.array([6.5, 2.1, 3.4, 2.2, 4.8, 4.0, 2.3, 5.8, 2.2, 3.6, 2.3, 3.0])
_MINOR_PROFILE = np.array([6.6, 2.4, 3.5, 5.4, 2.3, 3.6, 2.4, 5.7, 4.0, 2.5, 4.3, 2.8])

_STOPWORDS = {
    "the", "and", "you", "for", "that", "with", "this", "your", "are", "all", "can", "out", "now",
    "just", "like", "know", "got", "get", "let", "me", "my", "we", "it", "in", "on", "to", "of",
    "yeah", "oh", "ooh", "uh", "ah", "na", "la", "hey", "baby", "wanna", "gonna", "dont", "im",
    "official", "video", "music", "audio", "lyric", "lyrics", "remix", "edit", "flip", "bootleg",
    "vip", "feat", "prod", "version", "extended", "original", "club", "unreleased", "live",
    "cause", "cuz", "make", "take", "made", "took", "found", "need", "want", "feel", "from",
    "when", "what", "where", "who", "how", "into", "over", "back", "down", "away", "around",
    "never", "ever", "more", "some", "only", "been", "have", "will", "would", "could", "should",
    "tell", "come", "came", "here", "there", "them", "they", "their", "give", "gave", "keep",
}


def is_local_audio(folder_path: Optional[str]) -> bool:
    if not folder_path:
        return False
    if ":" in folder_path and "/" not in folder_path.split(":", 1)[0] and "\\" not in folder_path[:3]:
        if len(folder_path.split(":", 1)[0]) > 1:
            return False
    return Path(folder_path).is_file()


def _read_wav(path: Path, target_sr: int = PREVIEW_SR, start_sec: float = 0.0,
              duration_sec: Optional[float] = None) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n_total = wf.getnframes()
        f0 = min(n_total, max(0, int(start_sec * sr)))
        wf.setpos(f0)
        n_read = n_total - f0 if duration_sec is None else min(n_total - f0, int(duration_sec * sr))
        raw = wf.readframes(max(0, n_read))
    if not raw:
        return np.zeros(0, dtype=np.float32), target_sr
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        x = signed.astype(np.float32) / 8388608.0
    else:
        raise ValueError(f"unsupported WAV sample width: {sw}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != target_sr and len(x) > 1:
        n_out = max(1, int(round(len(x) * target_sr / sr)))
        x = np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)
    return x, target_sr


def _decode_ffmpeg(path: Path, target_sr: int, start_sec: float, duration_sec: Optional[float]) -> Optional[np.ndarray]:
    ff = os.environ.get("RBMCP_FFMPEG") or shutil.which("ffmpeg")
    if not ff:
        return None
    cmd = [ff, "-v", "error"]
    if start_sec > 0:
        cmd += ["-ss", f"{start_sec:.3f}"]
    cmd += ["-i", str(path)]
    if duration_sec is not None:
        cmd += ["-t", f"{duration_sec:.3f}"]
    cmd += ["-ac", "1", "-ar", str(target_sr), "-f", "s16le", "-"]
    try:
        res = subprocess.run(cmd, capture_output=True, check=True, timeout=30)
        return np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        return None


def _decode_pyav(path: Path, target_sr: int, start_sec: float, duration_sec: Optional[float]) -> Optional[np.ndarray]:
    """Fast in-process FFmpeg (PyAV) decoder with container seeking for MP3/M4A/AAC/FLAC/MP4/OPUS."""
    try:
        import av  # type: ignore
        with av.open(str(path)) as container:
            if not container.streams.audio:
                return None
            stream = container.streams.audio[0]
            if start_sec > 0.5 and stream.time_base is not None:
                container.seek(max(0, int((start_sec - 0.25) / float(stream.time_base))),
                               any_frame=False, backward=True, stream=stream)
            resampler = av.AudioResampler(format="s16", layout="mono", rate=target_sr)
            chunks: list[np.ndarray] = []
            got_samples = 0
            max_samples = int((duration_sec + 0.5) * target_sr) if duration_sec is not None else None
            skip_remaining = int(start_sec * target_sr) if start_sec <= 0.5 else 0
            first_pts_adjusted = start_sec <= 0.5
            for frame in container.decode(stream):
                if not first_pts_adjusted and frame.pts is not None and frame.time_base is not None:
                    f_sec = float(frame.pts * frame.time_base)
                    skip_remaining = max(0, int(round((start_sec - f_sec) * target_sr)))
                    first_pts_adjusted = True
                for out_f in resampler.resample(frame):
                    arr = out_f.to_ndarray().reshape(-1).astype(np.float32) / 32768.0
                    if skip_remaining > 0:
                        if skip_remaining >= len(arr):
                            skip_remaining -= len(arr)
                            continue
                        arr = arr[skip_remaining:]
                        skip_remaining = 0
                    if len(arr):
                        chunks.append(arr)
                        got_samples += len(arr)
                if max_samples is not None and got_samples >= max_samples:
                    break
            for out_f in resampler.resample(None):
                arr = out_f.to_ndarray().reshape(-1).astype(np.float32) / 32768.0
                if len(arr):
                    chunks.append(arr)
            if not chunks:
                return None
            out = np.concatenate(chunks)
            if duration_sec is not None:
                out = out[:int(duration_sec * target_sr)]
            return out
    except Exception as exc:
        LAST_DECODE_ERRORS["pyav"] = f"{type(exc).__name__}: {exc}"
        return None


def _decode_miniaudio(path: Path, target_sr: int, start_sec: float, duration_sec: Optional[float]) -> Optional[np.ndarray]:
    try:
        import miniaudio  # type: ignore
        dec = miniaudio.decode_file(str(path), output_format=miniaudio.SampleFormat.SIGNED16,
                                    nchannels=1, sample_rate=target_sr)
        x = np.frombuffer(dec.samples, dtype=np.int16).astype(np.float32) / 32768.0
        i0 = int(start_sec * target_sr)
        i1 = len(x) if duration_sec is None else min(len(x), i0 + int(duration_sec * target_sr))
        return x[i0:i1]
    except Exception as exc:
        LAST_DECODE_ERRORS["miniaudio"] = f"{type(exc).__name__}: {exc}"
        return None


def _decode_windows_mf(path: Path, target_sr: int, start_sec: float, duration_sec: Optional[float]) -> Optional[np.ndarray]:
    """Zero-dependency Windows Media Foundation PCM decoder for MP3/M4A/AAC/FLAC."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import POINTER, byref, c_int64, c_uint32, c_ulong, c_void_p, c_wchar_p

        class GUID(ctypes.Structure):
            _fields_ = [("Data1", c_uint32), ("Data2", ctypes.c_uint16),
                        ("Data3", ctypes.c_uint16), ("Data4", ctypes.c_ubyte * 8)]

            @classmethod
            def parse(cls, s: str) -> "GUID":
                import uuid
                u = uuid.UUID(s)
                b = u.bytes_le
                g = cls()
                ctypes.memmove(byref(g), b, 16)
                return g

        MF_VERSION = 0x00020070
        MF_SOURCE_READER_FIRST_AUDIO_STREAM = 0xFFFFFFFC
        MFMediaType_Audio = GUID.parse("73647561-0000-0010-8000-00AA00389B71")
        MFAudioFormat_PCM = GUID.parse("00000001-0000-0010-8000-00AA00389B71")
        MFAudioFormat_Float = GUID.parse("00000003-0000-0010-8000-00AA00389B71")
        MF_MT_MAJOR_TYPE = GUID.parse("48eba18e-f8c9-4687-bf11-0a74c9f96a8f")
        MF_MT_SUBTYPE = GUID.parse("f7e34c9a-42e8-4714-b74b-cb29d72c35e5")
        MF_MT_AUDIO_NUM_CHANNELS = GUID.parse("37e48bf5-645e-4c5b-89de-ada9e29b696a")
        MF_MT_AUDIO_SAMPLES_PER_SECOND = GUID.parse("5faeeae7-0290-4c31-9e8a-c534f68d9dba")
        MF_MT_AUDIO_BITS_PER_SAMPLE = GUID.parse("f2deb57f-40fa-4764-aa33-ed4f2d1ff669")

        ole32 = ctypes.windll.ole32
        mfplat = ctypes.windll.mfplat
        mfread = ctypes.windll.mfreadwrite
        ole32.CoInitializeEx(None, 0)
        if mfplat.MFStartup(MF_VERSION, 0) != 0:
            return None

        def vcall(ptr: c_void_p, idx: int, restype, *argtypes):
            vtbl = ctypes.cast(ptr, POINTER(POINTER(c_void_p))).contents
            fn = ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)(vtbl[idx])
            return fn

        reader = c_void_p()
        if mfread.MFCreateSourceReaderFromURL(c_wchar_p(str(path.resolve())), None, byref(reader)) != 0:
            return None

        # Negotiate uncompressed audio: try IEEE Float32 first, then PCM16
        use_float = False
        hr = -1
        for want_float, sub_guid in ((True, MFAudioFormat_Float), (False, MFAudioFormat_PCM)):
            mt = c_void_p()
            mfplat.MFCreateMediaType(byref(mt))
            # IMFAttributes vtable: GetUINT32=7, SetUINT32=21, SetGUID=24; IUnknown::Release=2
            vcall(mt, 24, ctypes.HRESULT, POINTER(GUID), POINTER(GUID))(mt, byref(MF_MT_MAJOR_TYPE), byref(MFMediaType_Audio))
            vcall(mt, 24, ctypes.HRESULT, POINTER(GUID), POINTER(GUID))(mt, byref(MF_MT_SUBTYPE), byref(sub_guid))
            hr = vcall(reader, 7, ctypes.HRESULT, c_uint32, c_void_p, c_void_p)(
                reader, MF_SOURCE_READER_FIRST_AUDIO_STREAM, None, mt)
            vcall(mt, 2, c_ulong)(mt)
            if hr == 0:
                use_float = want_float
                break
        if hr != 0:
            vcall(reader, 2, c_ulong)(reader)
            return None

        actual_mt = c_void_p()
        vcall(reader, 6, ctypes.HRESULT, c_uint32, POINTER(c_void_p))(
            reader, MF_SOURCE_READER_FIRST_AUDIO_STREAM, byref(actual_mt))
        ch = c_uint32(2); sr = c_uint32(44100); bps = c_uint32(32 if use_float else 16)
        vcall(actual_mt, 7, ctypes.HRESULT, POINTER(GUID), POINTER(c_uint32))(actual_mt, byref(MF_MT_AUDIO_NUM_CHANNELS), byref(ch))
        vcall(actual_mt, 7, ctypes.HRESULT, POINTER(GUID), POINTER(c_uint32))(actual_mt, byref(MF_MT_AUDIO_SAMPLES_PER_SECOND), byref(sr))
        vcall(actual_mt, 7, ctypes.HRESULT, POINTER(GUID), POINTER(c_uint32))(actual_mt, byref(MF_MT_AUDIO_BITS_PER_SAMPLE), byref(bps))
        vcall(actual_mt, 2, c_ulong)(actual_mt)

        if start_sec > 0.05:
            class PROPVARIANT(ctypes.Structure):
                _fields_ = [("vt", ctypes.c_ushort), ("r1", ctypes.c_ushort), ("r2", ctypes.c_ushort),
                            ("r3", ctypes.c_ushort), ("hns", c_int64), ("pad", c_int64)]
            pv = PROPVARIANT(vt=20, hns=int(start_sec * 10_000_000))
            empty_guid = GUID()
            vcall(reader, 8, ctypes.HRESULT, POINTER(GUID), POINTER(PROPVARIANT))(reader, byref(empty_guid), byref(pv))

        bytes_per_sample = max(2, int(bps.value) // 8)
        chunks: list[bytes] = []
        max_samples = int((duration_sec + 0.5) * sr.value * max(1, ch.value)) if duration_sec else None
        got_samples = 0
        read_fn = vcall(reader, 9, ctypes.HRESULT, c_uint32, c_uint32, POINTER(c_uint32),
                        POINTER(c_uint32), POINTER(c_int64), POINTER(c_void_p))
        while True:
            actual_idx = c_uint32(); flags = c_uint32(); ts = c_int64(); sample = c_void_p()
            if read_fn(reader, MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, byref(actual_idx),
                       byref(flags), byref(ts), byref(sample)) != 0:
                break
            if flags.value & 2:  # MF_SOURCE_READERF_ENDOFSTREAM
                if sample.value:
                    vcall(sample, 2, c_ulong)(sample)
                break
            if sample.value:
                buf = c_void_p()
                if vcall(sample, 12, ctypes.HRESULT, POINTER(c_void_p))(sample, byref(buf)) == 0 and buf.value:
                    data_ptr = c_void_p(); max_len = c_uint32(); cur_len = c_uint32()
                    if vcall(buf, 3, ctypes.HRESULT, POINTER(c_void_p), POINTER(c_uint32), POINTER(c_uint32))(
                            buf, byref(data_ptr), byref(max_len), byref(cur_len)) == 0 and cur_len.value > 0:
                        chunks.append(ctypes.string_at(data_ptr.value, cur_len.value))
                        got_samples += cur_len.value // bytes_per_sample
                        vcall(buf, 4, ctypes.HRESULT)(buf)
                    vcall(buf, 2, c_ulong)(buf)
                vcall(sample, 2, c_ulong)(sample)
            if max_samples and got_samples >= max_samples:
                break
        vcall(reader, 2, c_ulong)(reader)
        if not chunks:
            return None
        raw_bytes = b"".join(chunks)
        if use_float:
            pcm = np.frombuffer(raw_bytes[:len(raw_bytes) // 4 * 4], dtype=np.float32).copy()
        elif bytes_per_sample == 4:
            pcm = np.frombuffer(raw_bytes[:len(raw_bytes) // 4 * 4], dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            pcm = np.frombuffer(raw_bytes[:len(raw_bytes) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
        nch = max(1, int(ch.value))
        if nch > 1:
            pcm = pcm[:len(pcm) // nch * nch].reshape(-1, nch).mean(axis=1)
        if sr.value != target_sr and len(pcm) > 1:
            n_out = max(1, int(round(len(pcm) * target_sr / sr.value)))
            pcm = np.interp(np.linspace(0, len(pcm) - 1, n_out), np.arange(len(pcm)), pcm).astype(np.float32)
        if duration_sec is not None:
            pcm = pcm[:int(duration_sec * target_sr)]
        return pcm
    except Exception as exc:
        LAST_DECODE_ERRORS["windows_mf"] = f"{type(exc).__name__}: {exc}"
        return None


def decode_audio_mono(path: str | Path, target_sr: int = PREVIEW_SR, start_sec: float = 0.0,
                      duration_sec: Optional[float] = None) -> Optional[np.ndarray]:
    """Decode local audio slice to mono float32 [-1, 1] at `target_sr`, or None if unavailable."""
    p = Path(path)
    if not p.is_file():
        return None
    if p.suffix.lower() == ".wav":
        try:
            x, _ = _read_wav(p, target_sr, start_sec, duration_sec)
            return x
        except Exception:
            pass
    # Prefer PyAV when seeking into the middle of a file (avoids full-file decode), else miniaudio/PyAV/ffmpeg/MF
    loaders = (_decode_pyav, _decode_miniaudio, _decode_ffmpeg, _decode_windows_mf) if start_sec > 0.5 else (
        _decode_miniaudio, _decode_pyav, _decode_ffmpeg, _decode_windows_mf
    )
    for loader in loaders:
        out = loader(p, target_sr, start_sec, duration_sec)
        if out is not None and len(out) > 0:
            return out
    return None


# ----------------------------------------------------------------------------- Tier-2 harmonic & sub-bass analysis
def _chroma_and_sub(samples: np.ndarray, sr: int, f: TrackFeatures) -> dict[str, Any]:
    """Compute per-bar 12-bin chromagram, sectional keys, sub-bass root Hz, and spectral centroid."""
    n_fft = 4096
    hop = 2048
    if len(samples) < n_fft:
        return {}
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    # Precompute bin -> pitch class (0=C .. 11=B) in musical harmonic range 65..2200 Hz
    valid = (freqs >= 65.0) & (freqs <= 2200.0)
    midi = np.zeros_like(freqs)
    midi[valid] = 69.0 + 12.0 * np.log2(freqs[valid] / 440.0)
    pc = np.round(midi).astype(int) % 12

    n_frames = 1 + (len(samples) - n_fft) // hop
    chroma_frames = np.zeros((n_frames, 12), float)
    centroids = np.zeros(n_frames, float)
    for idx in range(n_frames):
        seg = samples[idx * hop:idx * hop + n_fft] * win
        mag = np.abs(np.fft.rfft(seg))
        tot = float(mag.sum()) or 1.0
        centroids[idx] = float((freqs * mag).sum() / tot)
        v_mag = mag[valid] ** 1.5
        for c in range(12):
            chroma_frames[idx, c] = float(v_mag[pc[valid] == c].sum())

    def estimate_key(ch_vec: np.ndarray) -> tuple[Optional[str], Optional[str], float]:
        s = float(ch_vec.sum())
        if s <= 1e-8:
            return None, None, 0.0
        v = ch_vec / np.linalg.norm(ch_vec)
        best = (-1.0, "Am", 0.0)
        scores = []
        for root in range(12):
            maj = np.roll(_MAJOR_PROFILE, root); maj = maj / np.linalg.norm(maj)
            min_ = np.roll(_MINOR_PROFILE, root); min_ = min_ / np.linalg.norm(min_)
            smaj = float(np.dot(v, maj))
            smin = float(np.dot(v, min_))
            scores.extend([smaj, smin])
            if smaj > best[0]:
                best = (smaj, NOTE_NAMES[root], smaj)
            if smin > best[0]:
                best = (smin, f"{NOTE_NAMES[root]}m", smin)
        srt = sorted(scores, reverse=True)
        conf = float(np.clip((srt[0] - srt[1]) * 4.5 + 0.35, 0.0, 1.0)) if len(srt) > 1 else 0.5
        return best[1], rbcore.camelot(best[1]), round(conf, 2)

    overall_key, overall_cam, overall_conf = estimate_key(chroma_frames.mean(0))
    sec_keys = []
    for sec in f.edm_sections:
        t0 = f.time_at(sec["from_bar"]) or 0.0
        t1 = f.time_at(min(f.n_bars, sec["to_bar"])) or f.length
        i0 = max(0, int(t0 * sr / hop))
        i1 = min(n_frames, max(i0 + 1, int(t1 * sr / hop)))
        if sec["bars"] >= 4 and i1 > i0:
            k_nm, k_cm, conf = estimate_key(chroma_frames[i0:i1].mean(0))
            if k_cm:
                sec_keys.append({"from_bar": sec["from_bar"], "to_bar": sec["to_bar"],
                                 "role": sec["role"], "key": k_nm, "camelot": k_cm, "confidence": conf})

    # Sub-bass fundamental frequency (36..125 Hz) over loudest drop bars
    sub_hz = None; sub_note = None
    drop_bars = [b for b in range(1, f.n_bars + 1) if f.role(b).startswith("drop_")]
    if drop_bars:
        t0 = f.time_at(drop_bars[0]) or 0.0
        t1 = f.time_at(min(f.n_bars, drop_bars[0] + 8)) or (t0 + 8.0)
        s0, s1 = int(t0 * sr), min(len(samples), int(t1 * sr))
        if s1 - s0 >= 8192:
            n_sub = 8192
            f_sub = np.fft.rfftfreq(n_sub, 1.0 / sr)
            mask = (f_sub >= 36.0) & (f_sub <= 125.0)
            acc = np.zeros(mask.sum(), float)
            for p in range(s0, s1 - n_sub, n_sub // 2):
                acc += np.abs(np.fft.rfft(samples[p:p + n_sub] * np.hanning(n_sub)))[mask]
            if acc.max() > 0:
                sub_hz = round(float(f_sub[mask][int(np.argmax(acc))]), 1)
                m_note = int(round(69.0 + 12.0 * math.log2(sub_hz / 440.0)))
                sub_note = NOTE_NAMES[m_note % 12]

    rms = float(np.sqrt(np.mean(samples ** 2)) + 1e-9)
    rms_db = round(20.0 * math.log10(rms), 1)
    return {
        "overall_key": overall_key, "overall_camelot": overall_cam, "key_confidence": overall_conf,
        "section_keys": sec_keys,
        "sub_hz": sub_hz, "sub_note": sub_note,
        "centroid_hz": round(float(np.median(centroids)), 0),
        "rms_db": rms_db,
    }


# ----------------------------------------------------------------------------- Synced lyrics & wordplay
_LRC_RE = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]\s*(.*)")


def parse_lrc(lrc_text: str) -> list[tuple[float, str]]:
    """Parse `[mm:ss.xx] line` synced lyrics into sorted `(sec, text)` tuples."""
    lines = []
    for raw in (lrc_text or "").splitlines():
        m = _LRC_RE.match(raw.strip())
        if not m:
            continue
        sec = int(m.group(1)) * 60.0 + float(m.group(2))
        txt = m.group(3).strip()
        if txt:
            lines.append((round(sec, 3), txt))
    lines.sort(key=lambda x: x[0])
    return lines


_UPLOAD_NOISE_RE = re.compile(
    r"(?i)[\(\[\{][^\)\]\}]*\b("
    r"official|music\s*video|lyric\s*video|lyrics?|audio|visualizer|performance|dance\s*practice|"
    r"m\s*/\s*v|mv|4k|hd|hq|free\s*dl|free\s*download|out\s*now|prod\.?|feat\.?|ft\.?"
    r")\b[^\)\]\}]*[\)\]\}]"
)
_MODIFIED_RE = re.compile(
    r"(?i)\b(remix|bootleg|vip|flip|mashup|edit|radio\s*edit|extended|club\s*mix|m\s*/\s*v|music\s*video)\b"
)
_MOD_TAG_STRIP_RE = re.compile(
    r"(?i)[\(\[\{][^\)\]\}]*\b(remix|bootleg|vip|flip|mashup|edit|extended|club\s*mix|original\s*mix|instrumental)\b[^\)\]\}]*[\)\]\}]"
)
_CHANNEL_NOISE_RE = re.compile(
    r"(?i)\b(hybe\s*labels|smtown|jyp\s*entertainment|yg\s*entertainment|1thek|stone\s*music|starship|"
    r"vevo|official\s*channel|records|recordings)\b|\s*-\s*topic$"
)
_WHISPER_MODELS: dict[str, Any] = {}
_HALLUCINATION_PHRASES = (
    "thank you for watching", "thanks for watching", "subtitles by", "amara.org",
    "please subscribe", "like and subscribe", "mbc뉴스", "시청해주셔서 감사합니다",
)


def clean_track_query(title: str, artist: str = "") -> dict[str, Any]:
    """Clean YouTube/SoundCloud/DJ-pool upload noise into ranked `(title, artist)` search queries."""
    raw_t = (title or "").strip()
    raw_a = (artist or "").strip()
    combo = f"{raw_a} {raw_t}"
    is_mod = bool(_MODIFIED_RE.search(combo))

    t = _UPLOAD_NOISE_RE.sub(" ", raw_t)
    t = re.sub(r"(?i)\b(official\s+m/?v|official\s+music\s+video|official\s+video|official\s+audio|m/v)\b", " ", t)
    t_base = _MOD_TAG_STRIP_RE.sub(" ", t)
    t_base = re.sub(r"(?i)\s+(?:feat\.?|ft\.?|prod\.?)\s+[^-\(\[\|]+", "", t_base)
    t_base = re.sub(r"^[^\w\uac00-\ud7a3'\"“”‘’]+", "", t_base)
    t_base = re.sub(r"\s+", " ", t_base).strip(" -–—|·")

    a_clean = _UPLOAD_NOISE_RE.sub(" ", raw_a)
    a_clean = _CHANNEL_NOISE_RE.sub("", a_clean)
    a_clean = re.sub(r"(?i)\s+(?:feat\.?|ft\.?|x|&|,)\s+.*$", "", a_clean).strip(" -–—|·")

    queries: list[tuple[str, str]] = []
    # Pattern 1: K-pop MV style `ARTIST (한글) 'Track Title'` or `"Track Title"`
    q_match = re.search(r"^([^'\"“”‘’]{2,40}?)\s*['\"“”‘’]([^'\"“”‘’]{2,80})['\"“”‘’]", t_base)
    if q_match:
        cand_a = re.sub(r"\([^\)]*\)", " ", q_match.group(1)).strip(" -–—")
        cand_t = q_match.group(2).strip()
        if cand_t:
            queries.append((cand_t, cand_a or a_clean))

    # Pattern 2: `Artist - Title` or `Uploader - Artist - Title` embedded in title
    if " - " in t_base:
        parts = [re.sub(r"^[^\w\uac00-\ud7a3]+", "", p).strip() for p in re.split(r"\s+-\s+", t_base)]
        parts = [p for p in parts if p]
        if len(parts) >= 3:
            p_last = re.sub(r"(?i)\s+(?:feat\.?|ft\.?)\s+.*$", "", parts[-1]).strip()
            p_prev = re.sub(r"(?i)\s+(?:feat\.?|ft\.?)\s+.*$", "", parts[-2]).strip()
            if p_last:
                queries.append((p_last, p_prev))
        if len(parts) >= 2:
            p0 = re.sub(r"(?i)\s+(?:feat\.?|ft\.?)\s+.*$", "", parts[0]).strip()
            p1 = re.sub(r"(?i)\s+(?:feat\.?|ft\.?)\s+.*$", "", parts[1]).strip()
            queries.append((p1, p0))
            # Multi-artist collab/flip credit (`Nitti Gritti, Kanye West, San Holo - All Of The Lights`)
            if any(sep in p0 for sep in (",", "&", " x ", " X ")):
                for sub_a in re.split(r"\s*(?:,|&|\bx\b)\s*", p0, flags=re.IGNORECASE):
                    if len(sub_a.strip()) >= 2:
                        queries.append((p1, sub_a.strip()))
            if is_mod and len(p1) >= 4:
                queries.append((p1, ""))
            queries.append((p0, p1))

    if t_base:
        queries.append((t_base, a_clean))
    if raw_t and (raw_t, raw_a) not in queries:
        queries.append((raw_t, raw_a))

    # Deduplicate while preserving order
    dedup: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for qt, qa in queries:
        key = (qt.lower().strip(), qa.lower().strip())
        if qt.strip() and key not in seen:
            seen.add(key)
            dedup.append((qt.strip(), qa.strip()))
    best_t, best_a = dedup[0] if dedup else (raw_t, raw_a)
    return {"title": best_t, "artist": best_a, "queries": dedup, "is_modified_version": is_mod}


def _default_lrc_fetch(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "dj-setbox/0.3"})
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _tok_set(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9\uac00-\ud7a3]{2,}", (s or "").lower()))


def fetch_synced_lyrics_rich(title: str, artist: str, duration: float, folder_path: Optional[str] = None,
                             fetch: Optional[Callable[[str], Any]] = None) -> Optional[dict[str, Any]]:
    """Fetch synced `.lrc` via sidecar file, LRCLIB exact `/api/get`, or cleaned `/api/search` fallback."""
    if folder_path and is_local_audio(folder_path):
        lrc = Path(folder_path).with_suffix(".lrc")
        if lrc.is_file():
            txt = lrc.read_text(encoding="utf-8", errors="replace")
            if parse_lrc(txt):
                return {"lrc": txt, "source": "sidecar", "matched_title": title, "matched_artist": artist,
                        "matched_duration": duration, "is_modified_version": False}
    if not title or fetch is False:
        return None
    fn = fetch or _default_lrc_fetch
    cleaned = clean_track_query(title, artist)
    dur_int = int(round(duration or 0))

    # 1) Try exact /api/get first on top cleaned + raw query (fast & respects mock test fetchers)
    for qt, qa in cleaned["queries"][:2]:
        q = urllib.parse.urlencode({"track_name": qt, "artist_name": qa, "duration": dur_int})
        try:
            data = fn(f"https://lrclib.net/api/get?{q}")
            if isinstance(data, dict) and data.get("syncedLyrics"):
                return {
                    "lrc": str(data["syncedLyrics"]),
                    "source": "lrclib_exact",
                    "matched_title": str(data.get("trackName") or qt),
                    "matched_artist": str(data.get("artistName") or qa),
                    "matched_duration": float(data.get("duration") or duration or 0.0),
                    "is_modified_version": cleaned["is_modified_version"],
                }
        except Exception:
            pass

    # 2) Fallback to /api/search so MV intros (+12s), Radio Edits, & Remixes still find studio synced lyrics
    best_cand: Optional[tuple[float, dict[str, Any]]] = None
    for qt, qa in cleaned["queries"][:6]:
        q_str = f"{qa} {qt}".strip() if qa else qt
        url = f"https://lrclib.net/api/search?{urllib.parse.urlencode({'q': q_str})}"
        try:
            items = fn(url)
        except Exception:
            items = None
        if not isinstance(items, list):
            continue
        want_t = _tok_set(qt)
        want_a = _tok_set(qa)
        for item in items:
            if not isinstance(item, dict) or not item.get("syncedLyrics"):
                continue
            got_t = _tok_set(str(item.get("trackName") or ""))
            got_a = _tok_set(str(item.get("artistName") or ""))
            if want_t and got_t:
                t_sim = len(want_t & got_t) / max(1, len(want_t))
            else:
                t_sim = 1.0 if qt.lower() in str(item.get("trackName") or "").lower() else 0.0
            if t_sim < 0.5:
                continue
            a_sim = (len(want_a & got_a) / max(1, len(want_a))) if (want_a and got_a) else (0.4 if not want_a else 0.0)
            if want_a and a_sim == 0.0 and t_sim < 1.0:
                continue
            item_dur = float(item.get("duration") or 0.0)
            dur_diff = abs(item_dur - float(duration or item_dur)) if (duration and item_dur) else 0.0
            # Soft duration preference: close match wins, but +25s MV skit or -45s Radio Edit still qualifies!
            dur_bonus = max(-0.35, 0.35 - dur_diff / 90.0)
            # Avoid grabbing a different artist's remix when looking for the base vocals unless exact remix matches
            cand_is_remix = bool(_MODIFIED_RE.search(str(item.get("trackName") or "")))
            remix_pen = -0.25 if (cand_is_remix and not cleaned["is_modified_version"]) else 0.0
            score = 1.6 * t_sim + 1.1 * a_sim + dur_bonus + remix_pen
            if score >= 1.15 and (best_cand is None or score > best_cand[0]):
                best_cand = (score, item)
        if best_cand and best_cand[0] >= 2.5:
            break

    if best_cand is not None:
        it = best_cand[1]
        return {
            "lrc": str(it["syncedLyrics"]),
            "source": "lrclib_search",
            "matched_title": str(it.get("trackName") or cleaned["title"]),
            "matched_artist": str(it.get("artistName") or cleaned["artist"]),
            "matched_duration": float(it.get("duration") or 0.0),
            "is_modified_version": cleaned["is_modified_version"] or abs(float(it.get("duration") or 0) - float(duration or 0)) > 4.0,
        }
    return None


def fetch_synced_lyrics(title: str, artist: str, duration: float, folder_path: Optional[str] = None,
                        fetch: Optional[Callable[[str], Any]] = None) -> Optional[str]:
    """Read a sidecar `.lrc` next to a local file, or query LRCLIB when `fetch` (or network) is enabled."""
    res = fetch_synced_lyrics_rich(title, artist, duration, folder_path=folder_path, fetch=fetch)
    return res["lrc"] if res else None


def _get_whisper_model(model_size: str) -> tuple[Optional[Any], str]:
    if model_size in _WHISPER_MODELS:
        return _WHISPER_MODELS[model_size]
    from .. import paths as _paths
    _paths.configure_ml_env()
    dl_root = _paths.models_dir() / "whisper"
    dl_root.mkdir(parents=True, exist_ok=True)
    try:
        import ctranslate2  # type: ignore
        from faster_whisper import WhisperModel  # type: ignore
    except Exception:
        return None, "unavailable"
    candidates = [("cuda", "float16"), ("cpu", "int8")] if ctranslate2.get_cuda_device_count() > 0 else [("cpu", "int8")]
    for dev, ctype in candidates:
        try:
            m = WhisperModel(model_size, device=dev, compute_type=ctype, download_root=str(dl_root))
            _WHISPER_MODELS[model_size] = (m, dev)
            return m, dev
        except Exception:
            continue
    return None, "failed"


def transcribe_lyrics_whisper(path_or_samples: str | Path | np.ndarray, sr: int = 16000,
                              start_sec: float = 0.0, duration_sec: Optional[float] = None,
                              model_size: Optional[str] = None, language: Optional[str] = None,
                              vad_filter: bool = True) -> Optional[dict[str, Any]]:
    """Run local `faster-whisper` word-level transcription on a track or anomaly window."""
    msize = model_size or os.environ.get("RBMCP_WHISPER_MODEL", "base")
    model, dev = _get_whisper_model(msize)
    if model is None:
        return None
    if isinstance(path_or_samples, np.ndarray):
        pcm = path_or_samples.astype(np.float32)
        if sr != 16000 and len(pcm) > 1:
            n_out = max(1, int(round(len(pcm) * 16000 / sr)))
            pcm = np.interp(np.linspace(0, len(pcm) - 1, n_out), np.arange(len(pcm)), pcm).astype(np.float32)
    else:
        dec = decode_audio_mono(path_or_samples, target_sr=16000, start_sec=start_sec, duration_sec=duration_sec)
        if dec is None or len(dec) < 4000:
            return None
        pcm = dec

    def _run_once(m: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
        kw: dict[str, Any] = {
            "language": language,
            "word_timestamps": True,
            "vad_filter": bool(vad_filter),
            "condition_on_previous_text": False,
        }
        if vad_filter:
            kw["vad_parameters"] = {"min_silence_duration_ms": 350}
        segs, info = m.transcribe(pcm, **kw)
        words_out: list[dict[str, Any]] = []
        lines_out: list[dict[str, Any]] = []
        for seg in segs:
            txt = (seg.text or "").strip()
            if not txt or getattr(seg, "no_speech_prob", 0.0) > 0.78:
                continue
            low_txt = txt.lower()
            if any(h in low_txt for h in _HALLUCINATION_PHRASES):
                continue
            s0 = round(float(seg.start) + start_sec, 3)
            s1 = round(float(seg.end) + start_sec, 3)
            lines_out.append({"start": s0, "end": s1, "text": txt})
            for w in (seg.words or []):
                wt = (w.word or "").strip()
                if wt:
                    words_out.append({
                        "start": round(float(w.start) + start_sec, 3),
                        "end": round(float(w.end) + start_sec, 3),
                        "word": wt,
                        "prob": round(float(getattr(w, "probability", 0.8)), 2),
                    })
        return words_out, lines_out, getattr(info, "language", "") or ""

    try:
        words, lines, lang = _run_once(model)
    except Exception:
        # Automatic fallback from CUDA (e.g. missing cuBLAS DLL on Windows) to CPU int8
        if dev == "cuda":
            _WHISPER_MODELS.pop(msize, None)
            try:
                from faster_whisper import WhisperModel  # type: ignore
                cpu_m = WhisperModel(msize, device="cpu", compute_type="int8")
                _WHISPER_MODELS[msize] = (cpu_m, "cpu")
                dev = "cpu"
                words, lines, lang = _run_once(cpu_m)
            except Exception:
                return None
        else:
            return None

    lrc_lines = [f"[{int(ln['start'] // 60):02d}:{ln['start'] % 60:05.2f}] {ln['text']}" for ln in lines]
    return {
        "source": f"whisper_{msize}_{dev}",
        "language": lang,
        "words": words,
        "lines": lines,
        "lrc": "\n".join(lrc_lines),
    }


def align_lyrics_to_bars(f: TrackFeatures, lrc_text: str, words: Optional[list[dict[str, Any]]] = None,
                         lib: Any = None, auto_shift: bool = True) -> dict[str, Any]:
    """Cross-correlate and overlay timestamped lyrics/words onto `f`'s waveform (`PWV7` + `PVDI`) and bars."""
    from . import overlay as _overlay
    return _overlay.align_lyrics_to_waveform(f, lrc_text, words=words, lib=lib, auto_shift=auto_shift)


def deep_analyze_track(f: TrackFeatures, store=None, fetch_lyrics: Any = None, refresh: bool = False,
                       lib: Any = None, transcribe_missing: bool = False,
                       run_ml: bool = False, separate_stems: bool = False,
                       stem_quality: str = "fast") -> dict[str, Any]:
    """Run Tier-2 local audio + lyric alignment and optional Tier-3 neural (`Beat This!`, `EDMFormer`,
    `MuQ`, `RoFormer`/`HDemucs` 4-stems + `MMS_FA` singing forced alignment) on `f`."""
    p = Path(f.folder_path) if is_local_audio(f.folder_path) else None
    src_key = f"{p.stat().st_size}:{int(p.stat().st_mtime)}" if p else f"stream:{f.id}"
    if store is not None and not refresh:
        hit = store.get_deep(f.id, src_key, DEEP_VERSION)
        if hit is not None:
            has_req_lyrics = (not transcribe_missing) or hit.get("has_synced_lyrics")
            has_req_ml = (not run_ml) or (p is None) or ("ml_beats" in hit or "ml_struct" in hit)
            has_req_stems = (not separate_stems) or (p is None) or bool(hit.get("has_stems"))
            if has_req_lyrics and has_req_ml and has_req_stems:
                f.deep = hit
                return hit

    out: dict[str, Any] = {"track_id": f.id, "has_local_audio": bool(p), "has_synced_lyrics": False, "hook_words": []}
    stem_envs = None
    vocal_stem_path: Optional[Path] = None

    if p is not None:
        samples = decode_audio_mono(p, target_sr=PREVIEW_SR)
        if samples is not None and len(samples) >= PREVIEW_SR * 4:
            out.update(_chroma_and_sub(samples, PREVIEW_SR, f))
        if separate_stems:
            try:
                from . import stems as _stems
                s_res = _stems.separate_track_stems(f.id, p, quality=stem_quality, refresh=refresh)
                out["has_stems"] = True
                out["stem_quality"] = s_res.get("quality")
                out["stem_cache_dir"] = s_res.get("cache_dir")
                vp = Path(s_res["paths"]["vocals"])
                if vp.is_file():
                    vocal_stem_path = vp
                stem_envs = _stems.load_cached_stem_envelopes(f.id, p)
            except Exception as exc:
                LAST_DECODE_ERRORS["stems"] = f"{type(exc).__name__}: {exc}"

    lrc_info = fetch_synced_lyrics_rich(f.title, f.artist, f.length, f.folder_path, fetch=fetch_lyrics)

    # Stage 1: When an isolated vocal stem exists, run 2-stage singing forced alignment (`MMS_FA` / clean Whisper)
    used_vocal_stem_align = False
    if vocal_stem_path is not None and (lrc_info or transcribe_missing):
        try:
            from . import stems as _stems
            fa_res = _stems.align_lyrics_on_vocal_stem(
                vocal_stem_path,
                lrc_text=lrc_info["lrc"] if lrc_info else None,
            )
            if fa_res and fa_res.get("lrc"):
                st_aligned = align_lyrics_to_bars(f, fa_res["lrc"], words=fa_res.get("words"), lib=lib, auto_shift=False)
                if st_aligned:
                    out["has_synced_lyrics"] = True
                    out["lyric_source"] = fa_res["source"]
                    out["lyric_language"] = fa_res.get("language")
                    if lrc_info:
                        out["matched_lyric_track"] = f"{lrc_info['matched_artist']} - {lrc_info['matched_title']}".strip(" -")
                        out["is_modified_version"] = bool(lrc_info.get("is_modified_version"))
                    out.update(st_aligned)
                    used_vocal_stem_align = True
        except Exception:
            pass

    # Stage 2: Standard waveform-correlated LRCLIB + full-mix Whisper fallback when stems weren't requested
    if not used_vocal_stem_align:
        if lrc_info and lrc_info.get("lrc"):
            aligned = align_lyrics_to_bars(f, lrc_info["lrc"], lib=lib,
                                           auto_shift=(lrc_info["source"] != "sidecar"))
            if aligned:
                out["has_synced_lyrics"] = True
                out["lyric_source"] = lrc_info["source"]
                out["matched_lyric_track"] = f"{lrc_info['matched_artist']} - {lrc_info['matched_title']}".strip(" -")
                out["is_modified_version"] = bool(lrc_info.get("is_modified_version"))
                out.update(aligned)

        lock_sc = float((out.get("lyric_alignment") or {}).get("lock_score", 1.0))
        need_whisper = transcribe_missing and p is not None and (
            not out["has_synced_lyrics"] or (out.get("is_modified_version") and lock_sc < 0.22)
        )
        if need_whisper and p is not None:
            tr = transcribe_lyrics_whisper(vocal_stem_path or p)
            if tr and tr.get("lrc"):
                w_aligned = align_lyrics_to_bars(f, tr["lrc"], words=tr.get("words"), lib=lib, auto_shift=False)
                if w_aligned:
                    out["has_synced_lyrics"] = True
                    out["lyric_source"] = tr["source"]
                    out["lyric_language"] = tr.get("language")
                    out.update(w_aligned)

    # Stage 3: Neural Beatgrid (`Beat This!`) + Neural EDM Structure & Cue Priors (`EDMFormer` + `MuQ`)
    if run_ml and p is not None:
        try:
            from . import ml as _ml
            if stem_envs is None:
                from . import stems as _stems
                stem_envs = _stems.load_cached_stem_envelopes(f.id, p)
            bt_res = _ml.analyze_beats_neural(f, p, refresh=refresh)
            if bt_res is not None:
                out["ml_beats"] = bt_res
            st_res = _ml.analyze_structure_and_cues(f, p, stem_envs=stem_envs, refresh=refresh)
            if st_res is not None:
                out["ml_struct"] = st_res
        except Exception as exc:
            LAST_DECODE_ERRORS["ml"] = f"{type(exc).__name__}: {exc}"

    if not out.get("hook_words"):
        cleaned_t = clean_track_query(f.title, f.artist)["title"]
        out["hook_words"] = [w for w in re.findall(r"[a-zA-Z]{3,}", cleaned_t.lower())
                             if len(w) >= 4 and w not in _STOPWORDS][:6]
    if store is not None:
        store.put_deep(f.id, src_key, DEEP_VERSION, out)
    f.deep = out
    return out


_G2P_INSTANCE: Any = None


def _norm_hook_token(w: str) -> str:
    w = w.lower().strip("'")
    if len(w) >= 5 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _rhyme_signature(word: str) -> Optional[str]:
    """Extract ARPAbet rhyming tail (from last stressed vowel onward) via CMUdict / `g2p_en`."""
    global _G2P_INSTANCE
    w = re.sub(r"[^a-z']", "", word.lower())
    if len(w) < 3 or w in _STOPWORDS:
        return None
    try:
        import pronouncing  # type: ignore
        phones = pronouncing.phones_for_word(w)
        if phones:
            rp = pronouncing.rhyming_part(phones[0])
            if rp and len(rp.split()) >= 2:
                return rp
    except Exception:
        pass
    try:
        from g2p_en import G2p  # type: ignore
        if _G2P_INSTANCE is None:
            _G2P_INSTANCE = G2p()
        ph = [p for p in _G2P_INSTANCE(w) if p.strip() and re.match(r"^[A-Z0-9]+$", p)]
        for idx in range(len(ph) - 1, -1, -1):
            if ph[idx][-1] in ("1", "2"):
                tail = ph[idx:]
                return " ".join(tail) if len(tail) >= 2 else None
    except Exception:
        pass
    # Zero-dependency English phonetic coda fallback when neither `pronouncing` nor `g2p_en` is installed
    for pat, code in ((r"(?:ire|igher|yer)$", "AY1 R"), (r"(?:ight|ite|yte)$", "AY1 T"),
                      (r"(?:ound|ownd)$", "AW1 N D"), (r"(?:ation|asion)$", "EY1 SH AH0 N"),
                      (r"(?:ow|ough|oe)$", "OW1"), (r"(?:ay|ey|eigh)$", "EY1")):
        if re.search(pat, w):
            return code
    m_vc = re.search(r"([aeiouy]+[bcdfghjklmnpqrstvwxz]+e?)$", w)
    if m_vc and len(m_vc.group(1)) >= 3:
        return f"CODA_{m_vc.group(1)}"
    return None


def _artist_noise_tokens(f: TrackFeatures) -> set[str]:
    """Tokens belonging to artist/uploader names so two tracks by Porter Robinson don't match on 'porter'."""
    cleaned = clean_track_query(f.title or "", f.artist or "")
    src = f"{f.artist or ''} {cleaned.get('artist') or ''}"
    # If raw title has `Artist - Title`, treat left side as artist tokens too
    if " - " in (f.title or ""):
        src += " " + (f.title or "").split(" - ", 1)[0]
    q_match = re.match(r"^([^'\"“”‘’]{2,40}?)\s*['\"“”‘’]", f.title or "")
    if q_match:
        src += " " + q_match.group(1)
    return {w.lower() for w in re.findall(r"[a-zA-Z]{3,}", src)}


def find_wordplay_pairs_rich(fs: list[TrackFeatures]) -> list[dict[str, Any]]:
    """Discover exact-hook, phrase-pocket, and phonetic ARPAbet rhyme wordplay bridges across `fs`."""
    per_track: dict[str, dict[str, Any]] = {}
    for f in fs:
        deep = f.deep or {}
        artist_toks = _artist_noise_tokens(f)
        cleaned_t = clean_track_query(f.title or "", f.artist or "")["title"]
        title_toks = {w.lower() for w in re.findall(r"[a-zA-Z]{3,}", cleaned_t)
                      if w.lower() not in _STOPWORDS and w.lower() not in artist_toks}
        hook_toks = {str(w).lower() for w in (deep.get("hook_words") or [])
                     if str(w).lower() not in _STOPWORDS and str(w).lower() not in artist_toks}
        all_toks = {w for w in (title_toks | hook_toks) if len(w) >= 3}
        lemmas = {_norm_hook_token(w): w for w in all_toks if len(w) >= 4}

        # Collect exit punchline tail words & opening/pre-drop callout head words
        exit_words: set[str] = set(title_toks)
        for p in (deep.get("word_cut_pockets") or []):
            toks = [t for t in re.findall(r"[a-zA-Z]{3,}", str(p.get("ending_phrase") or "").lower())
                    if t not in _STOPWORDS and t not in artist_toks]
            if toks:
                exit_words.add(toks[-1])
        entry_words: set[str] = set(title_toks)
        for ln in (deep.get("lyric_lines") or [])[:4]:
            for tok in re.findall(r"[a-zA-Z]{3,}", str(ln.get("text") or "").lower())[:3]:
                if tok not in _STOPWORDS and tok not in artist_toks:
                    entry_words.add(tok)

        exit_rhymes: dict[str, str] = {}
        for ew in exit_words:
            rs = _rhyme_signature(ew)
            if rs:
                exit_rhymes[rs] = ew
        entry_rhymes: dict[str, str] = {}
        for nw in entry_words:
            rs = _rhyme_signature(nw)
            if rs:
                entry_rhymes[rs] = nw

        per_track[f.id] = {
            "f": f, "raw": all_toks, "lemmas": lemmas, "artist_toks": artist_toks,
            "exit_rhymes": exit_rhymes, "entry_rhymes": entry_rhymes,
            "embed": ((deep.get("ml_struct") or {}).get("track_embed")),
        }

    results: list[dict[str, Any]] = []
    for a in fs:
        pa = per_track[a.id]
        for b in fs:
            if a.id == b.id:
                continue
            pb = per_track[b.id]
            pair_artist_noise = pa["artist_toks"] | pb["artist_toks"]
            exact = sorted(w for w in (pa["raw"] & pb["raw"]) if len(w) >= 4 and w not in pair_artist_noise)
            shared_lem = sorted((set(pa["lemmas"].keys()) & set(pb["lemmas"].keys())) - pair_artist_noise)
            for lm in shared_lem:
                wa = pa["lemmas"][lm]
                if wa not in exact and wa not in pair_artist_noise:
                    exact.append(wa)

            # Phonetic tail-to-head rhyme bridge (excluding identical words already counted)
            rhymes: list[str] = []
            for r_sig, wa in pa["exit_rhymes"].items():
                wb = pb["entry_rhymes"].get(r_sig)
                if wb and _norm_hook_token(wa) != _norm_hook_token(wb):
                    rhymes.append(f"{wa}~{wb}")

            if not exact and not rhymes:
                continue

            vibe_sim = None
            if pa["embed"] and pb["embed"] and len(pa["embed"]) == len(pb["embed"]):
                va = np.asarray(pa["embed"], dtype=float)
                vb = np.asarray(pb["embed"], dtype=float)
                vibe_sim = round(float(np.dot(va, vb) / max(1e-8, np.linalg.norm(va) * np.linalg.norm(vb))), 3)

            score = 1.5 * len(exact) + 0.85 * len(rhymes) + (0.4 * vibe_sim if vibe_sim is not None else 0.0)
            results.append({
                "a_id": a.id, "b_id": b.id,
                "a_title": a.title, "b_title": b.title,
                "shared_words": exact,
                "phonetic_rhymes": rhymes[:4],
                "vibe_similarity": vibe_sim,
                "score": round(score, 2),
            })
    results.sort(key=lambda r: -r["score"])
    return results


def find_wordplay_pairs(fs: list[TrackFeatures]) -> dict[tuple[str, str], list[str]]:
    """Return `{(a_id, b_id): [shared_hook_words]}` for track pairs sharing distinctive lyric/title hooks."""
    words_of: dict[str, set[str]] = {}
    lemmas_of: dict[str, dict[str, str]] = {}
    artist_of: dict[str, set[str]] = {}
    for f in fs:
        art_noise = _artist_noise_tokens(f)
        artist_of[f.id] = art_noise
        cleaned_t = clean_track_query(f.title or "", f.artist or "")["title"]
        hw = {str(w).lower() for w in ((f.deep or {}).get("hook_words") or [])
              if str(w).lower() not in _STOPWORDS and str(w).lower() not in art_noise}
        for w in re.findall(r"[a-zA-Z]{4,}", cleaned_t.lower()):
            if w not in _STOPWORDS and w not in art_noise:
                hw.add(w)
        words_of[f.id] = hw
        lemmas_of[f.id] = {_norm_hook_token(w): w for w in hw if len(w) >= 4}
    out: dict[tuple[str, str], list[str]] = {}
    for a in fs:
        for b in fs:
            if a.id == b.id:
                continue
            noise = artist_of[a.id] | artist_of[b.id]
            shared = sorted((words_of[a.id] & words_of[b.id]) - noise)
            if not shared:
                lem_shared = sorted((set(lemmas_of[a.id]) & set(lemmas_of[b.id])) - noise)
                shared = [lemmas_of[a.id][k] for k in lem_shared if lemmas_of[a.id][k] not in noise]
            if shared:
                out[(a.id, b.id)] = shared
    return out


# ----------------------------------------------------------------------------- Phase-vocoder & DJ Mixer Preview DSP
def phase_vocoder_stretch(x: np.ndarray, rate: float, n_fft: int = 1024, hop_a: int = 256) -> np.ndarray:
    """Pitch-preserving time stretch (`rate > 1` = faster BPM, `rate < 1` = slower BPM; Master Tempo)."""
    if len(x) == 0 or abs(rate - 1.0) < 0.005:
        return x.astype(np.float32)
    win = np.hanning(n_fft).astype(np.float64)
    n_frames = max(2, 1 + (max(0, len(x) - n_fft)) // hop_a)
    pad = np.pad(x.astype(np.float64), (0, max(0, n_frames * hop_a + n_fft - len(x))))
    spec = np.array([np.fft.rfft(pad[i * hop_a:i * hop_a + n_fft] * win) for i in range(n_frames)])
    n_bins = spec.shape[1]
    omega = 2.0 * np.pi * hop_a * np.arange(n_bins) / n_fft
    steps = np.arange(0.0, n_frames - 1, rate)
    phase_acc = np.angle(spec[0]).copy()
    out_len = int(len(steps) * hop_a + n_fft)
    y = np.zeros(out_len, dtype=np.float64)
    wsum = np.zeros(out_len, dtype=np.float64)
    for out_i, pos in enumerate(steps):
        idx = min(int(pos), n_frames - 2)
        frac = pos - idx
        mag = (1.0 - frac) * np.abs(spec[idx]) + frac * np.abs(spec[idx + 1])
        dp = np.angle(spec[idx + 1]) - np.angle(spec[idx]) - omega
        dp = dp - 2.0 * np.pi * np.round(dp / (2.0 * np.pi))
        frame = np.fft.irfft(mag * np.exp(1j * phase_acc), n_fft) * win
        p0 = out_i * hop_a
        y[p0:p0 + n_fft] += frame
        wsum[p0:p0 + n_fft] += win ** 2
        phase_acc += omega + dp
    nz = wsum > 1e-6
    y[nz] /= wsum[nz]
    return y.astype(np.float32)


def _fft_eq(x: np.ndarray, sr: int, low_gain: float = 1.0, hp_hz: float = 0.0, lp_hz: float = 0.0) -> np.ndarray:
    """Fast zero-phase DJ Isolator LOW shelf (<185 Hz) + High-Pass / Low-Pass filter."""
    if len(x) == 0:
        return x
    sp = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    g = np.ones_like(freqs)
    if abs(low_gain - 1.0) > 0.01:
        low_mask = 1.0 / (1.0 + (freqs / 185.0) ** 4)
        g *= (1.0 - low_mask) + low_gain * low_mask
    if hp_hz > 20.0:
        g *= 1.0 / (1.0 + (hp_hz / np.maximum(freqs, 1.0)) ** 4)
    if 40.0 < lp_hz < sr * 0.48:
        g *= 1.0 / (1.0 + (freqs / lp_hz) ** 4)
    return np.fft.irfft(sp * g, len(x)).astype(np.float32)


def _filter_sweep(x: np.ndarray, sr: int, hp_start: float, hp_end: float, lp_start: float = 0.0, lp_end: float = 0.0) -> np.ndarray:
    """Blockwise smooth DJ Color-FX filter sweep across `x`."""
    if len(x) == 0:
        return x
    blk = 2048
    hop = 1024
    win = np.hanning(blk).astype(np.float32)
    y = np.zeros(len(x) + blk, dtype=np.float32)
    ws = np.zeros(len(x) + blk, dtype=np.float32)
    pad = np.pad(x, (0, blk))
    n_steps = max(1, (len(x) + hop - 1) // hop)
    for k in range(n_steps):
        u = k / max(1, n_steps - 1)
        hp = hp_start * ((max(hp_end, 15.0) / max(hp_start, 15.0)) ** u) if hp_start > 20 or hp_end > 20 else 0.0
        lp = lp_start * ((max(lp_end, 80.0) / max(lp_start, 80.0)) ** u) if lp_start > 40 or lp_end > 40 else 0.0
        seg = _fft_eq(pad[k * hop:k * hop + blk] * win, sr, hp_hz=hp, lp_hz=lp)
        y[k * hop:k * hop + blk] += seg * win
        ws[k * hop:k * hop + blk] += win ** 2
    nz = ws > 1e-6
    y[nz] /= ws[nz]
    return y[:len(x)]


def _echo_tail(x: np.ndarray, sr: int, beat_sec: float, n_tail: int, feedback: float = 0.55) -> np.ndarray:
    """Pioneer-style 1/2-beat high-passed Beat Echo tail from the final bar of `x`."""
    delay = max(64, int(round(0.5 * beat_sec * sr)))
    src = _fft_eq(x[-min(len(x), delay * 2):], sr, hp_hz=260.0, lp_hz=5500.0)
    tail = np.zeros(n_tail, dtype=np.float32)
    gain = 0.65
    pos = 0
    while pos < n_tail and gain > 0.03 and len(src) > 0:
        chunk = src[:min(delay, len(src), n_tail - pos)]
        tail[pos:pos + len(chunk)] += chunk * gain
        pos += delay
        gain *= feedback
    return tail


def _reverb_tail(x: np.ndarray, sr: int, n_tail: int) -> np.ndarray:
    """Lush Schroeder/comb reverb wash tail."""
    src = _fft_eq(x[-min(len(x), int(0.6 * sr)):], sr, hp_hz=280.0, lp_hz=7000.0)
    tail = np.zeros(n_tail, dtype=np.float32)
    if not len(src):
        return tail
    rng = np.random.default_rng(42)
    ir_t = np.arange(n_tail, dtype=np.float32) / sr
    ir = rng.normal(0.0, 1.0, n_tail).astype(np.float32) * np.exp(-ir_t / 0.85)
    ir = _fft_eq(ir, sr, hp_hz=240.0, lp_hz=6500.0)
    conv = np.fft.irfft(np.fft.rfft(src, len(src) + n_tail) * np.fft.rfft(ir, len(src) + n_tail))
    res = conv[len(src):len(src) + n_tail].astype(np.float32)
    mx = float(np.abs(res).max()) or 1.0
    return res / mx * float(np.abs(src).max()) * 0.72


def _vinyl_brake(x: np.ndarray, sr: int, brake_samples: int) -> np.ndarray:
    """Turntable power-off spin-down over the last `brake_samples` of `x`."""
    if brake_samples <= 64 or len(x) < brake_samples:
        return x
    out = x.copy()
    seg = x[-brake_samples:]
    # Speed decays linearly from 1.0 to 0.05 -> phase integral = t - 0.475 * t^2 / T
    u = np.linspace(0.0, 1.0, brake_samples)
    read_idx = (u - 0.47 * (u ** 2)) * (len(seg) - 1)
    spun = np.interp(read_idx, np.arange(len(seg)), seg).astype(np.float32)
    out[-brake_samples:] = spun * np.linspace(1.0, 0.0, brake_samples, dtype=np.float32)
    return out


def _loop_roll(x: np.ndarray, sr: int, beat_sec: float, roll_bars: int = 2) -> np.ndarray:
    """Loop roll (1 -> 1/2 -> 1/4 -> 1/8 beat) with rising high-pass across the end of `x`."""
    total = min(len(x), int(round(roll_bars * 4 * beat_sec * sr)))
    if total < 256:
        return x
    out = x.copy()
    start = len(x) - total
    one_beat = max(64, int(round(beat_sec * sr)))
    grain = x[start:min(len(x), start + one_beat)].copy()
    if not len(grain):
        return x
    divs = [1.0, 0.5, 0.25, 0.125]
    seg_len = total // len(divs)
    rolled = np.zeros(total, dtype=np.float32)
    for di, div in enumerate(divs):
        g_len = max(32, int(round(one_beat * div)))
        g = grain[:min(len(grain), g_len)]
        s0 = di * seg_len
        s1 = total if di == len(divs) - 1 else (di + 1) * seg_len
        reps = int(math.ceil((s1 - s0) / len(g)))
        rolled[s0:s1] = np.tile(g, reps)[:s1 - s0]
    out[start:] = _filter_sweep(rolled, sr, hp_start=60.0, hp_end=650.0)
    return out


def synthesize_anlz_slice(f: TrackFeatures, start_sec: float, end_sec: float, sr: int = PREVIEW_SR) -> np.ndarray:
    """Synthesise a clean, musical rhythmic+harmonic audio representation from ANLZ features (for streamed tracks)."""
    dur = max(0.2, end_sec - start_sec)
    n = int(round(dur * sr))
    y = np.zeros(n, dtype=np.float32)
    t_axis = np.arange(n, dtype=np.float32) / sr

    # Determine root frequency from key / Camelot (default A minor = 55 Hz sub / 220 Hz chord)
    key_str = (f.key or "Am").strip()
    is_minor = key_str.endswith("m")
    root_name = key_str[:-1] if is_minor else key_str
    semi = _KEY_TO_SEMI.get(root_name, 9)
    sub_freq = 55.0 * (2.0 ** ((semi - 9) / 12.0))
    if sub_freq < 42.0:
        sub_freq *= 2.0
    chord_ratios = [1.0, 2.0 ** (3 / 12.0 if is_minor else 4 / 12.0), 2.0 ** (7 / 12.0)]

    rng = np.random.default_rng(abs(hash(f.id)) % (2 ** 31))
    for k, bt in enumerate(f.times):
        if bt < start_sec - 0.1 or bt >= end_sec:
            continue
        b_end = float(f.times[k + 1]) if k + 1 < len(f.times) else (bt + f.beat_sec)
        i0 = max(0, int(round((bt - start_sec) * sr)))
        i1 = min(n, int(round((b_end - start_sec) * sr)))
        if i1 <= i0:
            continue
        lo, mi, hi, vo = f.beat[k]
        kick_p, sub_s, snare_p, _ = f.micro[k]
        seg_n = i1 - i0
        lt = np.arange(seg_n, dtype=np.float32) / sr

        # 1) Punchy club kick driven by 150 fps kick_punch
        if kick_p >= 0.15:
            k_len = min(seg_n, int(0.18 * sr))
            kt = lt[:k_len]
            f_env = sub_freq + 115.0 * np.exp(-kt * 36.0)
            ph = 2.0 * np.pi * np.cumsum(f_env) / sr
            y[i0:i0 + k_len] += (0.55 * float(kick_p) * np.sin(ph) * np.exp(-kt * 14.0)).astype(np.float32)

        # 2) Sub-bass sustain note in track key
        if sub_s >= 0.12 or lo >= 0.3:
            env = np.minimum(1.0, lt / 0.015) * np.minimum(1.0, (lt[-1] - lt + 0.01) / 0.02)
            y[i0:i1] += (0.24 * float(max(sub_s, lo * 0.6)) * np.sin(2.0 * np.pi * sub_freq * t_axis[i0:i1]) * env).astype(np.float32)

        # 3) Warm chord pad driven by mid-band level
        if mi >= 0.15:
            pad_sig = sum(np.sin(2.0 * np.pi * (sub_freq * 4.0 * r) * t_axis[i0:i1]) for r in chord_ratios) / 3.0
            y[i0:i1] += (0.16 * float(mi) * pad_sig).astype(np.float32)

        # 4) Crisp hi-hat / snare burst driven by high + snare_p
        if hi >= 0.15 or snare_p >= 0.2:
            h_len = min(seg_n, int(0.09 * sr))
            nz = rng.normal(0.0, 1.0, h_len).astype(np.float32) * np.exp(-lt[:h_len] * 42.0)
            y[i0:i0 + h_len] += 0.14 * float(max(hi, snare_p)) * _fft_eq(nz, sr, hp_hz=3500.0)

        # 5) Lead vocal shimmer on active PVDI beats
        if vo >= 0.35:
            lead_f = sub_freq * 8.0 * chord_ratios[1]
            vibr = 1.0 + 0.006 * np.sin(2.0 * np.pi * 5.5 * t_axis[i0:i1])
            y[i0:i1] += (0.14 * float(vo) * np.sin(2.0 * np.pi * lead_f * vibr * t_axis[i0:i1])).astype(np.float32)
    return np.clip(y, -0.98, 0.98)


def _write_wav_16(path: Path, samples: np.ndarray, sr: int = PREVIEW_SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.abs(samples).max()) if len(samples) else 1.0
    normed = samples / max(peak, 1.0) * 0.92 if peak > 0.92 else samples
    pcm = np.clip(np.round(normed * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def render_transition_preview(fa: TrackFeatures, fb: TrackFeatures, trans: dict, out_path: str | Path,
                              pre_bars: int = 4, post_bars: int = 8, sr: int = PREVIEW_SR,
                              hi_fi: bool = False) -> dict[str, Any]:
    """Render a ~20-second `.wav`/`.flac` audio preview of Track A transitioning into Track B.

    When `hi_fi=True` and both tracks have local audio, renders in 44.1 kHz stereo using
    Signalsmith Stretch (`python-stretch`) + Spotify `pedalboard` FX + RMS loudness matching.
    """
    if hi_fi and is_local_audio(fa.folder_path) and is_local_audio(fb.folder_path):
        try:
            return _render_hifi_stereo_preview(fa, fb, trans, Path(out_path), pre_bars=pre_bars, post_bars=post_bars)
        except Exception:
            pass
    fam = trans.get("family", "cut")
    tech = trans.get("technique", "cut")
    out_start = int(trans.get("out_start") or max(1, int(trans["out_done"]) - 8))
    out_done = int(trans["out_done"])
    b_in = int(trans.get("b_in") or trans["b_land"])
    b_land = int(trans["b_land"])
    b_pickup_ms = int(trans.get("b_pickup_ms") or fb.pickup_offset_ms(b_in))

    a_bar0 = max(1, out_start - pre_bars if fam == "blend" else out_done - max(4, pre_bars))
    t_a0 = fa.time_at(a_bar0) or 0.0
    t_a_out_start = fa.time_at(min(fa.n_bars, out_start)) or t_a0
    t_a_done = fa.time_at(min(fa.n_bars, out_done)) or (t_a_out_start + 4 * fa.bar_sec)

    t_b_in = max(0.0, (fb.time_at(min(fb.n_bars, b_in)) or 0.0) + b_pickup_ms / 1000.0)
    b_end_bar = min(fb.n_bars, b_land + post_bars)
    t_b_end = fb.time_at(b_end_bar) or min(fb.length, t_b_in + (post_bars + 4) * fb.bar_sec)
    if t_b_end <= t_b_in + 1.0:
        t_b_end = t_b_in + post_bars * fb.bar_sec

    # Decode local audio when present, else synthesise from ANLZ
    a_real = decode_audio_mono(fa.folder_path, sr, t_a0, max(1.0, t_a_done - t_a0)) if is_local_audio(fa.folder_path) else None
    b_real = decode_audio_mono(fb.folder_path, sr, t_b_in, max(1.0, t_b_end - t_b_in)) if is_local_audio(fb.folder_path) else None
    mode = "local_audio" if (a_real is not None and b_real is not None) else (
        "hybrid_audio_anlz" if (a_real is not None or b_real is not None) else "sonified_anlz"
    )
    xa = a_real if a_real is not None else synthesize_anlz_slice(fa, t_a0, t_a_done, sr)
    xb = b_real if b_real is not None else synthesize_anlz_slice(fb, t_b_in, t_b_end, sr)

    if fam == "blend":
        # Time-stretch B to match A's BPM (Master Tempo pitch-locked!)
        rate = fa.bpm / fb.bpm if fb.bpm > 0 else 1.0
        xb_sync = phase_vocoder_stretch(xb, rate) if 0.75 <= rate <= 1.35 else xb
        ov_sec = max(0.5, t_a_done - t_a_out_start)
        pre_n = max(0, int(round((t_a_out_start - t_a0) * sr)))
        ov_n = min(max(1, int(round(ov_sec * sr))), max(1, len(xa) - pre_n), len(xb_sync))
        post_b = xb_sync[ov_n:]
        total_n = pre_n + ov_n + len(post_b)
        mix = np.zeros(total_n, dtype=np.float32)

        mix[:pre_n] += xa[:pre_n]
        a_ov = xa[pre_n:pre_n + ov_n].copy()
        b_ov = xb_sync[:ov_n].copy()
        fade_in = np.linspace(0.35, 1.0, ov_n, dtype=np.float32)
        fade_out = np.linspace(1.0, 0.20, ov_n, dtype=np.float32)

        if tech == "filter":
            a_ov = _filter_sweep(a_ov, sr, hp_start=0.0, hp_end=0.0, lp_start=16000.0, lp_end=380.0) * fade_out
            b_ov = _filter_sweep(b_ov, sr, hp_start=950.0, hp_end=25.0) * fade_in
        else:
            # Cut B's lows <185 Hz during blend, then snap full bass on B's drop at OUT DONE!
            b_ov = _fft_eq(b_ov, sr, low_gain=0.08) * fade_in
            a_ov = a_ov * fade_out
        mix[pre_n:pre_n + ov_n] += a_ov + b_ov
        mix[pre_n + ov_n:pre_n + ov_n + len(post_b)] += post_b
        cut_at_sec = round((pre_n + ov_n) / sr, 2)
    else:
        # Cut / FX transition: A plays to OUT DONE (with roll/brake/echo/wash/stop), then B enters at native BPM
        a_seg = xa.copy()
        gap_n = int(round(fa.beat_sec * sr)) if tech == "stop" else 0
        tail = np.zeros(0, dtype=np.float32)
        if tech == "roll":
            a_seg = _loop_roll(a_seg, sr, fa.beat_sec, roll_bars=min(2, max(1, out_done - a_bar0)))
        elif tech == "brake":
            a_seg = _vinyl_brake(a_seg, sr, int(round(1.2 * fa.beat_sec * sr)))
        elif tech == "echo":
            tail = _echo_tail(a_seg, sr, fa.beat_sec, int(round(4.0 * fa.beat_sec * sr)))
        elif tech == "wash":
            tail = _reverb_tail(a_seg, sr, int(round(4.0 * fa.beat_sec * sr)))

        b_start_idx = max(0, len(a_seg) + gap_n + int(round(min(0, b_pickup_ms) / 1000.0 * sr)))
        total_n = max(len(a_seg) + len(tail), b_start_idx + len(xb))
        mix = np.zeros(total_n, dtype=np.float32)
        mix[:len(a_seg)] += a_seg
        if len(tail):
            mix[len(a_seg):len(a_seg) + len(tail)] += tail
        mix[b_start_idx:b_start_idx + len(xb)] += xb
        cut_at_sec = round(b_start_idx / sr, 2)

    dst = Path(out_path)
    _write_wav_16(dst, mix, sr)
    return {
        "path": str(dst), "mode": mode, "duration_sec": round(len(mix) / sr, 2),
        "transition_at_sec": cut_at_sec, "sample_rate": sr,
        "a_local": a_real is not None, "b_local": b_real is not None,
    }


def _render_hifi_stereo_preview(fa: TrackFeatures, fb: TrackFeatures, trans: dict[str, Any], out_path: Path,
                                pre_bars: int = 4, post_bars: int = 8, sr: int = 44100) -> dict[str, Any]:
    """44.1 kHz stereo Signalsmith Stretch + Pedalboard studio preview renderer."""
    from .edits import (apply_pedalboard_fx, match_loudness_gain, pedalboard_filter_sweep,
                        studio_stretch_stereo)
    from .stems import decode_stereo, write_audio_stereo

    fam = str(trans.get("family") or "cut")
    tech = str(trans.get("technique") or "cut")
    out_start = int(trans.get("out_start") or max(1, int(trans["out_done"]) - 8))
    out_done = int(trans["out_done"])
    b_in = int(trans.get("b_in") or trans["b_land"])
    b_land = int(trans["b_land"])
    b_pickup_ms = int(trans.get("b_pickup_ms") or fb.pickup_offset_ms(b_in))

    a_bar0 = max(1, out_start - pre_bars if fam == "blend" else out_done - max(4, pre_bars))
    t_a0 = fa.time_at(a_bar0) or 0.0
    t_a_out_start = fa.time_at(min(fa.n_bars, out_start)) or t_a0
    t_a_done = fa.time_at(min(fa.n_bars, out_done)) or (t_a_out_start + 4 * fa.bar_sec)

    t_b_in = max(0.0, (fb.time_at(min(fb.n_bars, b_in)) or 0.0) + b_pickup_ms / 1000.0)
    b_end_bar = min(fb.n_bars, b_land + post_bars)
    t_b_end = fb.time_at(b_end_bar) or min(fb.length, t_b_in + (post_bars + 4) * fb.bar_sec)

    xa, _ = decode_stereo(Path(fa.folder_path), target_sr=sr, start_sec=t_a0, duration_sec=max(1.0, t_a_done - t_a0))
    xb, _ = decode_stereo(Path(fb.folder_path), target_sr=sr, start_sec=t_b_in, duration_sec=max(1.0, t_b_end - t_b_in))
    xb = xb * match_loudness_gain(xb, xa)

    if fam == "blend":
        rate = (fa.bpm / fb.bpm) if fb.bpm > 0 else 1.0
        if rate > 1.65:
            rate *= 0.5
        elif rate < 0.60:
            rate *= 2.0
        xb_sync = studio_stretch_stereo(xb, sr=sr, rate=rate) if 0.72 <= rate <= 1.38 else xb
        ov_sec = max(0.5, t_a_done - t_a_out_start)
        pre_n = max(0, int(round((t_a_out_start - t_a0) * sr)))
        ov_n = min(max(1, int(round(ov_sec * sr))), max(1, xa.shape[1] - pre_n), xb_sync.shape[1])
        post_b = xb_sync[:, ov_n:]
        mix = np.zeros((2, pre_n + ov_n + post_b.shape[1]), dtype=np.float32)
        mix[:, :pre_n] = xa[:, :pre_n]
        a_ov = xa[:, pre_n:pre_n + ov_n].copy()
        b_ov = xb_sync[:, :ov_n].copy()
        fade_in = np.linspace(0.35, 1.0, ov_n, dtype=np.float32)[None, :]
        fade_out = np.linspace(1.0, 0.22, ov_n, dtype=np.float32)[None, :]
        if tech == "filter":
            a_ov = pedalboard_filter_sweep(a_ov, sr, lp_start=16000.0, lp_end=380.0) * fade_out
            b_ov = pedalboard_filter_sweep(b_ov, sr, hp_start=900.0, hp_end=24.0) * fade_in
        else:
            b_ov = apply_pedalboard_fx(b_ov, sr, low_shelf_db=-18.0) * fade_in
            a_ov = a_ov * fade_out
        mix[:, pre_n:pre_n + ov_n] = a_ov + b_ov
        mix[:, pre_n + ov_n:pre_n + ov_n + post_b.shape[1]] = post_b
        cut_at_sec = round((pre_n + ov_n) / float(sr), 2)
    else:
        a_seg = xa.copy()
        gap_n = int(round(fa.beat_sec * sr)) if tech == "stop" else 0
        tail = np.zeros((2, 0), dtype=np.float32)
        if tech == "roll":
            c0 = _loop_roll(a_seg[0], sr, fa.beat_sec)
            c1 = _loop_roll(a_seg[1], sr, fa.beat_sec)
            a_seg = np.vstack([c0, c1])
        elif tech == "brake":
            br_n = int(round(1.2 * fa.beat_sec * sr))
            a_seg = np.vstack([_vinyl_brake(a_seg[0], sr, br_n), _vinyl_brake(a_seg[1], sr, br_n)])
        elif tech in ("echo", "wash"):
            t_len = int(round(4.0 * fa.beat_sec * sr))
            src = a_seg[:, max(0, a_seg.shape[1] - int(2 * fa.beat_sec * sr)):]
            padded = np.pad(src, ((0, 0), (0, t_len)))
            fx = apply_pedalboard_fx(
                padded, sr, hp_hz=260.0, lp_hz=6500.0,
                reverb_wet=0.65 if tech == "wash" else 0.18,
                delay_sec=0.5 * fa.beat_sec if tech == "echo" else 0.0,
                delay_mix=0.48 if tech == "echo" else 0.0,
            )
            tail = fx[:, src.shape[1]:src.shape[1] + t_len] * np.linspace(0.75, 0.0, t_len, dtype=np.float32)[None, :]

        b_start_idx = max(0, a_seg.shape[1] + gap_n + int(round(min(0, b_pickup_ms) / 1000.0 * sr)))
        tot_n = max(a_seg.shape[1] + tail.shape[1], b_start_idx + xb.shape[1])
        mix = np.zeros((2, tot_n), dtype=np.float32)
        mix[:, :a_seg.shape[1]] += a_seg
        if tail.shape[1]:
            mix[:, a_seg.shape[1]:a_seg.shape[1] + tail.shape[1]] += tail
        mix[:, b_start_idx:b_start_idx + xb.shape[1]] += xb
        cut_at_sec = round(b_start_idx / float(sr), 2)

    mix = apply_pedalboard_fx(mix, sr=sr, limit_db=-0.5)
    written = write_audio_stereo(out_path, mix, sr=sr)
    return {
        "path": str(written), "mode": "hifi_signalsmith_stereo", "duration_sec": round(mix.shape[1] / float(sr), 2),
        "transition_at_sec": cut_at_sec, "sample_rate": sr, "a_local": True, "b_local": True,
    }


def render_set_mix(engine: Any, plan_id: int, out_path: Optional[str | Path] = None,
                   max_solo_bars: int = 24, sr: int = 44100) -> dict[str, Any]:
    """'Car Test' full-set continuous mix renderer: stitches solo drop segments + studio transitions
    into one continuous `.flac`/`.wav` with a companion chapter timestamp list."""
    from .. import paths
    from .audition import _transitions
    from .edits import apply_pedalboard_fx, match_loudness_gain, studio_stretch_stereo
    from .stems import decode_stereo, write_audio_stereo

    plan = engine.store.plan(int(plan_id))
    tracks = plan["tracks"]
    txs = {int(r["pos"]): r for r in _transitions(engine, plan)}
    fs = {t["track_id"]: engine.features(t["track_id"]) for t in tracks}

    dst = Path(out_path) if out_path else (paths.previews_dir() / f"plan-{plan_id}-car-test.flac")
    segments: list[np.ndarray] = []
    chapters: list[dict[str, Any]] = []
    cursor_samples = 0
    ref_audio: Optional[np.ndarray] = None

    for idx, t_row in enumerate(tracks):
        pos = int(t_row["pos"])
        f = fs[str(t_row["track_id"])]
        s_bar = int(t_row["s"])
        l_bar = int(t_row["land"])
        e_bar = int(t_row["e"])
        tx_out = txs.get(pos)
        ov_out = int(tx_out["overlap"]) if (tx_out and tx_out.get("family") == "blend") else 0
        solo_end_bar = min(e_bar - ov_out, l_bar + max_solo_bars) if max_solo_bars > 0 else (e_bar - ov_out)
        solo_end_bar = max(s_bar + 4, min(f.n_bars, solo_end_bar))

        # Skip incoming overlap if previous track already blended over our `[s_bar .. l_bar]`
        prev_tx = txs.get(pos - 1)
        solo_start_bar = l_bar if (prev_tx and prev_tx.get("family") == "blend") else s_bar
        t0 = f.time_at(max(1, solo_start_bar)) or 0.0
        t1 = f.time_at(min(f.n_bars, max(solo_start_bar + 2, solo_end_bar))) or (t0 + 16 * f.bar_sec)

        chapters.append({
            "pos": pos,
            "track_id": f.id,
            "title": f.title,
            "artist": f.artist,
            "start_sec": round(cursor_samples / float(sr), 2),
            "bpm": f.bpm,
        })

        if is_local_audio(f.folder_path):
            seg, _ = decode_stereo(Path(f.folder_path), target_sr=sr, start_sec=t0, duration_sec=max(1.0, t1 - t0))
        else:
            mono = synthesize_anlz_slice(f, t0, t1, sr=sr)
            seg = np.vstack([mono, mono])
        if ref_audio is None:
            ref_audio = seg
        else:
            seg = seg * match_loudness_gain(seg, ref_audio)
        segments.append(seg)
        cursor_samples += seg.shape[1]

        # Render transition bridge to next track
        if tx_out and idx + 1 < len(tracks):
            fb = fs[str(tracks[idx + 1]["track_id"])]
            tmp_tx_file = paths.media_root() / "tmp" / f"cartx_{plan_id}_{pos}.flac"
            prev_res = render_transition_preview(f, fb, tx_out, tmp_tx_file, pre_bars=0, post_bars=2, sr=sr, hi_fi=True)
            tx_seg, _ = decode_stereo(Path(prev_res["path"]), target_sr=sr)
            try:
                Path(prev_res["path"]).unlink()
            except Exception:
                pass
            segments.append(tx_seg)
            cursor_samples += tx_seg.shape[1]

    full = np.concatenate(segments, axis=1) if segments else np.zeros((2, sr), dtype=np.float32)
    full = apply_pedalboard_fx(full, sr=sr, limit_db=-0.5)
    written = write_audio_stereo(dst, full, sr=sr)
    chap_path = written.with_suffix(".chapters.json")
    chap_path.write_text(json.dumps(chapters, indent=2), encoding="utf-8")
    return {
        "path": str(written),
        "chapters_path": str(chap_path),
        "duration_min": round(full.shape[1] / float(sr) / 60.0, 2),
        "tracks": len(chapters),
    }
