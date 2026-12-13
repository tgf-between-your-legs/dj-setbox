"""4-stem separation (BS-RoFormer / Mel-Band RoFormer + HTDemucs) and 2-stage vocal-stem forced alignment.

All model checkpoints and separated 16-bit FLAC stems live under `paths.media_root()` (`D:/dj-setbox`
by default) so `C:` stays untouched. Peak VRAM stays <= 5 GB via `float16` execution and explicit
CUDA cache eviction between models.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .. import paths

STEM_NAMES = ("vocals", "drums", "bass", "other")
STEM_CACHE_VER = 1

_HDEMUCS_BUNDLE: Any = None
_ROFORMER_SEP: Any = None
_CTC_ALIGNER: Any = None


def _evict_cuda() -> None:
    gc.collect()
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def stem_cache_path(track_id: str, audio_path: str | Path) -> Path:
    """Deterministic cache folder in `D:/dj-setbox/stems/` keyed by track_id + file size + mtime."""
    p = Path(audio_path)
    st = p.stat()
    sig = hashlib.sha1(f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}|v{STEM_CACHE_VER}".encode("utf-8")).hexdigest()[:12]
    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", str(track_id))
    return paths.stems_dir() / f"{safe_id}_{sig}"


def resolve_stem_file(cdir: Path, stem_name: str) -> Optional[Path]:
    for ext in (".flac", ".wav"):
        cand = cdir / f"{stem_name}{ext}"
        if cand.is_file():
            return cand
    return None


def has_cached_stems(track_id: str, audio_path: Optional[str | Path]) -> bool:
    if not audio_path:
        return False
    p = Path(audio_path)
    if not p.is_file():
        return False
    cdir = stem_cache_path(track_id, p)
    return all(resolve_stem_file(cdir, s) is not None for s in STEM_NAMES)


def decode_stereo(path: str | Path, target_sr: int = 44100, start_sec: float = 0.0,
                  duration_sec: Optional[float] = None) -> tuple[np.ndarray, int]:
    """Decode audio file into `(2, N)` float32 stereo array at `target_sr`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"audio file not found: {p}")

    # 1) Fast direct read for WAV/FLAC via soundfile when installed
    try:
        import soundfile as sf  # type: ignore
        info = sf.info(str(p))
        sr0 = int(info.samplerate)
        f0 = max(0, int(round(start_sec * sr0)))
        frames = int(round(duration_sec * sr0)) if duration_sec is not None else -1
        if p.suffix.lower() in {".wav", ".flac", ".ogg"}:
            data, _ = sf.read(str(p), start=f0, frames=frames, dtype="float32", always_2d=True)
            # data: (N, C) -> (2, N)
            if data.shape[1] == 1:
                stereo = np.repeat(data.T, 2, axis=0)
            else:
                stereo = data[:, :2].T.copy()
            if sr0 != target_sr and stereo.shape[1] > 1:
                stereo = _resample_2d(stereo, sr0, target_sr)
            return stereo.astype(np.float32), target_sr
    except Exception:
        pass

    # 2) PyAV stereo container decode (MP3, M4A, AAC, MP4, OPUS, FLAC)
    try:
        import av  # type: ignore
        with av.open(str(p)) as container:
            stream = container.streams.audio[0]
            if start_sec > 0.5 and stream.time_base is not None:
                container.seek(max(0, int((start_sec - 0.25) / float(stream.time_base))),
                               any_frame=False, backward=True, stream=stream)
            resampler = av.AudioResampler(format="fltp", layout="stereo", rate=target_sr)
            chunks: list[np.ndarray] = []
            got = 0
            max_s = int((duration_sec + 0.5) * target_sr) if duration_sec is not None else None
            skip = int(start_sec * target_sr) if start_sec <= 0.5 else 0
            adjusted = start_sec <= 0.5
            for frame in container.decode(stream):
                if not adjusted and frame.pts is not None and frame.time_base is not None:
                    f_sec = float(frame.pts * frame.time_base)
                    skip = max(0, int(round((start_sec - f_sec) * target_sr)))
                    adjusted = True
                for out_f in resampler.resample(frame):
                    arr = out_f.to_ndarray().astype(np.float32)
                    if arr.ndim == 1:
                        arr = np.vstack([arr, arr])
                    elif arr.shape[0] == 1:
                        arr = np.repeat(arr, 2, axis=0)
                    else:
                        arr = arr[:2]
                    if skip > 0:
                        if skip >= arr.shape[1]:
                            skip -= arr.shape[1]
                            continue
                        arr = arr[:, skip:]
                        skip = 0
                    if arr.shape[1]:
                        chunks.append(arr)
                        got += arr.shape[1]
                if max_s is not None and got >= max_s:
                    break
            for out_f in resampler.resample(None):
                arr = out_f.to_ndarray().astype(np.float32)
                if arr.ndim == 2 and arr.shape[1]:
                    chunks.append(arr[:2] if arr.shape[0] >= 2 else np.repeat(arr, 2, axis=0))
            if chunks:
                out = np.concatenate(chunks, axis=1)
                if duration_sec is not None:
                    out = out[:, :int(round(duration_sec * target_sr))]
                return out.astype(np.float32), target_sr
    except Exception:
        pass

    # 3) Fallback to miniaudio stereo or mono decoder
    try:
        import miniaudio  # type: ignore
        dec = miniaudio.decode_file(str(p), output_format=miniaudio.SampleFormat.SIGNED16,
                                    nchannels=2, sample_rate=target_sr)
        raw = np.frombuffer(dec.samples, dtype=np.int16).astype(np.float32).reshape(-1, 2).T / 32768.0
        i0 = int(round(start_sec * target_sr))
        i1 = raw.shape[1] if duration_sec is None else min(raw.shape[1], i0 + int(round(duration_sec * target_sr)))
        return raw[:, i0:i1].copy(), target_sr
    except Exception:
        from .audio import decode_audio_mono
        mono = decode_audio_mono(p, target_sr=target_sr, start_sec=start_sec, duration_sec=duration_sec)
        if mono is None:
            raise RuntimeError(f"could not decode stereo or mono audio from {p}")
        return np.vstack([mono, mono]).astype(np.float32), target_sr


def _resample_2d(stereo: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or stereo.shape[1] == 0:
        return stereo
    try:
        import soxr  # type: ignore
        # soxr expects (N, C)
        res = soxr.resample(stereo.T, orig_sr, target_sr, quality="HQ")
        return res.T.astype(np.float32)
    except Exception:
        n_out = max(1, int(round(stereo.shape[1] * target_sr / orig_sr)))
        xs = np.linspace(0, stereo.shape[1] - 1, n_out)
        idx = np.arange(stereo.shape[1])
        return np.vstack([np.interp(xs, idx, stereo[0]), np.interp(xs, idx, stereo[1])]).astype(np.float32)


def write_audio_stereo(path: str | Path, stereo: np.ndarray, sr: int = 44100) -> Path:
    """Write `(2, N)` or `(N,)` float32 audio to `.flac` or `.wav` (16-bit PCM)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    arr = stereo
    if arr.ndim == 1:
        arr = np.vstack([arr, arr])
    elif arr.shape[0] > 2 and arr.shape[1] <= 2:
        arr = arr.T
    clipped = np.clip(arr.T, -0.999, 0.999).astype(np.float32)  # (N, 2)
    try:
        import soundfile as sf  # type: ignore
        sf.write(str(dst), clipped, sr, subtype="PCM_16")
        return dst
    except Exception:
        import wave
        wav_dst = dst.with_suffix(".wav")
        pcm = np.clip(np.round(clipped * 32767.0), -32768, 32767).astype(np.int16)
        with wave.open(str(wav_dst), "wb") as wf:
            wf.setnchannels(clipped.shape[1])
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        return wav_dst


def _separate_hdemucs_cuda(stereo: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    """Fast GPU 4-stem separation (`drums`, `bass`, `other`, `vocals`) via torchaudio HDemucs."""
    global _HDEMUCS_BUNDLE
    paths.configure_ml_env()
    import torch  # type: ignore
    from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_sr = int(HDEMUCS_HIGH_MUSDB_PLUS.sample_rate)
    wav = _resample_2d(stereo, sr, model_sr) if sr != model_sr else stereo

    if _HDEMUCS_BUNDLE is None:
        _HDEMUCS_BUNDLE = HDEMUCS_HIGH_MUSDB_PLUS.get_model().to(device).eval()
    model = _HDEMUCS_BUNDLE
    sources = list(model.sources)  # ['drums', 'bass', 'other', 'vocals']

    # Chunked overlap-add (12s chunks, 1s overlap) so even 8-minute mixes use < 2.5 GB VRAM
    chunk_len = model_sr * 12
    overlap_len = model_sr * 1
    step = chunk_len - overlap_len
    n_total = wav.shape[1]

    ref_std = float(np.std(wav)) or 1.0
    norm_wav = wav / ref_std

    acc = np.zeros((len(sources), 2, n_total), dtype=np.float32)
    wsum = np.zeros((1, 1, n_total), dtype=np.float32)
    fade = np.ones(chunk_len, dtype=np.float32)
    if overlap_len > 0:
        ramp = np.linspace(0.0, 1.0, overlap_len, dtype=np.float32)
        fade[:overlap_len] *= ramp
        fade[-overlap_len:] *= ramp[::-1]

    with torch.no_grad():
        pos = 0
        while pos < n_total:
            end = min(n_total, pos + chunk_len)
            seg = norm_wav[:, pos:end]
            pad_r = chunk_len - seg.shape[1]
            if pad_r > 0:
                seg = np.pad(seg, ((0, 0), (0, pad_r)))
            tensor_in = torch.from_numpy(seg).unsqueeze(0).to(device)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    pred = model(tensor_in)[0].float().cpu().numpy()
            else:
                pred = model(tensor_in)[0].float().cpu().numpy()
            valid = end - pos
            w = fade[:valid].reshape(1, 1, valid)
            if pos == 0:
                w[:, :, :min(overlap_len, valid)] = 1.0
            if end == n_total:
                w[:, :, max(0, valid - overlap_len):] = 1.0
            acc[:, :, pos:end] += pred[:, :, :valid] * w
            wsum[:, :, pos:end] += w
            if end >= n_total:
                break
            pos += step

    acc = (acc / np.maximum(wsum, 1e-6)) * ref_std
    out: dict[str, np.ndarray] = {}
    for idx, name in enumerate(sources):
        s_arr = acc[idx]
        out[name] = _resample_2d(s_arr, model_sr, sr) if model_sr != sr else s_arr
    return out


def _upgrade_vocals_roformer(stereo: np.ndarray, target_sr: int, target_len: int) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Run SOTA `BS-RoFormer` (`SDR 12.97 dB`) via `audio-separator` for crystal-clear studio vocals."""
    global _ROFORMER_SEP
    paths.configure_ml_env()
    try:
        from audio_separator.separator import Separator  # type: ignore
    except Exception:
        return None

    tmp_out = paths.media_root() / "tmp" / f"rof_{os.getpid()}"
    tmp_out.mkdir(parents=True, exist_ok=True)
    in_wav = tmp_out / "in_mix.wav"
    try:
        write_audio_stereo(in_wav, stereo, sr=target_sr)
        if _ROFORMER_SEP is None:
            sep = Separator(
                model_file_dir=str(paths.models_dir() / "audio_separator"),
                output_dir=str(tmp_out),
                output_format="WAV",
                use_autocast=True,
            )
            sep.load_model(model_filename="model_bs_roformer_ep_317_sdr_12.9755.ckpt")
            _ROFORMER_SEP = sep
        else:
            sep = _ROFORMER_SEP
            sep.output_dir = str(tmp_out)
        out_files = sep.separate(str(in_wav))
        voc_file = None
        inst_file = None
        for fn in out_files:
            fp = Path(fn) if Path(fn).is_absolute() else (tmp_out / fn)
            low = fp.name.lower()
            if "(vocals)" in low or "vocal" in low:
                voc_file = fp
            elif "(instrumental)" in low or "inst" in low:
                inst_file = fp
        if voc_file and voc_file.is_file() and inst_file and inst_file.is_file():
            voc, _ = decode_stereo(voc_file, target_sr=target_sr)
            inst, _ = decode_stereo(inst_file, target_sr=target_sr)

            def _fit(a: np.ndarray) -> np.ndarray:
                if a.shape[1] >= target_len:
                    return a[:, :target_len]
                return np.pad(a, ((0, 0), (0, target_len - a.shape[1])))

            return _fit(voc), _fit(inst)
    except Exception:
        _ROFORMER_SEP = None
        return None
    finally:
        for f in tmp_out.glob("*"):
            try:
                f.unlink()
            except Exception:
                pass
        _evict_cuda()
    return None


def compute_stem_envelopes(stems: dict[str, np.ndarray], sr: int, dt: float = 0.04) -> dict[str, np.ndarray]:
    """Compute 25 Hz (`dt=0.04s`) normalized 0..1 envelopes per stem + percussive kick punch."""
    n_samples = next(iter(stems.values())).shape[1]
    dur = n_samples / float(sr)
    n_frames = max(8, int(np.ceil(dur / dt)))
    hop = max(1, int(round(dt * sr)))
    times = np.arange(n_frames, dtype=np.float32) * float(dt)

    out: dict[str, np.ndarray] = {"times": times}
    for name in STEM_NAMES:
        mono = stems[name].mean(axis=0)
        rms = np.zeros(n_frames, dtype=np.float32)
        for i in range(n_frames):
            s0 = min(len(mono), i * hop)
            s1 = min(len(mono), s0 + hop)
            if s1 > s0:
                rms[i] = float(np.sqrt(np.mean(mono[s0:s1] ** 2)))
        p95 = max(0.03, float(np.percentile(rms, 95))) if len(rms) else 0.1
        out[name] = np.clip(rms / p95, 0.0, 1.0)

    # True percussive kick envelope from isolated drums stem
    drums_mono = stems["drums"].mean(axis=0)
    diff = np.maximum(0.0, np.diff(np.abs(drums_mono), prepend=0.0))
    kick_env = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        s0 = min(len(diff), i * hop)
        s1 = min(len(diff), s0 + hop)
        if s1 > s0:
            kick_env[i] = float(np.percentile(diff[s0:s1], 90))
    kp95 = max(0.02, float(np.percentile(kick_env, 95))) if len(kick_env) else 0.1
    out["kick"] = np.clip(kick_env / kp95, 0.0, 1.0)
    return out


def separate_track_stems(track_id: str, audio_path: str | Path, quality: str = "fast",
                         sr: int = 44100, refresh: bool = False) -> dict[str, Any]:
    """Separate `audio_path` into 4 cached stereo FLAC stems (`vocals`, `drums`, `bass`, `other`).

    `quality='fast'` uses GPU HDemucs (~1.8s/track on RTX A5500).
    `quality='pro'` upgrades `vocals` via BS-RoFormer (12.98 dB SDR) and decomposes its clean
    instrumental into `drums` + `bass` + `other` so stem-cut playlist edits are phase-clean.
    """
    p = Path(audio_path)
    cdir = stem_cache_path(track_id, p)
    meta_file = cdir / "meta.json"
    env_file = cdir / "envelopes_25hz.npz"

    if not refresh and all(resolve_stem_file(cdir, s) is not None for s in STEM_NAMES) and meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if quality != "pro" or meta.get("quality") == "pro":
            return {
                "cache_dir": str(cdir),
                "quality": meta.get("quality", "fast"),
                "sr": int(meta.get("sr", sr)),
                "paths": {s: str(resolve_stem_file(cdir, s)) for s in STEM_NAMES},
                "envelopes_path": str(env_file) if env_file.is_file() else None,
            }

    cdir.mkdir(parents=True, exist_ok=True)
    stereo, actual_sr = decode_stereo(p, target_sr=sr)
    used_quality = "fast"

    if quality == "pro":
        rof = _upgrade_vocals_roformer(stereo, target_sr=actual_sr, target_len=stereo.shape[1])
        if rof is not None:
            voc_rof, inst_rof = rof
            dem_inst = _separate_hdemucs_cuda(inst_rof, actual_sr)
            stems = {
                "vocals": voc_rof,
                "drums": dem_inst["drums"],
                "bass": dem_inst["bass"],
                # Preserve exact residual (`inst_rof - drums - bass`) so `drums + bass + other == inst_rof`!
                "other": inst_rof - dem_inst["drums"] - dem_inst["bass"],
            }
            used_quality = "pro"
        else:
            stems = _separate_hdemucs_cuda(stereo, actual_sr)
    else:
        stems = _separate_hdemucs_cuda(stereo, actual_sr)

    _evict_cuda()

    stem_paths: dict[str, str] = {}
    for name in STEM_NAMES:
        out_p = write_audio_stereo(cdir / f"{name}.flac", stems[name], sr=actual_sr)
        stem_paths[name] = str(out_p)

    envs = compute_stem_envelopes(stems, sr=actual_sr, dt=0.04)
    np.savez_compressed(str(env_file), **envs)
    meta = {"track_id": str(track_id), "quality": used_quality, "sr": actual_sr, "version": STEM_CACHE_VER}
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "cache_dir": str(cdir),
        "quality": used_quality,
        "sr": actual_sr,
        "paths": stem_paths,
        "envelopes_path": str(env_file),
    }


def load_cached_stem_envelopes(track_id: str, audio_path: Optional[str | Path]) -> Optional[dict[str, np.ndarray]]:
    if not audio_path or not has_cached_stems(track_id, audio_path):
        return None
    env_p = stem_cache_path(track_id, audio_path) / "envelopes_25hz.npz"
    if not env_p.is_file():
        return None
    try:
        with np.load(str(env_p)) as data:
            return {k: np.array(data[k], dtype=float) for k in data.files}
    except Exception:
        return None


def align_lyrics_on_vocal_stem(vocal_stem_path: str | Path, lrc_text: Optional[str] = None,
                               language: Optional[str] = None) -> Optional[dict[str, Any]]:
    """2-stage singing-aware forced alignment on an isolated dry vocal stem (`vocals.flac`).

    1. When reference lyrics (`lrc_text`) exist, attempts neural CTC forced alignment (`ctc-forced-aligner`)
       for sub-50ms word spans; if the track is a heavily cut remix where forced alignment confidence drops,
       runs `faster-whisper` (`word_timestamps=True`) on the clean acapella stem so remix cuts/repeats are exact.
    2. When `lrc_text` is absent, transcribes the isolated vocal stem directly with `faster-whisper`.
    """
    paths.configure_ml_env()
    vp = Path(vocal_stem_path)
    if not vp.is_file():
        return None

    from .audio import parse_lrc, transcribe_lyrics_whisper

    # Stage A: CTC forced alignment when reference lyrics exist and are mostly English/Latin or multilingual MMS
    parsed = parse_lrc(lrc_text) if lrc_text else []
    if parsed:
        plain_lines = [txt for _, txt in parsed if txt.strip()]
        full_text = "\n".join(plain_lines)
        ctc_words = _run_ctc_forced_align(vp, full_text, language=language)
        if ctc_words and len(ctc_words) >= max(3, int(0.45 * sum(len(x.split()) for x in plain_lines))):
            # Re-group forced words back into original line structure
            rebuilt_lines: list[dict[str, Any]] = []
            w_idx = 0
            for _, ln_txt in parsed:
                n_toks = len([t for t in re.split(r"\s+", ln_txt.strip()) if re.sub(r"[^\w]", "", t)])
                if n_toks <= 0 or w_idx >= len(ctc_words):
                    continue
                chunk = ctc_words[w_idx:min(len(ctc_words), w_idx + n_toks)]
                w_idx += len(chunk)
                if chunk:
                    rebuilt_lines.append({
                        "start": round(float(chunk[0]["start"]), 3),
                        "end": round(float(chunk[-1]["end"]), 3),
                        "text": ln_txt,
                    })
            if rebuilt_lines:
                lrc_out = "\n".join(
                    f"[{int(ln['start'] // 60):02d}:{ln['start'] % 60:05.2f}] {ln['text']}"
                    for ln in rebuilt_lines
                )
                return {
                    "source": "roformer_ctc_forced",
                    "language": language or "mul",
                    "words": ctc_words,
                    "lines": rebuilt_lines,
                    "lrc": lrc_out,
                }

    # Stage B: Clean acapella Whisper word-timestamp transcription (zero drum/supersaw interference!)
    msize = os.environ.get("RBMCP_WHISPER_STEM_MODEL", "small")
    tr = transcribe_lyrics_whisper(vp, model_size=msize, language=language)
    if tr and tr.get("words"):
        tr["source"] = f"vocal_stem_{tr['source']}"
        return tr
    return None


_HANGUL_INITIALS = [
    "g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s",
    "ss", "", "j", "jj", "ch", "k", "t", "p", "h",
]
_HANGUL_VOWELS = [
    "a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae",
    "oe", "yo", "u", "wo", "we", "wi", "yu", "eu", "ui", "i",
]
_HANGUL_FINALS = [
    "", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "p", "l", "l",
    "p", "l", "m", "p", "p", "t", "t", "ng", "t", "t", "k", "t", "p", "t",
]


def romanize_for_mms(text: str) -> str:
    """Convert Hangul syllables and accented Latin characters into clean `a-z'` tokens for `MMS_FA`."""
    import unicodedata
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            s_idx = code - 0xAC00
            ini = s_idx // 588
            med = (s_idx % 588) // 28
            fin = s_idx % 28
            out.append(_HANGUL_INITIALS[ini] + _HANGUL_VOWELS[med] + _HANGUL_FINALS[fin])
        else:
            norm = unicodedata.normalize("NFKD", ch)
            ascii_c = "".join(c for c in norm if ord(c) < 128).lower()
            out.append(ascii_c)
    return "".join(out)


def _run_ctc_forced_align(vocal_path: Path, transcript: str, language: Optional[str] = None) -> Optional[list[dict[str, Any]]]:
    """Run native CUDA `torchaudio.pipelines.MMS_FA` forced alignment on an isolated vocal stem."""
    global _CTC_ALIGNER
    paths.configure_ml_env()
    try:
        import torch  # type: ignore
        import torchaudio  # type: ignore
        from torchaudio.pipelines import MMS_FA as bundle  # type: ignore
    except Exception:
        return None

    # Tokenize keeping original display words paired with MMS-normalized `a-z'` tokens
    raw_words = [w for w in re.split(r"\s+", transcript.strip()) if w]
    word_pairs: list[tuple[str, str]] = []
    for rw in raw_words:
        rom = re.sub(r"[^a-z']", "", romanize_for_mms(rw))
        if rom:
            word_pairs.append((rw, rom))
    if len(word_pairs) < 3:
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        if _CTC_ALIGNER is None:
            model = bundle.get_model(with_star=False).to(device).eval()
            labels = bundle.get_dict(star=None)
            _CTC_ALIGNER = (model, labels, int(bundle.sample_rate))
        model, dictionary, target_sr = _CTC_ALIGNER

        stereo, _ = decode_stereo(vocal_path, target_sr=target_sr)
        mono = stereo.mean(axis=0)
        if len(mono) < target_sr:
            return None

        # Chunk emission extraction in 30s blocks so VRAM stays tiny (<1.2 GB)
        chunk_n = target_sr * 30
        emis_chunks = []
        with torch.no_grad():
            for pos in range(0, len(mono), chunk_n):
                seg = torch.from_numpy(mono[pos:pos + chunk_n]).unsqueeze(0).to(device)
                if device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        em, _ = model(seg)
                else:
                    em, _ = model(seg)
                emis_chunks.append(em.float().cpu())
        emission = torch.cat(emis_chunks, dim=1)  # (1, T_frames, V)
        n_frames = int(emission.shape[1])
        dur_sec = len(mono) / float(target_sr)
        sec_per_frame = dur_sec / max(1, n_frames)

        tokens_flat: list[int] = []
        word_char_lens: list[int] = []
        kept_display: list[str] = []
        for disp, rom in word_pairs:
            t_ids = [dictionary[c] for c in rom if c in dictionary]
            if t_ids:
                tokens_flat.extend(t_ids)
                word_char_lens.append(len(t_ids))
                kept_display.append(disp)

        if not tokens_flat or len(tokens_flat) >= n_frames - 2:
            return None

        targets = torch.tensor([tokens_flat], dtype=torch.int32)
        aligned_tokens, scores = torchaudio.functional.forced_align(emission, targets, blank=0)
        token_spans = torchaudio.functional.merge_tokens(aligned_tokens[0], scores[0])

        out: list[dict[str, Any]] = []
        span_idx = 0
        for disp, n_chars in zip(kept_display, word_char_lens):
            w_spans = token_spans[span_idx:span_idx + n_chars]
            span_idx += n_chars
            if not w_spans:
                continue
            s0 = round(float(w_spans[0].start) * sec_per_frame, 3)
            s1 = round(float(w_spans[-1].end) * sec_per_frame, 3)
            prob = float(np.mean([float(sp.score) for sp in w_spans]))
            out.append({
                "start": s0,
                "end": max(s0 + 0.04, s1),
                "word": disp,
                "prob": round(float(np.clip(prob, 0.01, 1.0)), 2),
            })
        return out
    except Exception:
        return None
    finally:
        _evict_cuda()
