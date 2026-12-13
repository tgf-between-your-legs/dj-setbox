"""Tier-3 local neural audio intelligence (`D:/dj-setbox`):

1. `Beat This!` (`CPJKU/beat_this`): DBN-free RoPE Transformer beat & downbeat tracking — catches
   mis-gridded MV rips, intro/bridge dialogue skits, half-bar (`+-2` beat) offsets, and beat-3 flips.
2. `EDMFormer` (`edm98`) + `MuQ` (`OpenMuQ`) multi-resolution SSL structure & chorus-closure scoring —
   separates EDM `{intro, buildup, drop, breakdown, outro, silence}` from vocal/K-pop hook spans so
   choruses are never sliced mid-hook and fakeouts aren't mistaken for real drops.
3. Human EDM Cue Priors (`CUE-DETR` / `EDM-CUE` $r_8, r_{16}$ phrase-aligned switch-point heatmaps) —
   flags whenever heuristic landing/exit picks diverge from human DJ expectations.
4. `MuQ-MuLan` vibe/semantic embeddings + Asymmetric 4-Stem Mashability (`COCOLA`-style harmonic &
   percussive stem coherence) — scores whether Track A's vocals/synths actually lock over Track B's
   incoming drums/riser.
"""
from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import os
import re
import traceback
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .. import paths
from .features import TrackFeatures

ML_CACHE_VER = 1

_BEAT_THIS_MODEL: Any = None
_MUQ_MODEL: Any = None
_MULAN_MODEL: Any = None
_EDMFORMER_PIPE: Any = None

LOG = logging.getLogger(__name__)

# Last failure per optional neural backend (`edmformer`, `muq`), so silent `None` fallbacks are debuggable.
LAST_ML_ERRORS: dict[str, str] = {}


def _record_ml_error(kind: str, exc: BaseException) -> None:
    msg = f"{type(exc).__name__}: {exc}"
    LAST_ML_ERRORS[kind] = msg + "\n" + "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
    LOG.warning("ml backend %s failed: %s", kind, msg)


def _patch_hf_attn_impl(model: Any, impl: Optional[str] = None) -> int:
    """Make `muq` / `MusicFM` conformer encoders work under `transformers>=5`. Returns patch count.

    1. `Wav2Vec2ConformerEncoder` now reads `config._attn_implementation`, but `muq` builds the encoder
       from a plain `EasyDict` config that lacks it -> set it on every config missing it (`impl`, or
       auto: `sdpa` for rotary/no position embeddings, `eager` for `relative`).
    2. The v5 encoder dropped the `output_hidden_states` kwarg (hidden states are recorded only by
       `PreTrainedModel` hooks), so `out["hidden_states"]` raises `KeyError`. Re-create the v4 tuple
       (input to each layer + final `layer_norm` output, i.e. `num_layers + 1` entries) with hooks.
    """
    import inspect

    seen: set[int] = set()
    n = 0
    for mod in model.modules():
        cfg = getattr(mod, "config", None)
        if cfg is not None and id(cfg) not in seen:
            seen.add(id(cfg))
            if getattr(cfg, "_attn_implementation", None) is None:
                # `sdpa` ignores `position_bias`, so only `relative` position embeddings need `eager`;
                # rotary (MuQ / MusicFM) gets memory-efficient SDPA (eager on 420 s windows needs ~7 GB).
                use = impl or ("eager" if getattr(cfg, "position_embeddings_type", None) == "relative" else "sdpa")
                try:
                    setattr(cfg, "_attn_implementation", use)
                    n += 1
                except Exception:
                    pass
        if type(mod).__name__ != "Wav2Vec2ConformerEncoder" or getattr(mod, "_rbmcp_hs_patched", False):
            continue
        orig = mod.forward
        try:
            if "output_hidden_states" in inspect.signature(orig).parameters:
                continue  # transformers<5 still returns hidden states natively
        except (TypeError, ValueError):
            pass
        mod.forward = _hidden_states_forward(mod, orig)
        mod._rbmcp_hs_patched = True
        n += 1
    return n


def _hidden_states_forward(enc: Any, orig: Any) -> Any:
    def forward(hidden_states, attention_mask=None, output_hidden_states=False,
                output_attentions=False, return_dict=True, **kwargs):
        if not output_hidden_states:
            return orig(hidden_states, attention_mask=attention_mask)
        from transformers.modeling_outputs import BaseModelOutput  # type: ignore

        caps: list[Any] = []

        def _pre(_m, args, kw):
            caps.append(args[0] if args else kw["hidden_states"])

        def _post(_m, _inp, out):
            caps.append(out)

        hooks = [layer.register_forward_pre_hook(_pre, with_kwargs=True) for layer in enc.layers]
        hooks.append(enc.layer_norm.register_forward_hook(_post))
        try:
            out = orig(hidden_states, attention_mask=attention_mask)
        finally:
            for h in hooks:
                h.remove()
        return BaseModelOutput(last_hidden_state=out.last_hidden_state, hidden_states=tuple(caps))

    return forward


def edm98_asset_paths() -> dict[str, Path]:
    """Locations of the EDMFormer config/checkpoints and MusicFM source tree under `models_dir()/edm98`.

    Assets come from https://github.com/25ohms/EDM-98 (`configs/edmformer.yaml`, Git-LFS
    `data/checkpoints/{model.pt,pretrained_msd.pt,msd_stats.json}`) and https://github.com/minzwon/musicfm.
    Override the root with `RBMCP_EDM98_DIR`.
    """
    root = Path(os.environ.get("RBMCP_EDM98_DIR") or (paths.models_dir() / "edm98"))
    return {
        "root": root,
        "config_path": root / "configs" / "edmformer.yaml",
        "checkpoint_path": root / "checkpoints" / "model.pt",
        "musicfm_stat_path": root / "checkpoints" / "msd_stats.json",
        "musicfm_model_path": root / "checkpoints" / "pretrained_msd.pt",
        "musicfm_src": root / "third_party" / "musicfm",
    }

VIBE_PROMPTS = [
    "festival big room EDM mainstage drop with punchy kick and laser lead",
    "euphoric melodic bass EDM singalong vocal anthem",
    "heavy trap dubstep half-time bass drop",
    "groovy tech house four on the floor club beat",
    "energetic k-pop dance pop vocal chorus hook",
    "emotional atmospheric piano synth breakdown",
]


def _evict_cuda() -> None:
    gc.collect()
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def ml_available() -> dict[str, bool]:
    """Report which optional `[ml]` backends are importable in the active Python environment."""
    paths.configure_ml_env()
    status = {
        "torch": False,
        "cuda": False,
        "beat_this": False,
        "edm98": False,
        "muq": False,
        "audio_separator": False,
        "mms_forced_aligner": False,
        "python_stretch": False,
        "pedalboard": False,
    }
    try:
        import torch  # type: ignore
        import torchaudio  # type: ignore
        status["torch"] = True
        status["cuda"] = bool(torch.cuda.is_available())
        status["mms_forced_aligner"] = hasattr(torchaudio.pipelines, "MMS_FA")
    except Exception:
        pass
    for key, mod in (
        ("beat_this", "beat_this"),
        ("edm98", "edm98"),
        ("muq", "muq"),
        ("audio_separator", "audio_separator"),
        ("python_stretch", "python_stretch"),
        ("pedalboard", "pedalboard"),
    ):
        try:
            __import__(mod)
            status[key] = True
        except Exception:
            pass
    return status


def _cache_file(track_id: str, audio_path: str | Path, kind: str) -> Path:
    p = Path(audio_path)
    st = p.stat()
    sig = hashlib.sha1(f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}|{kind}|v{ML_CACHE_VER}".encode("utf-8")).hexdigest()[:12]
    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", str(track_id))
    return paths.ml_cache_dir() / f"{safe_id}_{kind}_{sig}.json"


# ----------------------------------------------------------------------------- 1. Beat This! DBN-Free Grid Auditor
def analyze_beats_neural(f: TrackFeatures, audio_path: Optional[str | Path] = None,
                         refresh: bool = False) -> Optional[dict[str, Any]]:
    """Run `CPJKU/beat_this` (DBN-free RoPE Transformer) and audit Rekordbox's `PQTZ` beatgrid."""
    global _BEAT_THIS_MODEL
    ap = Path(audio_path or f.folder_path or "")
    if not ap.is_file():
        return None
    cfile = _cache_file(f.id, ap, "beats")
    if not refresh and cfile.is_file():
        try:
            return json.loads(cfile.read_text(encoding="utf-8"))
        except Exception:
            pass

    paths.configure_ml_env()
    try:
        import torch  # type: ignore
        from beat_this.inference import File2Beats  # type: ignore
    except Exception:
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        if _BEAT_THIS_MODEL is None:
            _BEAT_THIS_MODEL = File2Beats(checkpoint_path="final0", device=device, dbn=False)
        beats_arr, downbeats_arr = _BEAT_THIS_MODEL(str(ap))
        bt_beats = np.asarray(beats_arr, dtype=float)
        bt_dbs = np.asarray(downbeats_arr, dtype=float)
    except Exception:
        return None
    finally:
        _evict_cuda()

    if len(bt_beats) < 8 or len(bt_dbs) < 2:
        return None

    res = compare_beats_to_rekordbox(f, bt_beats, bt_dbs)
    cfile.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def compare_beats_to_rekordbox(f: TrackFeatures, bt_beats: np.ndarray, bt_dbs: np.ndarray) -> dict[str, Any]:
    """Audit Rekordbox `PQTZ` (`f.times`, `f.beats`, `f.db`) against DBN-free `Beat This!` predictions."""
    ibis = np.diff(bt_beats)
    valid_ibi = ibis[(ibis >= 0.22) & (ibis <= 1.1)]
    neural_bpm = round(float(60.0 / np.median(valid_ibi)), 2) if len(valid_ibi) else float(f.bpm)

    # Detect non-musical intro skits & mid-song beatless dialogue gaps (>= 3.5s without neural beats)
    skit_windows: list[dict[str, Any]] = []
    if float(bt_beats[0]) >= 3.5:
        skit_windows.append({
            "kind": "intro_skit_or_ambient",
            "from_sec": 0.0,
            "to_sec": round(float(bt_beats[0]), 2),
            "to_bar": int(round(float(bt_beats[0]) / max(0.25, f.bar_sec))) + 1,
        })
    for idx, gap in enumerate(ibis):
        if float(gap) >= max(3.5, 2.2 * f.bar_sec):
            t0, t1 = float(bt_beats[idx]), float(bt_beats[idx + 1])
            b0 = int(np.searchsorted(f.times[f.db], t0)) + 1 if len(f.db) else 1
            b1 = int(np.searchsorted(f.times[f.db], t1)) + 1 if len(f.db) else b0
            skit_windows.append({
                "kind": "mid_song_skit_or_breakdown_pause",
                "from_sec": round(t0, 2),
                "to_sec": round(t1, 2),
                "from_bar": b0,
                "to_bar": b1,
                "duration_sec": round(t1 - t0, 2),
            })

    if len(f.times) < 8 or len(f.db) < 2:
        return {
            "neural_bpm": neural_bpm,
            "rekordbox_bpm": f.bpm,
            "bpm_mismatch": abs(neural_bpm - f.bpm) > 2.0,
            "suggested_grid_fix": 0,
            "phase_confidence": 0.0,
            "median_jitter_ms": 0.0,
            "piecewise_phase": [],
            "skit_windows": skit_windows,
        }

    # Match each neural downbeat to the nearest Rekordbox beat and check its `beats` phase (1..4)
    rb_times = f.times.astype(float)
    rb_beats = f.beats.astype(int)
    matched_phases: list[tuple[int, int, float]] = []  # (bar_approx, beat_in_bar 1..4, err_ms)
    for db_t in bt_dbs:
        if db_t < rb_times[0] - 0.25 or db_t > rb_times[-1] + 0.25:
            continue
        j = int(np.argmin(np.abs(rb_times - db_t)))
        err_ms = (db_t - rb_times[j]) * 1000.0
        if abs(err_ms) <= max(180.0, f.beat_sec * 380.0):
            bar_idx = int(np.searchsorted(f.db, j, side="right"))
            matched_phases.append((max(1, bar_idx), int(rb_beats[j]), float(err_ms)))

    if not matched_phases:
        return {
            "neural_bpm": neural_bpm,
            "rekordbox_bpm": f.bpm,
            "bpm_mismatch": abs(neural_bpm - f.bpm) > 2.0,
            "suggested_grid_fix": 0,
            "phase_confidence": 0.0,
            "median_jitter_ms": 99.0,
            "piecewise_phase": [],
            "skit_windows": skit_windows,
        }

    # Convert Rekordbox beat-in-bar (1,2,3,4) where neural downbeat landed into `grid_fix` offset:
    # beat 1 -> 0, beat 2 -> +1, beat 3 -> -2, beat 4 -> -1
    to_offset = {1: 0, 2: 1, 3: -2, 4: -1}
    offsets = [to_offset.get(b_num, 0) for _, b_num, _ in matched_phases]
    counts = {off: offsets.count(off) for off in (0, 1, -2, -1)}
    best_off = max(counts, key=counts.get)
    conf = round(counts[best_off] / max(1, len(offsets)), 3)
    jitter_ms = round(float(np.median([abs(e) for _, _, e in matched_phases])), 1)

    # Piecewise phase check (8-downbeat sliding blocks) to catch mid-song beat-3 fakeout flips!
    piecewise: list[dict[str, Any]] = []
    win = 8
    cur_off = best_off
    if len(matched_phases) >= 16:
        for k in range(0, len(matched_phases) - win + 1, 4):
            sub = [to_offset.get(x[1], 0) for x in matched_phases[k:k + win]]
            maj = max((0, 1, -2, -1), key=lambda o: sub.count(o))
            if sub.count(maj) >= 6 and maj != cur_off:
                piecewise.append({
                    "from_bar": matched_phases[k][0],
                    "beat_offset": maj,
                    "confidence": round(sub.count(maj) / float(win), 2),
                })
                cur_off = maj

    # Check half/double tempo vs true BPM mismatch
    ratio = neural_bpm / max(1.0, float(f.bpm))
    bpm_mismatch = not any(abs(ratio - r) < 0.025 for r in (1.0, 0.5, 2.0))

    return {
        "neural_bpm": neural_bpm,
        "rekordbox_bpm": round(float(f.bpm), 2),
        "bpm_ratio": round(ratio, 3),
        "bpm_mismatch": bpm_mismatch,
        "suggested_grid_fix": int(best_off) if conf >= 0.58 else 0,
        "phase_confidence": conf,
        "phase_histogram": {str(k): v for k, v in counts.items()},
        "median_jitter_ms": jitter_ms,
        "piecewise_phase": piecewise,
        "skit_windows": skit_windows,
        "n_downbeats": len(bt_dbs),
    }


# ----------------------------------------------------------------------------- 2. EDMFormer + MuQ Structure & Human Cue Priors
def analyze_structure_and_cues(f: TrackFeatures, audio_path: Optional[str | Path] = None,
                               stem_envs: Optional[dict[str, np.ndarray]] = None,
                               refresh: bool = False) -> Optional[dict[str, Any]]:
    """Extract EDM section labels (`EDMFormer` / `MuQ` SSL), vocal chorus closure, and `EDM-CUE` priors."""
    ap = Path(audio_path or f.folder_path or "")
    if not ap.is_file() or f.n_bars < 4:
        return None
    cfile = _cache_file(f.id, ap, "struct_cues")
    if not refresh and cfile.is_file():
        try:
            return json.loads(cfile.read_text(encoding="utf-8"))
        except Exception:
            pass

    paths.configure_ml_env()
    LAST_ML_ERRORS.pop("edmformer", None)
    LAST_ML_ERRORS.pop("muq", None)

    # 1) Try native `edm98` (`EDMFormer`) segmenter if checkpoints are present
    edmformer_segs = _try_edmformer(ap)

    # 2) Extract multi-layer `MuQ` SSL bar embeddings + `MuQ-MuLan` semantic vibe tags
    muq_info = _extract_muq_bar_features(f, ap)

    # 3) Synthesize unified bar-level EDM roles, chorus-closure curve, and human cue priors ($r_8 / r_{16}$)
    res = build_neural_structure_priors(f, edmformer_segs=edmformer_segs, muq_info=muq_info, stem_envs=stem_envs)
    # Don't pin a degraded result in the cache when an installed backend failed at runtime (OOM, CUDA
    # fault, ...); a missing optional package is a stable condition and is cached as before.
    transient = [k for k in ("edmformer", "muq") if k in LAST_ML_ERRORS
                 and not LAST_ML_ERRORS[k].startswith(("ModuleNotFoundError", "ImportError"))]
    if transient:
        res["ml_errors"] = {k: LAST_ML_ERRORS[k].splitlines()[0] for k in transient}
    else:
        cfile.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def _try_edmformer(audio_path: Path) -> Optional[list[dict[str, Any]]]:
    """Run `edm98` (`EDMFormer`) structural segmentation if checkpoints are installed.

    The `edm98` wheel resolves its config/checkpoints relative to `site-packages`, which never exist,
    so every asset path is passed explicitly from `edm98_asset_paths()`.
    """
    global _EDMFORMER_PIPE
    paths.configure_ml_env()
    assets = edm98_asset_paths()
    try:
        missing = [str(assets[k]) for k in ("config_path", "checkpoint_path", "musicfm_stat_path",
                                            "musicfm_model_path", "musicfm_src") if not assets[k].exists()]
        if missing:
            raise FileNotFoundError("EDMFormer assets missing: " + ", ".join(missing))
        os.environ.setdefault("MUSICFMPATH", str(assets["musicfm_src"]))
        import torch  # type: ignore
        from edm98.inference import create_pipeline, predict_with_pipeline  # type: ignore
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if _EDMFORMER_PIPE is None:
            pipe = create_pipeline(
                device=dev,
                config_path=str(assets["config_path"]),
                checkpoint_path=str(assets["checkpoint_path"]),
                musicfm_stat_path=str(assets["musicfm_stat_path"]),
                musicfm_model_path=str(assets["musicfm_model_path"]),
                hf_cache_dir=str(paths.models_dir() / "hf"),
            )
            # MuQ's encoder config is an EasyDict lacking `_attn_implementation` (transformers>=5)
            for sub in (getattr(pipe, "muq_model", None), getattr(pipe, "musicfm_model", None)):
                if sub is not None:
                    _patch_hf_attn_impl(sub)
            _EDMFORMER_PIPE = pipe
        raw = predict_with_pipeline(_EDMFORMER_PIPE, audio_path)
        if isinstance(raw, list) and raw:
            LAST_ML_ERRORS.pop("edmformer", None)
            return [
                {"start": round(float(s.get("start", 0.0)), 2),
                 "end": round(float(s.get("end", 0.0)), 2),
                 "label": str(s.get("label", "")).lower()}
                for s in raw if isinstance(s, dict)
            ]
        raise RuntimeError(f"EDMFormer returned no segments ({type(raw).__name__})")
    except Exception as exc:
        _record_ml_error("edmformer", exc)
        return None
    finally:
        _evict_cuda()


def _extract_muq_bar_features(f: TrackFeatures, audio_path: Path) -> Optional[dict[str, Any]]:
    """Compute `MuQ` / `MuQ-MuLan` bar-level SSL novelty, repetition closure, and EDM vibe embeddings."""
    global _MULAN_MODEL
    try:
        import torch  # type: ignore
        from muq import MuQMuLan  # type: ignore
    except Exception as exc:
        _record_ml_error("muq", exc)
        return None

    from .audio import decode_audio_mono
    wav_24k = decode_audio_mono(audio_path, target_sr=24000)
    if wav_24k is None or len(wav_24k) < 24000 * 4:
        LAST_ML_ERRORS["muq"] = f"audio decode failed or too short: {audio_path}"
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        if _MULAN_MODEL is None:
            mdl = MuQMuLan.from_pretrained("OpenMuQ/MuQ-MuLan-large")
            # transformers>=5: MuQ's EasyDict conformer config lacks `_attn_implementation`
            _patch_hf_attn_impl(mdl)
            _MULAN_MODEL = mdl.to(device).eval()
        model = _MULAN_MODEL

        # Embed sliding 8-second windows every 2 bars to build structural novelty & section embeddings
        sr = 24000
        win_s = 8.0
        win_n = int(win_s * sr)
        bar_starts = [float(f.times[j]) for j in f.db]
        step_bars = 2
        win_bars: list[int] = list(range(1, f.n_bars + 1, step_bars))
        batch_wavs = []
        for b in win_bars:
            t0 = max(0.0, bar_starts[b - 1])
            i0 = min(max(0, len(wav_24k) - win_n), int(round(t0 * sr)))
            seg = wav_24k[i0:i0 + win_n]
            if len(seg) < win_n:
                seg = np.pad(seg, (0, win_n - len(seg)))
            batch_wavs.append(seg)

        embeds_list = []
        bs = 16
        with torch.no_grad():
            for k in range(0, len(batch_wavs), bs):
                t_in = torch.from_numpy(np.stack(batch_wavs[k:k + bs])).to(device)
                if device == "cuda":
                    # fp16 overflows inside MuQ-MuLan (all-NaN embeddings); bf16 matches fp32 (cos >= 0.998)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        emb = model(wavs=t_in).float().cpu().numpy()
                else:
                    emb = model(wavs=t_in).float().cpu().numpy()
                embeds_list.append(emb)
            text_emb = model(texts=VIBE_PROMPTS).float().cpu().numpy()

        E = np.concatenate(embeds_list, axis=0)  # (W, D)
        if not np.isfinite(E).all() or not np.isfinite(text_emb).all():
            raise FloatingPointError("MuQ-MuLan produced non-finite embeddings")
        norms = np.linalg.norm(E, axis=1, keepdims=True)
        E_norm = E / np.maximum(norms, 1e-8)
        t_norms = np.linalg.norm(text_emb, axis=1, keepdims=True)
        T_norm = text_emb / np.maximum(t_norms, 1e-8)

        # Global vibe similarity
        mean_emb = E_norm.mean(axis=0)
        mean_emb = mean_emb / max(float(np.linalg.norm(mean_emb)), 1e-8)
        vibe_scores = (T_norm @ mean_emb).tolist()
        vibes = sorted(
            [{"vibe": p, "score": round(float(s), 3)} for p, s in zip(VIBE_PROMPTS, vibe_scores)],
            key=lambda x: -x["score"],
        )

        # Structural boundary novelty from cosine distance across adjacent windows (`SongFormer`/`EDMFormer` kernel)
        novelty_w = np.zeros(len(win_bars), dtype=float)
        for idx in range(1, len(win_bars)):
            prev_mean = E_norm[max(0, idx - 2):idx].mean(axis=0)
            next_mean = E_norm[idx:min(len(win_bars), idx + 2)].mean(axis=0)
            prev_mean /= max(float(np.linalg.norm(prev_mean)), 1e-8)
            next_mean /= max(float(np.linalg.norm(next_mean)), 1e-8)
            novelty_w[idx] = float(np.clip(1.0 - np.dot(prev_mean, next_mean), 0.0, 1.0))

        # Interpolate back to every 1-based bar 1..n_bars
        all_bars = np.arange(1, f.n_bars + 1, dtype=float)
        bar_novelty = np.interp(all_bars, np.array(win_bars, dtype=float), novelty_w)
        if bar_novelty.max() > 1e-6:
            bar_novelty = bar_novelty / float(np.percentile(bar_novelty, 98) or 1.0)

        # Save compact zone embeddings (intro/build, main drop, outro) for fast cross-track compatibility
        q1 = max(1, len(E_norm) // 4)
        q3 = max(q1 + 1, (3 * len(E_norm)) // 4)
        LAST_ML_ERRORS.pop("muq", None)
        return {
            "bar_novelty": np.clip(bar_novelty, 0.0, 1.0).round(3).tolist(),
            "top_vibes": vibes[:3],
            "track_embed": mean_emb.round(4).tolist(),
            "intro_embed": E_norm[:q1].mean(axis=0).round(4).tolist(),
            "drop_embed": E_norm[q1:q3].mean(axis=0).round(4).tolist(),
            "outro_embed": E_norm[q3:].mean(axis=0).round(4).tolist(),
        }
    except Exception as exc:
        _record_ml_error("muq", exc)
        return None
    finally:
        _evict_cuda()


def build_neural_structure_priors(f: TrackFeatures, edmformer_segs: Optional[list[dict[str, Any]]] = None,
                                  muq_info: Optional[dict[str, Any]] = None,
                                  stem_envs: Optional[dict[str, np.ndarray]] = None) -> dict[str, Any]:
    """Fuse `EDMFormer`, `MuQ` SSL novelty, and separated 4-stem contours into human DJ cue priors ($r_8/r_{16}$)."""
    nb = f.n_bars
    bar_starts = np.array([float(f.times[j]) for j in f.db], dtype=float)
    muq_nov = np.array(muq_info["bar_novelty"], dtype=float) if (muq_info and len(muq_info.get("bar_novelty") or []) == nb) else np.zeros(nb)

    # Compute per-bar separated stem energies if available, else fall back to TrackFeatures
    voc_bar = np.zeros(nb, dtype=float)
    bass_bar = np.zeros(nb, dtype=float)
    drum_bar = np.zeros(nb, dtype=float)
    if stem_envs is not None and "times" in stem_envs:
        st_t = stem_envs["times"]
        for b in range(nb):
            t0 = bar_starts[b]
            t1 = bar_starts[b + 1] if b + 1 < nb else (t0 + f.bar_sec)
            i0 = int(np.searchsorted(st_t, t0))
            i1 = max(i0 + 1, int(np.searchsorted(st_t, t1)))
            voc_bar[b] = float(stem_envs["vocals"][i0:min(len(st_t), i1)].mean())
            bass_bar[b] = float(stem_envs["bass"][i0:min(len(st_t), i1)].mean())
            drum_bar[b] = float(stem_envs["drums"][i0:min(len(st_t), i1)].mean())
    else:
        B = f.bars
        bass_bar = B[:, 0] if len(B) == nb else np.zeros(nb)
        voc_bar = B[:, 3] if len(B) == nb else np.zeros(nb)
        drum_bar = f.micro_bars[:, 0] if len(f.micro_bars) == nb else bass_bar

    # Map EDMFormer segments onto bars when present
    neural_roles = [""] * nb
    if edmformer_segs:
        for b in range(nb):
            mid_t = bar_starts[b] + 0.5 * f.bar_sec
            for seg in edmformer_segs:
                if seg["start"] <= mid_t < seg["end"]:
                    neural_roles[b] = seg["label"]
                    break

    # Vocal chorus / hook continuity guard (`SongFormer` principle: never cut across sustained vocal hook!)
    vocal_hook_closure = np.zeros(nb + 1, dtype=float)
    for b in range(2, nb):
        prev_v = float(voc_bar[max(0, b - 4):b - 1].mean())
        next_v = float(voc_bar[b - 1:min(nb, b + 3)].mean())
        # Strong closure when a vocal hook finishes entering an instrumental/breakdown bar
        if prev_v >= 0.42 and next_v <= 0.22:
            vocal_hook_closure[b] = round(float(prev_v - next_v) + 0.35 * float(muq_nov[b - 1]), 3)
        elif prev_v >= 0.50 and next_v >= 0.50 and float(voc_bar[b - 1]) >= 0.52:
            # Penalise cutting straight through an active sustained vocal chorus!
            vocal_hook_closure[b] = -0.65

    # CUE-DETR / EDM-CUE $r_8, r_{16}$ human switch-point heatmap:
    # Human EDM cues concentrate on 8/16-bar structural transitions where drum/bass energy steps up (DROP/IN)
    # or steps down cleanly with vocal closure (MIX OUT).
    cue_in_priors: list[dict[str, Any]] = []
    drop_priors: list[dict[str, Any]] = []
    cue_out_priors: list[dict[str, Any]] = []

    s_heur = f.strength
    for b in range(1, nb):
        idx = b - 1
        nov = 0.55 * float(s_heur[b] if b < len(s_heur) else 0.0) + 0.45 * float(muq_nov[idx])
        prev_bd = float(0.55 * bass_bar[max(0, idx - 4):idx].mean() + 0.45 * drum_bar[max(0, idx - 4):idx].mean()) if idx > 0 else 0.0
        next_bd = float(0.55 * bass_bar[idx:min(nb, idx + 4)].mean() + 0.45 * drum_bar[idx:min(nb, idx + 4)].mean())
        step_up = next_bd - prev_bd
        step_down = prev_bd - next_bd
        phrase_bonus = 0.20 if (b - 1) % 16 == 0 else (0.12 if (b - 1) % 8 == 0 else (0.04 if (b - 1) % 4 == 0 else -0.10))
        edmf_drop = 0.35 if neural_roles[idx] == "drop" and (idx == 0 or neural_roles[idx - 1] != "drop") else 0.0
        edmf_break = 0.30 if neural_roles[idx] in ("breakdown", "outro") and (idx > 0 and neural_roles[idx - 1] == "drop") else 0.0

        if b >= 5 and (step_up >= 0.18 or edmf_drop > 0) and next_bd >= 0.42 and not f.is_break(b):
            d_sc = round(nov + 0.85 * max(0.0, step_up) + phrase_bonus + edmf_drop, 3)
            if d_sc >= 0.55:
                drop_priors.append({"bar": b, "sec": round(float(bar_starts[idx]), 2), "score": d_sc,
                                    "neural_role": neural_roles[idx] or f.role(b)})

        if b <= max(33, int(nb * 0.55)) and (b == 1 or nov >= 0.35):
            in_sc = round(0.5 * nov + 0.35 * (1.0 - prev_bd) + phrase_bonus + (0.25 if b == 1 else 0.0), 3)
            if in_sc >= 0.42:
                cue_in_priors.append({"bar": b, "sec": round(float(bar_starts[idx]), 2), "score": in_sc})

        if b >= 17 and (step_down >= 0.12 or vocal_hook_closure[b] >= 0.25 or edmf_break > 0):
            out_sc = round(nov + 0.65 * max(0.0, step_down) + 0.55 * vocal_hook_closure[b] + phrase_bonus + edmf_break, 3)
            if out_sc >= 0.48:
                cue_out_priors.append({"bar": b, "sec": round(float(bar_starts[idx]), 2), "score": out_sc,
                                       "vocal_closure": round(float(vocal_hook_closure[b]), 2)})

    drop_priors.sort(key=lambda x: -x["score"])
    cue_in_priors.sort(key=lambda x: -x["score"])
    cue_out_priors.sort(key=lambda x: -x["score"])

    return {
        "has_edmformer": bool(edmformer_segs),
        "has_muq": bool(muq_info),
        "has_stems": stem_envs is not None,
        "top_vibes": (muq_info or {}).get("top_vibes") or [],
        "track_embed": (muq_info or {}).get("track_embed"),
        "intro_embed": (muq_info or {}).get("intro_embed"),
        "drop_embed": (muq_info or {}).get("drop_embed"),
        "outro_embed": (muq_info or {}).get("outro_embed"),
        "vocal_hook_closure": vocal_hook_closure.round(3).tolist(),
        "drop_priors": drop_priors[:6],
        "cue_in_priors": cue_in_priors[:6],
        "cue_out_priors": cue_out_priors[:8],
    }


# ----------------------------------------------------------------------------- 3. Asymmetric Stem Mashability (COCOLA + MuQ)
def score_stem_mashability(fa: TrackFeatures, fb: TrackFeatures, a_start_bar: int, a_end_bar: int,
                           b_start_bar: int, b_end_bar: int) -> dict[str, Any]:
    """Compute asymmetric stem coherence (`COCOLA`-style harmonic + percussive + `MuQ` latent fit)
    over candidate blend window `A[a_start..a_end]` + `B[b_start..b_end]`.

    Returns `harmonic_coherence` (0..1), `percussive_coherence` (0..1), `muq_coherence` (0..1),
    `overall` (0..1), and `needs_stem_edit` (`None | 'strip_b_drums_bass' | 'bridge_mashup'`).
    """
    from .stems import decode_stereo, has_cached_stems, resolve_stem_file, stem_cache_path

    # 1) Fast MuQ zone embedding similarity if cached on `deep["ml_struct"]`
    muq_sim = 0.55
    ma = ((fa.deep or {}).get("ml_struct") or {}).get("outro_embed")
    mb = ((fb.deep or {}).get("ml_struct") or {}).get("intro_embed")
    if ma and mb and len(ma) == len(mb):
        va = np.asarray(ma, dtype=float)
        vb = np.asarray(mb, dtype=float)
        na = float(np.linalg.norm(va)) or 1.0
        nb_n = float(np.linalg.norm(vb)) or 1.0
        muq_sim = float(np.clip(0.5 + 0.5 * np.dot(va / na, vb / nb_n), 0.0, 1.0))

    # 2) True 4-stem harmonic + percussive coherence when separated FLAC stems are cached
    if has_cached_stems(fa.id, fa.folder_path) and has_cached_stems(fb.id, fb.folder_path):
        try:
            ca = stem_cache_path(fa.id, Path(fa.folder_path))
            cb = stem_cache_path(fb.id, Path(fb.folder_path))
            ta0 = fa.time_at(max(1, a_start_bar)) or 0.0
            ta1 = fa.time_at(min(fa.n_bars, max(a_start_bar + 1, a_end_bar))) or (ta0 + 8.0)
            tb0 = fb.time_at(max(1, b_start_bar)) or 0.0
            tb1 = fb.time_at(min(fb.n_bars, max(b_start_bar + 1, b_end_bar))) or (tb0 + 8.0)
            dur_a = max(1.0, min(24.0, ta1 - ta0))
            dur_b = max(1.0, min(24.0, tb1 - tb0))

            sr = 22050
            a_harm = (decode_stereo(resolve_stem_file(ca, "vocals"), sr, ta0, dur_a)[0].mean(0)
                      + decode_stereo(resolve_stem_file(ca, "other"), sr, ta0, dur_a)[0].mean(0))
            b_harm = (decode_stereo(resolve_stem_file(cb, "vocals"), sr, tb0, dur_b)[0].mean(0)
                      + decode_stereo(resolve_stem_file(cb, "other"), sr, tb0, dur_b)[0].mean(0))
            a_perc = (decode_stereo(resolve_stem_file(ca, "drums"), sr, ta0, dur_a)[0].mean(0)
                      + 0.7 * decode_stereo(resolve_stem_file(ca, "bass"), sr, ta0, dur_a)[0].mean(0))
            b_perc = (decode_stereo(resolve_stem_file(cb, "drums"), sr, tb0, dur_b)[0].mean(0)
                      + 0.7 * decode_stereo(resolve_stem_file(cb, "bass"), sr, tb0, dur_b)[0].mean(0))

            harm_sc = _chroma_consonance(a_harm, b_harm, sr)
            perc_sc, perc_clash = _percussive_coherence(a_perc, b_perc, sr, fa.bpm, fb.bpm)
            overall = round(0.45 * harm_sc + 0.35 * perc_sc + 0.20 * muq_sim, 3)
            rec = None
            if perc_clash and harm_sc >= 0.52:
                rec = "strip_b_drums_bass"
            elif overall < 0.44:
                rec = "bridge_mashup"
            return {
                "source": "stems_cocola_dsp",
                "harmonic_coherence": round(harm_sc, 3),
                "percussive_coherence": round(perc_sc, 3),
                "muq_coherence": round(muq_sim, 3),
                "overall": overall,
                "needs_stem_edit": rec,
            }
        except Exception:
            pass

    # 3) Lightweight fallback from Camelot + groove + sub-bass Hz when stems aren't separated yet
    from .. import rbcore
    _, cam_a = fa.key_at_bar(max(1, a_start_bar))
    _, cam_b = fb.key_at_bar(max(1, b_start_bar))
    rel = rbcore.camelot_relation(cam_a, cam_b)
    harm_fb = {3: 0.88, 2: 0.68, 1: 0.50, 0: 0.28}.get(int(rel["score"]), 0.55)
    g_clash = {fa.groove_type, fb.groove_type} == {"four_on_floor", "half_time"}
    perc_fb = 0.35 if g_clash else (0.85 if fb.win(b_start_bar, max(b_start_bar + 1, b_end_bar), 7) < 0.3 else 0.65)
    overall_fb = round(0.45 * harm_fb + 0.35 * perc_fb + 0.20 * muq_sim, 3)
    return {
        "source": "anlz_muq_fallback",
        "harmonic_coherence": round(harm_fb, 3),
        "percussive_coherence": round(perc_fb, 3),
        "muq_coherence": round(muq_sim, 3),
        "overall": overall_fb,
        "needs_stem_edit": "strip_b_drums_bass" if perc_fb < 0.50 and harm_fb >= 0.60 else None,
    }


def _chroma_consonance(xa: np.ndarray, xb: np.ndarray, sr: int) -> float:
    """12-pitch-class dyadic consonance (unison, P5, P4, M3/m3 vs semitone/tritone clash) on harmonic stems."""
    def _vec(x: np.ndarray) -> np.ndarray:
        if len(x) < 2048 or float(np.abs(x).max()) < 1e-4:
            return np.zeros(12, dtype=float)
        n_fft = 4096
        hop = 2048
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        valid = (freqs >= 80.0) & (freqs <= 2400.0)
        midi = np.round(69.0 + 12.0 * np.log2(np.maximum(freqs, 1.0) / 440.0)).astype(int) % 12
        acc = np.zeros(12, dtype=float)
        win = np.hanning(n_fft)
        for p in range(0, max(1, len(x) - n_fft), hop):
            mag = np.abs(np.fft.rfft(x[p:p + n_fft] * win))[valid] ** 1.3
            for c in range(12):
                acc[c] += float(mag[midi[valid] == c].sum())
        n = float(np.linalg.norm(acc))
        return acc / n if n > 1e-8 else np.zeros(12, dtype=float)

    ca, cb = _vec(xa), _vec(xb)
    if ca.sum() == 0 or cb.sum() == 0:
        return 0.90  # One side is harmonically silent -> zero harmonic fight!
    # Interval consonance weights for semitone distance d = 0..11
    cons_w = np.array([1.0, -0.85, -0.15, 0.55, 0.60, 0.70, -0.75, 0.85, 0.45, 0.50, -0.10, -0.70])
    score = 0.0
    for i in range(12):
        for j in range(12):
            score += ca[i] * cb[j] * cons_w[(j - i) % 12]
    return float(np.clip(0.5 + 0.65 * score, 0.05, 0.98))


def _percussive_coherence(pa: np.ndarray, pb: np.ndarray, sr: int, bpm_a: float, bpm_b: float) -> tuple[float, bool]:
    """Beat-normalized percussive onset envelope correlation + double-drum collision detector."""
    rms_a = float(np.sqrt(np.mean(pa ** 2))) if len(pa) else 0.0
    rms_b = float(np.sqrt(np.mean(pb ** 2))) if len(pb) else 0.0
    if rms_a < 0.015 or rms_b < 0.015:
        return 0.92, False  # Drumless build/outro -> effortless!

    # Resample B's onset envelope onto A's beat clock
    hop = 512
    ea = np.array([float(np.abs(pa[i:i + hop]).mean()) for i in range(0, len(pa) - hop, hop)])
    eb = np.array([float(np.abs(pb[i:i + hop]).mean()) for i in range(0, len(pb) - hop, hop)])
    if len(ea) < 8 or len(eb) < 8:
        return 0.65, False
    rate = (bpm_a / bpm_b) if bpm_b > 0 else 1.0
    eb_sync = np.interp(np.arange(0, len(eb), rate), np.arange(len(eb)), eb)
    m = min(len(ea), len(eb_sync))
    ea, eb_sync = ea[:m], eb_sync[:m]
    ea_z = ea - ea.mean()
    eb_z = eb_sync - eb_sync.mean()
    denom = (float(np.linalg.norm(ea_z)) * float(np.linalg.norm(eb_z))) or 1.0
    corr = float(np.dot(ea_z, eb_z) / denom)
    both_loud = rms_a >= 0.055 and rms_b >= 0.055
    clash = both_loud and corr < 0.28
    score = float(np.clip(0.58 + 0.42 * corr - (0.22 if both_loud else 0.0), 0.10, 0.96))
    return score, clash
