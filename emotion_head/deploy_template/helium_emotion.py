"""helium_emotion.py — drop-in replacement for auto_emotion.py (user-voice SER).

Predicts the AGENT's emotion from PersonaPlex's own signals, per 80ms step:
  * Helium final-layer hidden state  [1, 4096]  (transformer_out, fp32)
  * Mimi reply codes                 [1, 8, 1]  (latent via stateless RRVQ decode)
  * reply PCM prosody                (1920-sample frame DSP features)

Public surface mirrors auto_emotion.AutoEmotionManager so the server can swap
managers without further changes:
  __init__(args), start(), feed(pcm_i16, input_sr)  [no-op shim],
  feed_step(hidden, reply_codes, reply_pcm, mimi=None),
  feed_chunk(hidden_chunk, codes_chunk, pcm_chunk, mimi=None),
  current_emotion_id(default=0), current_emotion(), confidence(),
  reset_session(), stop()
plus module singletons init_helium_emotion_manager(args, ...) /
get_helium_emotion_manager().

Classes EmotionFusionHead / HysteresisSmoother / prosody_features are copies
of the training-side definitions (eh_common.py) so this file has no training
dependencies. (HysteresisSmoother.update gained an optional allow_switch flag;
with the default it behaves exactly like the training copy.)

HELIUM_EMOTION_RUNTIME_V3 — real-time safety (why lip-sync degraded in V2):
  feed_step() is called on the GPU PRODUCER THREAD, the same thread that runs
  Moshi -> FM -> render -> JPEG. In V2 every 80ms step ran the head there and
  ended in probs.cpu() (a GPU->CPU sync, 12.5x/s), plus a direct print/CSV
  flush to /workspace (a network volume on RunPod) on every switch. Any stall
  on that thread delays VIDEO while the already-queued AUDIO keeps playing on
  schedule -> the voice continues while the lips freeze / drift (see
  SMOOTHNESS_FIX.md: exactly the failure the AH server was hardened against).
  V3:
  * feed_step() only buffers GPU tensor references (no kernels, no sync).
  * Every `batch_steps` (default 12 = one 0.96s FM chunk; the FM reads the
    emotion once per chunk anyway) the head runs ONCE over the whole batch:
    one GRU call, one Mimi latent decode, ONE GPU->CPU copy. The GRU is
    causal, so this is numerically the same as 12 forward_step() calls.
  * All printing and CSV writing happens on a background daemon thread.
  * Steps inside a long assistant silence (whose output is discarded and
    whose GRU state is reset anyway) are not computed at all.

Live-vs-training parity fixes (V3):
  * Prosody d_rms (feature 1) is a frame-to-frame difference. V2 computed it
    on a single 1920-sample frame, so live d_rms was ALWAYS 0 while training
    saw real values -> systematic feature shift -> wrong predictions. V3
    carries the previous frame's log-RMS across steps/batches (bit-identical
    to the whole-clip computation used in training).
  * Only the first 8 audio codebooks are decoded (training sliced
    tokens[:, 1:1+8]; PersonaPlex can emit 16 = agent + predicted user).

Behaviour rules:
  * The GRU sees EVERY 80ms step (training clips were whole sequences), but
    the smoother is only advanced while the assistant is actually speaking
    (reply-frame RMS >= helium_gate_rms, the same 0.006 threshold used by the
    avatar speech gate and the Phase-B training mask).
  * The GRU context is reset after helium_gru_reset_silence_s of continuous
    assistant silence (a turn boundary; Phase B started every clip from a
    fresh state). Set it <= 0 to disable.
  * At most `max_switches_per_turn` emotion switches per assistant turn
    (default 1; a turn ends after `turn_gap_s` of assistant silence). This
    stops the expression from flip-flopping mid-sentence, which visibly
    fights the lip-sync. <= 0 = unlimited (V2 behaviour).
  * The smoother starts at the initial --emotion_id (V2 started at neutral
    while publishing the initial id, so the face snapped at the first
    spoken frame).
  * Smoother defaults come from config.json next to the head (written by
    training notebook 05); explicit CLI values > 0 override them.
  * Tunables without CLI flags are read from env vars (so an already-patched
    server needs no new argparse entries): HELIUM_BATCH_STEPS,
    HELIUM_MAX_SWITCHES_PER_TURN, HELIUM_TURN_GAP_S.
  * Every switch + a ~2 s heartbeat is appended to
    emotion_logs/helium_emotion_*.csv (IMTALKER_EMOTION_LOG_DIR override),
    plus a periodic "[HELIUM-EMOTION] stats" line with the head's cost.
"""
from __future__ import annotations

import csv
import json
import math
import os
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

SAMPLE_RATE = 24000
FRAME_HZ = 12.5
FRAME_SAMPLES = 1920
HELIUM_DIM = 4096
MIMI_LATENT_DIM = 512
PROSODY_DIM = 6
N_AUDIO_CODEBOOKS = 8
EMOTIONS = ["neutral", "happy", "sad", "angry"]
EMOTION_NAMES = {0: "neutral", 1: "happy", 2: "sad", 3: "angry"}


# ---------------------------------------------------------------------------
# DSP prosody — identical to eh_common.prosody_features
# ---------------------------------------------------------------------------
def prosody_features(pcm: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
    n_frames = max(1, math.ceil(pcm.shape[0] / FRAME_SAMPLES))
    pad = n_frames * FRAME_SAMPLES - pcm.shape[0]
    if pad:
        pcm = np.pad(pcm, (0, pad))
    x = pcm.reshape(n_frames, FRAME_SAMPLES)
    rms = np.sqrt(np.mean(x * x, axis=1) + 1e-12)
    log_rms = np.log(rms + 1e-8)
    d_rms = np.concatenate([[0.0], np.diff(log_rms)]).astype(np.float32)
    min_lag = int(sr / 500)
    max_lag = int(sr / 60)
    xw = x - x.mean(axis=1, keepdims=True)
    nfft = 1 << (2 * FRAME_SAMPLES - 1).bit_length()
    spec = np.fft.rfft(xw, n=nfft, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), n=nfft, axis=1)[:, :FRAME_SAMPLES]
    denom = ac[:, 0] + 1e-12
    seg = ac[:, min_lag:max_lag]
    lag = seg.argmax(axis=1) + min_lag
    voicing = (seg.max(axis=1) / denom).astype(np.float32)
    f0 = np.where(voicing > 0.3, sr / np.maximum(lag, 1), 0.0).astype(np.float32)
    logf0 = np.where(f0 > 0, np.log2(np.maximum(f0, 1e-3) / 110.0), 0.0).astype(np.float32)
    zcr = np.mean(np.abs(np.diff(np.signbit(x), axis=1)), axis=1).astype(np.float32)
    mags = np.abs(np.fft.rfft(x, axis=1))
    freqs = np.linspace(0.0, 1.0, mags.shape[1], dtype=np.float32)
    centroid = ((mags * freqs).sum(1) / (mags.sum(1) + 1e-12)).astype(np.float32)
    return np.stack([log_rms, d_rms, logf0, voicing, zcr, centroid], 1).astype(np.float32)


class StreamingProsody:
    """prosody_features() over a stream of frames, bit-identical to running it
    once over the whole concatenated clip (training). The only cross-frame
    feature is d_rms, so the previous frame's log-RMS is carried over."""

    def __init__(self) -> None:
        self._prev_log_rms = None

    def reset(self) -> None:
        self._prev_log_rms = None

    def __call__(self, pcm_frames: np.ndarray) -> np.ndarray:
        feats = prosody_features(pcm_frames)
        if self._prev_log_rms is not None:
            feats[0, 1] = np.float32(
                np.float32(feats[0, 0]) - np.float32(self._prev_log_rms))
        self._prev_log_rms = float(feats[-1, 0])
        return feats


# ---------------------------------------------------------------------------
# Fusion head — identical architecture/param names to eh_common.EmotionFusionHead
# ---------------------------------------------------------------------------
class EmotionFusionHead(torch.nn.Module):
    def __init__(self, helium_dim=HELIUM_DIM, mimi_dim=MIMI_LATENT_DIM,
                 pros_dim=PROSODY_DIM, d_helium=256, d_mimi=128, d_pros=32,
                 gru_hidden=256, gru_layers=2, n_classes=len(EMOTIONS),
                 p_drop=0.10, p_modality=0.15):
        super().__init__()
        import torch.nn as nn
        self.cfg = dict(helium_dim=helium_dim, mimi_dim=mimi_dim, pros_dim=pros_dim,
                        d_helium=d_helium, d_mimi=d_mimi, d_pros=d_pros,
                        gru_hidden=gru_hidden, gru_layers=gru_layers,
                        n_classes=n_classes, p_drop=p_drop, p_modality=p_modality)
        self.p_modality = float(p_modality)
        self.proj_helium = nn.Linear(helium_dim, d_helium)
        self.proj_mimi = nn.Linear(mimi_dim, d_mimi)
        self.proj_pros = nn.Linear(pros_dim, d_pros)
        d_in = d_helium + d_mimi + d_pros
        self.in_norm = nn.LayerNorm(d_in)
        self.gru = nn.GRU(d_in, gru_hidden, num_layers=gru_layers, batch_first=True,
                          dropout=p_drop if gru_layers > 1 else 0.0)
        self.out_norm = nn.LayerNorm(gru_hidden)
        self.head = nn.Linear(gru_hidden, n_classes)

    def _fuse(self, helium, mimi_lat, pros):
        import torch.nn.functional as F
        h = F.relu(self.proj_helium(helium))
        m = F.relu(self.proj_mimi(mimi_lat))
        p = F.relu(self.proj_pros(pros))
        return self.in_norm(torch.cat([h, m, p], dim=-1))

    def forward(self, helium, mimi_lat, pros):
        x = self._fuse(helium, mimi_lat, pros)
        y, _ = self.gru(x)
        return self.head(self.out_norm(y))

    def forward_step(self, helium, mimi_lat, pros, h=None):
        x = self._fuse(helium, mimi_lat, pros).unsqueeze(1)
        y, h = self.gru(x, h)
        return self.head(self.out_norm(y[:, 0])), h


# ---------------------------------------------------------------------------
# Hysteresis smoother — eh_common.HysteresisSmoother + optional allow_switch
# ---------------------------------------------------------------------------
class HysteresisSmoother:
    def __init__(self, n_classes=len(EMOTIONS), ema_alpha=0.4, enter_margin=0.15,
                 min_dwell_s=1.5, fps=FRAME_HZ, neutral_id=0):
        self.n_classes = n_classes
        self.ema_alpha = float(ema_alpha)
        self.enter_margin = float(enter_margin)
        self.min_dwell_frames = max(1, int(min_dwell_s * fps))
        self.neutral_id = int(neutral_id)
        self.reset()

    def reset(self):
        self._ema = None
        self._cur = self.neutral_id
        self._dwell = 0
        self.switches = 0
        self.steps = 0

    def update(self, probs, allow_switch: bool = True):
        p = np.asarray(probs, dtype=np.float64).reshape(-1)
        a = self.ema_alpha
        self._ema = p if self._ema is None else (1.0 - a) * self._ema + a * p
        cand = int(np.argmax(self._ema))
        switched = False
        if cand == self._cur:
            self._dwell += 1
        else:
            dwell_ok = self._dwell >= self.min_dwell_frames
            margin_ok = float(self._ema[cand]) >= float(self._ema[self._cur]) + self.enter_margin
            if allow_switch and dwell_ok and margin_ok:
                self._cur = cand
                self._dwell = 0
                self.switches += 1
                switched = True
            else:
                self._dwell += 1
        self.steps += 1
        return self._cur, float(self._ema[self._cur]), switched

    @property
    def current(self) -> int:
        return self._cur

    def switches_per_min(self) -> float:
        minutes = self.steps / FRAME_HZ / 60.0
        return self.switches / minutes if minutes > 0 else 0.0


# ---------------------------------------------------------------------------
# Head runner (holds GRU + prosody state across steps)
# ---------------------------------------------------------------------------
def _codes_8(codes) -> torch.Tensor:
    """Any of [1,K,1] / [K,1] / [K] (K >= 8) -> [1, 8, 1] long (agent codebooks)."""
    c = torch.as_tensor(codes).reshape(1, -1, 1)
    return c[:, :N_AUDIO_CODEBOOKS].long()


class EmotionHeadRunner:
    def __init__(self, head_path, device="cuda", temperature: float = 1.0):
        payload = torch.load(str(head_path), map_location="cpu", weights_only=False)
        cfg = dict(payload["cfg"])
        self.head = EmotionFusionHead(**cfg).to(device).eval()
        self.head.load_state_dict(payload["state_dict"])
        self.n_classes = int(cfg.get("n_classes", len(EMOTIONS)))
        self.device = device
        self.temperature = float(temperature or 1.0)
        self.prosody = StreamingProsody()
        self._h = None
        self.steps = 0

    def reset(self):
        """Drop the GRU context (turn boundary). Prosody continuity is kept."""
        self._h = None
        self.steps = 0

    def reset_stream(self):
        """New session: GRU context AND prosody history."""
        self.reset()
        self.prosody.reset()

    def _mimi_latent(self, codes_list, mimi, n):
        """codes_list: n entries (tensor or None) -> [1, n, 512] float32."""
        m = torch.zeros(1, n, MIMI_LATENT_DIM, device=self.device)
        if mimi is None:
            return m
        valid = [i for i, c in enumerate(codes_list) if c is not None]
        if not valid:
            return m
        codes = torch.cat([_codes_8(codes_list[i]).to(self.device) for i in valid], dim=-1)
        lat = mimi.quantizer.decode(codes)               # [1, 512, len(valid)] stateless
        m[0, valid] = lat[0].transpose(0, 1).float()
        return m

    @torch.no_grad()
    def update_step(self, helium_hidden, reply_codes=None, reply_pcm=None, mimi=None):
        """Single-step API (kept for compatibility / offline tests).
        helium_hidden: tensor [1, 4096] or [4096]; reply_codes: [1, K, 1] / [K];
        reply_pcm: float32 [1920]; mimi: live Mimi model. Returns probs [C]."""
        h = torch.as_tensor(helium_hidden, dtype=torch.float32).reshape(1, -1).to(self.device)
        m = self._mimi_latent([reply_codes], mimi, 1)[:, 0]
        pcm = np.zeros(FRAME_SAMPLES, np.float32) if reply_pcm is None else reply_pcm
        p = torch.from_numpy(self.prosody(np.asarray(pcm, np.float32))[-1:]).to(self.device)
        logits, self._h = self.head.forward_step(h, m, p, self._h)
        probs = torch.softmax(logits.float() / self.temperature, dim=-1)[0]
        self.steps += 1
        return probs.cpu().numpy()

    @torch.no_grad()
    def update_batch(self, hiddens, codes_list, pros, run_mask, mimi=None):
        """Run T consecutive steps in ONE pass (one GPU->CPU copy).

        hiddens:   list of T tensors ([1,1,4096] / [1,4096] / [4096])
        codes_list: list of T code tensors or None
        pros:      float32 ndarray [T, 6] (from self.prosody, all T steps)
        run_mask:  list of T bools. False = step lies inside a long silence:
                   its output is discarded and the GRU context is reset after
                   it, so it is skipped entirely (identical result).
        Returns probs [T, C] float32 (NaN rows for skipped steps)."""
        T = len(hiddens)
        out = np.full((T, self.n_classes), np.nan, dtype=np.float32)
        idx = [i for i in range(T) if run_mask[i]]
        if not idx:
            self._h = None
            return out
        H = torch.cat([torch.as_tensor(hiddens[i]).reshape(1, 1, -1) for i in idx], dim=1)
        H = H.to(device=self.device, dtype=torch.float32)
        M = self._mimi_latent([codes_list[i] for i in idx], mimi, len(idx))
        P = torch.from_numpy(np.ascontiguousarray(pros[idx], dtype=np.float32))
        P = P.unsqueeze(0).to(self.device)
        x = self.head._fuse(H, M, P)                     # [1, N, d_in]
        h = self._h
        logits = []
        seg_start = 0
        for k in range(1, len(idx) + 1):
            # segment boundary: end of list or a gap (skipped = reset) in time
            if k == len(idx) or idx[k] != idx[k - 1] + 1:
                if idx[seg_start] > 0 and not run_mask[idx[seg_start] - 1]:
                    h = None                              # reset happened before it
                y, h = self.head.gru(x[:, seg_start:k], h)
                logits.append(self.head.head(self.head.out_norm(y)))
                seg_start = k
        self._h = h if run_mask[T - 1] else None
        lg = torch.cat(logits, dim=1)[0]
        probs = torch.softmax(lg.float() / self.temperature, dim=-1)
        out[idx] = probs.cpu().numpy()                   # the ONE sync per batch
        # self.steps = GRU steps since the last context reset (V2 semantics)
        skipped = [i for i in range(T) if not run_mask[i]]
        if skipped:
            self.steps = sum(1 for i in idx if i > skipped[-1])
        else:
            self.steps += len(idx)
        return out


# ---------------------------------------------------------------------------
# Background log sink: printing / CSV I/O never runs on the GPU thread
# ---------------------------------------------------------------------------
class _BackgroundLog:
    def __init__(self, csv_path: Path | None, maxsize: int = 2048) -> None:
        self._q: "queue.Queue" = queue.Queue(maxsize=maxsize)
        self.dropped = 0
        self.csv_path = csv_path
        self._fh = None
        self._writer = None
        if csv_path is not None:
            try:
                csv_path.parent.mkdir(parents=True, exist_ok=True)
                self._fh = open(csv_path, "a", newline="")
                self._writer = csv.writer(self._fh)
                if self._fh.tell() == 0:
                    self._writer.writerow(
                        ["timestamp", "step", "raw_emotion", "emotion", "confidence", "switched"])
                    self._fh.flush()
            except Exception as exc:
                print(f"[HELIUM-EMOTION] csv log disabled ({exc!r})", flush=True)
                self._fh = None
                self._writer = None
                self.csv_path = None
        self._thread = threading.Thread(target=self._run, name="helium-emotion-log", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        rows_since_flush = 0
        while True:
            item = self._q.get()
            if item is None:
                break
            kind, payload = item
            try:
                if kind == "print":
                    sys.stdout.write(payload + "\n")
                    if self._q.empty():
                        sys.stdout.flush()
                elif kind == "row" and self._writer is not None:
                    row, urgent = payload
                    self._writer.writerow(row)
                    rows_since_flush += 1
                    if urgent or rows_since_flush >= 25 or self._q.empty():
                        self._fh.flush()
                        rows_since_flush = 0
            except Exception:
                pass
        try:
            if self._fh is not None:
                self._fh.close()
        except Exception:
            pass

    def _put(self, item) -> None:
        try:
            self._q.put_nowait(item)
        except queue.Full:
            self.dropped += 1

    def print(self, line: str) -> None:
        self._put(("print", line))

    def row(self, row: list, urgent: bool = False) -> None:
        if self._writer is not None:
            self._put(("row", (row, urgent)))

    def close(self) -> None:
        try:
            self._q.put(None, timeout=1.0)
            self._thread.join(timeout=2.0)
        except Exception:
            pass


def _env_or_arg(args, arg_name: str, env_name: str, default, cast):
    v = getattr(args, arg_name, None)
    if v is not None:
        try:
            return cast(v)
        except Exception:
            pass
    raw = os.environ.get(env_name, "")
    if raw.strip():
        try:
            return cast(raw)
        except Exception:
            pass
    return cast(default)


# ---------------------------------------------------------------------------
# Manager (AutoEmotionManager-compatible)
# ---------------------------------------------------------------------------
class HeliumEmotionManager:
    def __init__(self, args) -> None:
        self.args = args
        init_id = int(getattr(args, "emotion_id", 0))
        # The head only knows its 4 classes; anything else starts as neutral.
        self.initial_emotion_id = init_id if init_id in EMOTION_NAMES else 0
        self._emotion_id = self.initial_emotion_id
        self.head_path = str(getattr(args, "helium_head_path", "") or "helium_emotion_head_final.pt")
        self.device = str(getattr(args, "helium_head_device", "") or "cuda")
        self.temperature = float(getattr(args, "helium_temperature", 1.0))
        # Smoother defaults: explicit CLI value > 0 wins, else config.json next
        # to the head (training notebook 05 grid-search), else hardcoded.
        smooth_cfg = {}
        cfg_path = Path(self.head_path).with_name("config.json")
        if cfg_path.exists():
            try:
                smooth_cfg = json.loads(cfg_path.read_text()).get("smoother", {}) or {}
            except Exception:
                smooth_cfg = {}

        def _pick(arg_name, cfg_key, hard_default):
            v = float(getattr(args, arg_name, -1.0) or -1.0)
            if v > 0:
                return v
            return float(smooth_cfg.get(cfg_key, hard_default))

        # The smoother starts at the published initial emotion (V2 started it
        # at neutral, so the face snapped at the first spoken frame).
        self.smoother = HysteresisSmoother(
            ema_alpha=_pick("helium_ema_alpha", "ema_alpha", 0.4),
            enter_margin=_pick("helium_enter_margin", "enter_margin", 0.15),
            min_dwell_s=_pick("helium_min_dwell_s", "min_dwell_s", 1.5),
            neutral_id=self.initial_emotion_id,
        )
        # Smoother gating: only advance while the assistant is speaking
        # (same threshold as the avatar speech gate / Phase-B training mask).
        self.gate_rms = float(getattr(args, "helium_gate_rms", 0.006) or 0.006)
        # GRU context reset after this much continuous assistant silence
        # (turn boundary; <= 0 disables).
        self.gru_reset_silence_s = float(getattr(args, "helium_gru_reset_silence_s", 3.0) or 0.0)
        self._gru_reset_frames = max(0, int(self.gru_reset_silence_s * FRAME_HZ))
        # V3 tunables (env-var fallback so no new argparse entries are needed).
        self.batch_steps = max(1, _env_or_arg(args, "helium_batch_steps",
                                              "HELIUM_BATCH_STEPS", 12, int))
        self.max_switches_per_turn = _env_or_arg(args, "helium_max_switches_per_turn",
                                                 "HELIUM_MAX_SWITCHES_PER_TURN", 1, int)
        self.turn_gap_s = _env_or_arg(args, "helium_turn_gap_s", "HELIUM_TURN_GAP_S", 1.0, float)
        self._turn_gap_frames = max(1, int(round(self.turn_gap_s * FRAME_HZ)))
        self._silent_frames = 0
        self._turn_switches = 0
        self._lock = threading.Lock()
        self._generation = 0
        self._buf: list = []
        self._runner: EmotionHeadRunner | None = None
        self._mimi = None
        self.steps_fed = 0
        self.gated_steps = 0
        self.feed_errors = 0
        self._conf = 0.0
        self._log: _BackgroundLog | None = None
        self._log_path = None
        # cost stats (what the GPU thread pays)
        self._batches = 0
        self._batch_ms_sum = 0.0
        self._batch_ms_max = 0.0

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        t0 = time.perf_counter()
        if not Path(self.head_path).exists():
            raise FileNotFoundError(f"helium head not found: {self.head_path}")
        self._runner = EmotionHeadRunner(self.head_path, device=self.device,
                                         temperature=self.temperature)
        log_dir = os.environ.get("IMTALKER_EMOTION_LOG_DIR", "emotion_logs")
        self._log_path = Path(log_dir) / f"helium_emotion_{datetime.now():%Y%m%d_%H%M%S}.csv"
        self._log = _BackgroundLog(self._log_path)
        self._log_path = self._log.csv_path
        sm = self.smoother
        print(
            f"[HELIUM-EMOTION] enabled: head={self.head_path} device={self.device} "
            f"params={sum(p.numel() for p in self._runner.head.parameters())/1e6:.2f}M "
            f"initial_emotion={EMOTION_NAMES.get(self.initial_emotion_id, self.initial_emotion_id)} "
            f"smoother=(ema={sm.ema_alpha} margin={sm.enter_margin} dwell={sm.min_dwell_frames / FRAME_HZ:.2f}s) "
            f"gate_rms={self.gate_rms} gru_reset={self.gru_reset_silence_s}s "
            f"batch_steps={self.batch_steps} max_switches_per_turn={self.max_switches_per_turn} "
            f"turn_gap={self.turn_gap_s}s runtime=V3 "
            f"log={self._log_path} (loaded in {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    def attach_mimi(self, mimi) -> None:
        self._mimi = mimi

    def feed(self, pcm_i16, input_sr: int) -> None:
        """AutoEmotionManager call-site compatibility shim: the helium head does
        NOT listen to the user. Mic audio is ignored by design."""
        return

    # -- hot path (GPU producer thread) --------------------------------------
    def feed_step(self, helium_hidden, reply_codes=None, reply_pcm=None, mimi=None) -> None:
        """Called once per 80ms moshi step from the reply path. Never raises.
        Only buffers references; the head runs once per `batch_steps`."""
        try:
            if self._runner is None:
                return
            if mimi is not None and self._mimi is None:
                self._mimi = mimi
            if reply_pcm is None:
                pcm = np.zeros(FRAME_SAMPLES, np.float32)
            else:
                pcm = np.asarray(reply_pcm, dtype=np.float32).reshape(-1)
            codes = reply_codes.detach() if isinstance(reply_codes, torch.Tensor) else reply_codes
            hid = helium_hidden.detach() if isinstance(helium_hidden, torch.Tensor) else helium_hidden
            with self._lock:
                self._buf.append((hid, codes, pcm))
                if len(self._buf) < self.batch_steps:
                    return
                batch, self._buf = self._buf, []
                gen = self._generation
            self._process(batch, gen)
        except Exception as exc:
            self.feed_errors += 1
            if self.feed_errors <= 5 and self._log is not None:
                self._log.print(f"[HELIUM-EMOTION] feed error #{self.feed_errors}: {exc!r}")

    def flush(self) -> None:
        """Process any partially filled batch now (tests / end of stream)."""
        with self._lock:
            batch, self._buf = self._buf, []
            gen = self._generation
        if batch:
            self._process(batch, gen)

    def _process(self, batch: list, gen: int) -> None:
        t0 = time.perf_counter()
        T = len(batch)
        hiddens = [b[0] for b in batch]
        codes = [b[1] for b in batch]
        frames = np.stack([
            np.pad(b[2][:FRAME_SAMPLES], (0, max(0, FRAME_SAMPLES - b[2].shape[0])))
            for b in batch]).astype(np.float32)
        rms = np.sqrt(np.mean(frames * frames, axis=1))

        # Pass 1 (CPU): silence bookkeeping decides which steps need the GRU.
        speaking = [False] * T
        run_mask = [True] * T
        turn_end = [False] * T
        silent = self._silent_frames
        for i in range(T):
            if rms[i] < self.gate_rms:
                silent += 1
                if 0 < self._gru_reset_frames <= silent:
                    run_mask[i] = False      # output discarded + GRU reset after it
                if silent >= self._turn_gap_frames:
                    turn_end[i] = True
            else:
                silent = 0
                speaking[i] = True

        pros = self._runner.prosody(frames)                    # [T, 6], all steps
        probs = self._runner.update_batch(hiddens, codes, pros, run_mask, self._mimi)

        # Pass 2 (CPU): smoother + publish.
        with self._lock:
            if gen != self._generation:
                # Session was reset while this batch ran: drop its results and
                # the GRU/prosody state it advanced.
                self._runner.reset_stream()
                return
            self._silent_frames = silent
            for i in range(T):
                self.steps_fed += 1
                if turn_end[i]:
                    self._turn_switches = 0
                if not speaking[i]:
                    continue
                self.gated_steps += 1
                allow = self.max_switches_per_turn <= 0 or \
                    self._turn_switches < self.max_switches_per_turn
                prev = self._emotion_id
                eid, conf, switched = self.smoother.update(probs[i], allow_switch=allow)
                if switched:
                    self._turn_switches += 1
                    if self._log is not None:
                        self._log.print(
                            f"[HELIUM-EMOTION] {EMOTION_NAMES.get(prev)} -> "
                            f"{EMOTION_NAMES.get(eid)} (p={conf:.2f})")
                self._emotion_id = int(eid)
                self._conf = float(conf)
                self._log_row(int(np.argmax(probs[i])), int(eid), float(conf), bool(switched))
            ms = 1000.0 * (time.perf_counter() - t0)
            self._batches += 1
            self._batch_ms_sum += ms
            self._batch_ms_max = max(self._batch_ms_max, ms)
            if self._batches % 30 == 0 and self._log is not None:
                self._log.print(
                    f"[HELIUM-EMOTION] stats: batches={self._batches} "
                    f"head_ms/chunk avg={self._batch_ms_sum / self._batches:.2f} "
                    f"max={self._batch_ms_max:.2f} emotion={EMOTION_NAMES.get(self._emotion_id)} "
                    f"switches={self.smoother.switches} log_dropped={self._log.dropped}")
                self._batch_ms_max = 0.0

    def _log_row(self, raw_eid: int, eid: int, conf: float, switched: bool) -> None:
        if self._log is None:
            return
        if not switched and self.gated_steps % 25 != 0:
            return  # every switch + one heartbeat row per ~2s of speech
        self._log.row([datetime.now().isoformat(timespec="milliseconds"),
                       self.steps_fed, EMOTION_NAMES.get(raw_eid, raw_eid),
                       EMOTION_NAMES.get(eid, eid), f"{conf:.4f}", int(switched)],
                      urgent=switched)

    def feed_chunk(self, hidden_chunk, codes_chunk=None, pcm_chunk=None, mimi=None) -> None:
        """Convenience: feed a [T, 4096] chunk (e.g. 12 steps) at once."""
        T = int(hidden_chunk.shape[0])
        for t in range(T):
            codes = codes_chunk[t] if codes_chunk is not None else None
            pcm = None
            if pcm_chunk is not None:
                pcm = pcm_chunk[t * FRAME_SAMPLES:(t + 1) * FRAME_SAMPLES]
            self.feed_step(hidden_chunk[t], codes, pcm, mimi)

    # -- readers -------------------------------------------------------------
    def current_emotion_id(self, default: int = 0) -> int:
        with self._lock:
            return int(self._emotion_id)

    def current_emotion(self) -> str:
        return EMOTION_NAMES.get(self.current_emotion_id(), "neutral")

    def confidence(self) -> float:
        with self._lock:
            return float(self._conf)

    def reset_session(self) -> None:
        with self._lock:
            self._generation += 1
            self._buf = []
            self.smoother.reset()
            self._emotion_id = self.initial_emotion_id
            self._conf = 0.0
            self._silent_frames = 0
            self._turn_switches = 0
            if self._runner is not None:
                self._runner.reset_stream()

    def stop(self) -> None:
        if self._log is not None:
            self._log.close()
        self._log = None


# ---------------------------------------------------------------------------
# Module-level singleton (mirrors auto_emotion.py)
# ---------------------------------------------------------------------------
_MANAGER: HeliumEmotionManager | None = None


def init_helium_emotion_manager(args, mimi=None) -> HeliumEmotionManager | None:
    """Create and start the singleton. On ANY failure, helium mode is disabled
    and the caller keeps its previous emotion behaviour."""
    global _MANAGER
    if not bool(getattr(args, "helium_emotion", False)):
        return None
    try:
        mgr = HeliumEmotionManager(args)
        mgr.start()
        if mimi is not None:
            mgr.attach_mimi(mimi)
        _MANAGER = mgr
        return mgr
    except Exception as exc:
        print(f"[HELIUM-EMOTION] disabled ({exc!r})", flush=True)
        _MANAGER = None
        return None


def get_helium_emotion_manager() -> HeliumEmotionManager | None:
    return _MANAGER
