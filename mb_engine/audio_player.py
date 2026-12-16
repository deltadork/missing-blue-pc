"""Audio playback for Missing Blue: instant SPU2 ADPCM voices/SFX (AQPCM) and HD/BD/SQ BGM synth (AQBGM)."""

from __future__ import annotations

import math
import threading
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame

from .audio_seq import ProgramBank, SequenceData, decode_bd_samples, parse_hd, parse_sq
from .audio_vag import decode_spu2_adpcm
from .iso import PfwArchive
from .saves import get_save_dir

MIXER_RATE = 48000


def _strip_leading_zero_blocks(raw: bytes) -> bytes:
    """Skip leading 16-byte all-zero ADPCM blocks so voices start instantaneously."""
    pos = 0
    n = len(raw)
    while pos + 16 <= n:
        if raw[pos : pos + 16] == b"\x00" * 16:
            pos += 16
        else:
            break
    return raw[pos:] if pos < n else raw


def _resample_linear(pcm: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if len(pcm) == 0 or src_rate == dst_rate:
        return pcm
    ratio = src_rate / float(dst_rate)
    out_len = max(1, int(len(pcm) / ratio))
    x = np.arange(out_len, dtype=np.float32) * ratio
    idx0 = np.clip(np.floor(x).astype(np.int32), 0, len(pcm) - 1)
    idx1 = np.clip(idx0 + 1, 0, len(pcm) - 1)
    frac = x - idx0
    return (pcm[idx0] * (1.0 - frac) + pcm[idx1] * frac).astype(np.float32)


class AudioEngine:
    """Manages voice, SFX, and sequenced BGM playback via pygame.mixer."""

    def __init__(self, pcm_arc: PfwArchive, bgm_arc: PfwArchive):
        self.pcm_arc = pcm_arc
        self.bgm_arc = bgm_arc
        self.voice_volume = 0.9
        self.sfx_volume = 0.75
        self.bgm_volume = 0.65

        self._voice_ch: Optional[pygame.mixer.Channel] = None
        self._sfx_ch: Optional[pygame.mixer.Channel] = None
        self._ui_sfx_ch: Optional[pygame.mixer.Channel] = None
        self._bgm_ch: Optional[pygame.mixer.Channel] = None
        self._bgm_cache: Dict[int, pygame.mixer.Sound] = {}
        self._pcm_cache: Dict[int, np.ndarray] = {}
        self._pcm_lock = threading.RLock()
        self._pending_voice_seq: int = 0
        self._ui_sfx: Dict[int, pygame.mixer.Sound] = {}
        self._current_bgm_id: Optional[int] = None
        self._bgm_lock = threading.Lock()
        self._bgm_cache_dir: Path = get_save_dir() / "bgm_cache"
        self._bgm_cache_dir.mkdir(parents=True, exist_ok=True)

        if pygame.mixer.get_init():
            pygame.mixer.set_num_channels(16)
            self._voice_ch = pygame.mixer.Channel(0)
            self._sfx_ch = pygame.mixer.Channel(1)
            self._bgm_ch = pygame.mixer.Channel(2)
            self._ui_sfx_ch = pygame.mixer.Channel(3)
            self._load_resident_ui_sfx()

    def _load_resident_ui_sfx(self) -> None:
        """Decode the 10 resident UI sound effects from AQBGM[0..1]."""
        try:
            if len(self.bgm_arc) < 2:
                return
            bd0 = self.bgm_arc.read_raw(0)
            hd0 = self.bgm_arc.read_raw(1)
            if hd0[:4] != b"IECS":
                return
            bank = parse_hd(hd0)
            samples = decode_bd_samples(bd0, bank)
            for idx, (pcm, _ls, _le, sr) in enumerate(samples):
                if len(pcm) == 0:
                    continue
                if sr != MIXER_RATE:
                    res = _resample_linear(pcm.astype(np.float32), sr, MIXER_RATE)
                    i16 = np.clip(res, -32768, 32767).astype(np.int16)
                else:
                    i16 = pcm
                stereo = np.ascontiguousarray(np.column_stack((i16, i16)))
                self._ui_sfx[idx] = pygame.sndarray.make_sound(stereo)
        except Exception:
            pass

    def play_ui_sfx(self, kind: str = "move") -> None:
        """Play a resident PS2 UI sound effect ('move', 'confirm', 'cancel', 'start', 'open')."""
        if not self._ui_sfx_ch:
            return
        mapping = {"open": 0, "confirm": 1, "start": 2, "cancel": 3, "move": 4}
        idx = mapping.get(kind, 4)
        snd = self._ui_sfx.get(idx) or self._ui_sfx.get(1)
        if snd:
            self._ui_sfx_ch.set_volume(self.sfx_volume)
            self._ui_sfx_ch.play(snd)

    def prewarm_bgm(self, bgm_id: int) -> None:
        """Render or load a BGM track in the background so it starts with zero delay."""
        track_id = bgm_id & 0x7F
        if track_id not in self._bgm_cache:
            threading.Thread(target=self._get_or_render_bgm, args=(track_id,), daemon=True).start()

    def set_volumes(self, bgm: float, voice: float, sfx: float) -> None:
        self.bgm_volume = max(0.0, min(1.0, bgm))
        self.voice_volume = max(0.0, min(1.0, voice))
        self.sfx_volume = max(0.0, min(1.0, sfx))
        if self._bgm_ch:
            self._bgm_ch.set_volume(self.bgm_volume)
        if self._voice_ch:
            self._voice_ch.set_volume(self.voice_volume)
        if self._sfx_ch:
            self._sfx_ch.set_volume(self.sfx_volume)

    def _decode_pcm_stereo(self, clip_id: int, src_rate: int = 48000) -> Optional[np.ndarray]:
        if clip_id < 0 or clip_id >= len(self.pcm_arc):
            return None
        with self._pcm_lock:
            if clip_id in self._pcm_cache:
                return self._pcm_cache[clip_id]
        raw = _strip_leading_zero_blocks(self.pcm_arc.read_raw(clip_id))
        pcm, _ls, _le = decode_spu2_adpcm(raw, stop_on_end_flag=True)
        if len(pcm) == 0:
            return None
        if src_rate != MIXER_RATE:
            resampled = _resample_linear(pcm.astype(np.float32), src_rate, MIXER_RATE)
            i16 = np.clip(resampled, -32768, 32767).astype(np.int16)
        else:
            i16 = pcm
        stereo = np.column_stack((i16, i16))
        with self._pcm_lock:
            if len(self._pcm_cache) > 48:
                self._pcm_cache.clear()
            self._pcm_cache[clip_id] = stereo
        return stereo

    def _decode_pcm_sound(self, clip_id: int, src_rate: int = 48000) -> Optional[pygame.mixer.Sound]:
        stereo = self._decode_pcm_stereo(clip_id, src_rate=src_rate)
        return pygame.sndarray.make_sound(stereo) if stereo is not None else None

    def prewarm_pcm(self, clip_ids: list[int], src_rate: int = 48000) -> None:
        for cid in clip_ids:
            self._decode_pcm_stereo(cid, src_rate=src_rate)

    def play_voice(self, voice_id: int) -> None:
        if not self._voice_ch:
            return
        self._pending_voice_seq += 1
        seq = self._pending_voice_seq
        with self._pcm_lock:
            cached = self._pcm_cache.get(voice_id)
        if cached is not None:
            snd = pygame.sndarray.make_sound(cached)
            self._voice_ch.set_volume(self.voice_volume)
            self._voice_ch.play(snd)
            return

        def _bg() -> None:
            stereo = self._decode_pcm_stereo(voice_id, src_rate=48000)
            if stereo is not None and self._pending_voice_seq == seq and self._voice_ch:
                snd = pygame.sndarray.make_sound(stereo)
                self._voice_ch.set_volume(self.voice_volume)
                self._voice_ch.play(snd)

        threading.Thread(target=_bg, daemon=True).start()

    def stop_voice(self) -> None:
        self._pending_voice_seq += 1
        if self._voice_ch:
            self._voice_ch.stop()

    def is_voice_playing(self) -> bool:
        return bool(self._voice_ch and self._voice_ch.get_busy())

    def play_sfx(self, sfx_id: int) -> None:
        if not self._sfx_ch:
            return
        with self._pcm_lock:
            cached = self._pcm_cache.get(sfx_id)
        if cached is not None:
            snd = pygame.sndarray.make_sound(cached)
            self._sfx_ch.set_volume(self.sfx_volume)
            self._sfx_ch.play(snd)
            return

        def _bg() -> None:
            stereo = self._decode_pcm_stereo(sfx_id, src_rate=48000)
            if stereo is not None and self._sfx_ch:
                snd = pygame.sndarray.make_sound(stereo)
                self._sfx_ch.set_volume(self.sfx_volume)
                self._sfx_ch.play(snd)

        threading.Thread(target=_bg, daemon=True).start()

    def play_raw_stereo_pcm(self, raw_bytes: bytes, block_samples: int = 256) -> None:
        """Play 48kHz 16-bit signed LE PS2 block-interleaved stereo PCM (AQMVP audio)."""
        if not self._bgm_ch or not raw_bytes:
            return
        if block_samples > 1:
            stride = block_samples * 4  # 2 channels * 2 bytes
            n = (len(raw_bytes) // stride) * stride
            if n == 0:
                return
            blocks = np.frombuffer(raw_bytes[:n], dtype="<i2").reshape((-1, 2, block_samples))
            arr = np.ascontiguousarray(blocks.transpose(0, 2, 1).reshape((-1, 2)))
        else:
            n = (len(raw_bytes) // 4) * 4
            if n == 0:
                return
            arr = np.frombuffer(raw_bytes[:n], dtype="<i2").reshape((-1, 2)).copy()
        snd = pygame.sndarray.make_sound(arr)
        self._bgm_ch.set_volume(self.bgm_volume)
        self._bgm_ch.play(snd)

    def preload_bgm(self, bgm_id: int) -> None:
        """Warm the BGM cache in the background without interrupting current playback."""
        track_id = bgm_id & 0x7F
        wav_path = self._bgm_cache_dir / f"bgm_{track_id:02d}_v3.wav"
        if track_id in self._bgm_cache or wav_path.is_file():
            return
        threading.Thread(target=self._get_or_render_bgm, args=(track_id,), daemon=True).start()

    def play_bgm(self, bgm_id: int, fade_ms: int = 0) -> None:
        track_id = bgm_id & 0x7F
        if not self._bgm_ch or track_id == self._current_bgm_id:
            return
        self._current_bgm_id = track_id
        if (bgm_id & 0x80) and fade_ms == 0:
            fade_ms = 1000

        def _load_and_play() -> None:
            snd = self._get_or_render_bgm(track_id)
            if snd and self._current_bgm_id == track_id and self._bgm_ch:
                self._bgm_ch.set_volume(self.bgm_volume)
                self._bgm_ch.play(snd, loops=-1, fade_ms=fade_ms)

        wav_path = self._bgm_cache_dir / f"bgm_{track_id:02d}_v3.wav"
        if track_id in self._bgm_cache or wav_path.is_file():
            _load_and_play()
        else:
            threading.Thread(target=_load_and_play, daemon=True).start()

    def stop_bgm(self, fade_ms: int = 0) -> None:
        self._current_bgm_id = None
        if self._bgm_ch:
            if fade_ms > 0:
                self._bgm_ch.fadeout(fade_ms)
            else:
                self._bgm_ch.stop()

    def _get_or_render_bgm(self, bgm_id: int) -> Optional[pygame.mixer.Sound]:
        track_id = bgm_id & 0x7F
        with self._bgm_lock:
            if track_id in self._bgm_cache:
                return self._bgm_cache[track_id]
            wav_path = self._bgm_cache_dir / f"bgm_{track_id:02d}_v3.wav"
            if wav_path.is_file():
                try:
                    with wave.open(str(wav_path), "rb") as wf:
                        raw = wf.readframes(wf.getnframes())
                    stereo = np.frombuffer(raw, dtype="<i2").reshape((-1, 2)).copy()
                    if len(stereo) > 0:
                        snd = pygame.sndarray.make_sound(stereo)
                        self._bgm_cache[track_id] = snd
                        return snd
                except Exception:
                    pass
            base = track_id * 3
            if base + 2 >= len(self.bgm_arc):
                return None
            bd = self.bgm_arc.read_raw(base)
            hd = self.bgm_arc.read_raw(base + 1)
            sq = self.bgm_arc.read_raw(base + 2)
            if sq[:4] != b"IECS":
                return None
            try:
                bank = parse_hd(hd)
                seq = parse_sq(sq)
                samples = decode_bd_samples(bd, bank)
                stereo = _render_sequence_to_stereo(bank, seq, samples, out_rate=MIXER_RATE)
                if len(stereo) == 0:
                    return None
                try:
                    with wave.open(str(wav_path), "wb") as wf:
                        wf.setnchannels(2)
                        wf.setsampwidth(2)
                        wf.setframerate(MIXER_RATE)
                        wf.writeframes(stereo.tobytes())
                except Exception:
                    pass
                snd = pygame.sndarray.make_sound(stereo)
                self._bgm_cache[track_id] = snd
                return snd
            except Exception:
                return None


def _render_sequence_to_stereo(
    bank: ProgramBank,
    seq: SequenceData,
    samples: List[Tuple[np.ndarray, Optional[int], Optional[int], int]],
    out_rate: int = MIXER_RATE,
    max_seconds: float = 180.0,
) -> np.ndarray:
    """Render an SCEI HD/BD/SQ sequence into a stereo int16 array."""
    if not seq.events:
        return np.zeros((0, 2), dtype=np.int16)

    # Convert ticks to sample positions using tempo map
    tempos = sorted(seq.tempo_changes, key=lambda x: x[0])
    tpqn = float(seq.tpqn)

    def tick_to_sec(t: int) -> float:
        sec = 0.0
        prev_t = 0
        cur_us = 500000
        for tt, us in tempos:
            if tt >= t:
                break
            sec += ((tt - prev_t) / tpqn) * (cur_us / 1_000_000.0)
            prev_t = tt
            cur_us = us
        sec += ((t - prev_t) / tpqn) * (cur_us / 1_000_000.0)
        return sec

    max_tick = seq.events[-1].tick
    total_sec = min(max_seconds, tick_to_sec(max_tick) + 2.0)
    total_samples = max(1, int(total_sec * out_rate))
    mix = np.zeros((total_samples, 2), dtype=np.float32)

    # Float32 pre-converted VAG samples
    f_samples = [(pcm.astype(np.float32) / 32768.0, ls, le, sr) for pcm, ls, le, sr in samples]

    ch_prog = [0] * 16
    ch_vol = [100.0 / 127.0] * 16
    ch_expr = [1.0] * 16
    ch_pan = [0.5] * 16
    ch_bend = [0.0] * 16
    ch_sustain = [False] * 16
    active_notes: Dict[Tuple[int, int], Tuple[int, int, int, float]] = {}
    sustained_notes: Dict[Tuple[int, int], Tuple[int, int, int, float]] = {}

    def emit_note(ch: int, note: int, start_s: int, end_s: int, vel: int, prog: int, bend_semi: float) -> None:
        if start_s >= total_samples:
            return
        prog_splits = bank.programs.get(prog)
        if not prog_splits:
            return
        chosen_prog_split = None
        for ps in prog_splits:
            if ps.key_low <= note <= ps.key_high:
                chosen_prog_split = ps
                break
        if not chosen_prog_split:
            chosen_prog_split = prog_splits[0]

        sset_idx = chosen_prog_split.sset_idx
        if sset_idx >= len(bank.sample_sets) or not bank.sample_sets[sset_idx]:
            return
        sset = bank.sample_sets[sset_idx]
        matched_idxs = [
            si for si in sset
            if si < len(bank.samples) and bank.samples[si].vel_low <= vel <= bank.samples[si].vel_high
        ]
        if not matched_idxs:
            matched_idxs = [sset[0]]

        note_len = max(1, end_s - start_s)

        for smp_idx in matched_idxs:
            if smp_idx >= len(bank.samples):
                continue
            chosen_split = bank.samples[smp_idx]
            if chosen_split.vag_index >= len(f_samples):
                continue
            pcm, ls, le, sr = f_samples[chosen_split.vag_index]
            if len(pcm) == 0:
                continue

            rr = chosen_split.adsr2 & 0x1F
            rel_tau = max(0.03, min(0.85, 0.03 * (2.0 ** ((18 - min(18, rr)) * 0.30))))
            rel_tail = int(min(1.2, rel_tau * 3.5) * out_rate)
            dur = min(note_len + rel_tail, total_samples - start_s)
            if dur <= 0:
                continue

            semitones = (note - chosen_split.key_center) + chosen_split.key_shift + (chosen_split.fine_tune / 100.0) + bend_semi
            pitch_ratio = (sr / float(out_rate)) * (2.0 ** (semitones / 12.0))

            x = np.arange(dur, dtype=np.float32) * pitch_ratio
            if ls is not None and le is not None and le > ls and ls < len(pcm):
                loop_len = le - ls
                over = x >= le
                if np.any(over):
                    x[over] = ls + np.mod(x[over] - ls, loop_len)
                idx0 = np.clip(np.floor(x).astype(np.int32), 0, len(pcm) - 1)
                idx1 = np.clip(idx0 + 1, 0, len(pcm) - 1)
                frac = x - idx0
                wave_arr = pcm[idx0] * (1.0 - frac) + pcm[idx1] * frac
            else:
                valid = x < (len(pcm) - 1)
                if not np.any(valid):
                    continue
                vlen = int(np.count_nonzero(valid))
                xv = x[:vlen]
                idx0 = xv.astype(np.int32)
                idx1 = np.clip(idx0 + 1, 0, len(pcm) - 1)
                frac = xv - idx0
                wave_arr = pcm[idx0] * (1.0 - frac) + pcm[idx1] * frac

            split_gain = (chosen_prog_split.volume / 100.0) * (chosen_split.volume / 100.0)
            gain = ((vel / 127.0) ** 2) * (ch_vol[ch] ** 2) * (ch_expr[ch] ** 2) * split_gain * 0.45

            wlen = len(wave_arr)
            env = np.ones(wlen, dtype=np.float32)
            att = min(wlen, int(0.003 * out_rate))
            if att > 1:
                env[:att] = np.linspace(0.0, 1.0, att, dtype=np.float32)
            if wlen > note_len:
                rel_len = wlen - note_len
                env[note_len:] = np.exp(-np.arange(rel_len, dtype=np.float32) / (rel_tau * out_rate))
            else:
                rel = min(wlen, int(0.03 * out_rate))
                if rel > 0:
                    env[-rel:] *= np.linspace(1.0, 0.0, rel, dtype=np.float32)

            wave_arr = wave_arr * gain * env
            pan = (ch_pan[ch] + (chosen_prog_split.pan / 127.0)) * 0.5
            mix[start_s : start_s + wlen, 0] += wave_arr * math.cos(pan * (math.pi * 0.5))
            mix[start_s : start_s + wlen, 1] += wave_arr * math.sin(pan * (math.pi * 0.5))

    for ev in seq.events:
        s_pos = int(tick_to_sec(ev.tick) * out_rate)
        if s_pos >= total_samples:
            break
        hi = ev.status & 0xF0
        ch = ev.status & 0x0F
        if hi == 0xC0:
            ch_prog[ch] = ev.data1
        elif hi == 0xE0:
            val = ((ev.data2 & 0x7F) << 7) | (ev.data1 & 0x7F)
            ch_bend[ch] = ((val - 8192) / 8192.0) * 2.0
        elif hi == 0xB0:
            if ev.data1 == 7:
                ch_vol[ch] = ev.data2 / 127.0
            elif ev.data1 == 10:
                ch_pan[ch] = ev.data2 / 127.0
            elif ev.data1 == 11:
                ch_expr[ch] = ev.data2 / 127.0
            elif ev.data1 == 64:
                is_down = ev.data2 >= 64
                if ch_sustain[ch] and not is_down:
                    for key in [k for k in sustained_notes if k[0] == ch]:
                        st, v, p, b = sustained_notes.pop(key)
                        emit_note(ch, key[1], st, s_pos, v, p, b)
                ch_sustain[ch] = is_down
        elif hi == 0x90 and ev.data2 > 0:
            key = (ch, ev.data1)
            if key in active_notes:
                st, v, p, b = active_notes.pop(key)
                emit_note(ch, ev.data1, st, s_pos, v, p, b)
            active_notes[key] = (s_pos, ev.data2, ch_prog[ch], ch_bend[ch])
        elif hi == 0x80 or (hi == 0x90 and ev.data2 == 0):
            key = (ch, ev.data1)
            if key in active_notes:
                if ch_sustain[ch]:
                    sustained_notes[key] = active_notes.pop(key)
                else:
                    st, v, p, b = active_notes.pop(key)
                    emit_note(ch, ev.data1, st, s_pos, v, p, b)

    for (ch, note), (st, v, p, b) in active_notes.items():
        emit_note(ch, note, st, total_samples, v, p, b)
    for (ch, note), (st, v, p, b) in sustained_notes.items():
        emit_note(ch, note, st, total_samples, v, p, b)

    # Warm stereo SPU2 hall reverb
    wet = np.zeros_like(mix)
    taps = [(int(0.029 * out_rate), 0.16), (int(0.043 * out_rate), 0.12), (int(0.061 * out_rate), 0.08), (int(0.083 * out_rate), 0.05)]
    for d, g in taps:
        if d < total_samples:
            wet[d:, 0] += mix[:-d, 1] * g
            wet[d:, 1] += mix[:-d, 0] * g
    mix += wet

    # Soft-clip & convert to int16
    peak = float(np.max(np.abs(mix)))
    if peak > 0.95:
        mix *= 0.95 / peak
    return np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)
