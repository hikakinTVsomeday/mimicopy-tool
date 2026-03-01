"""
audio_engine.py - 耳コピ支援アプリのコアエンジン

UI依存ゼロ。音声ファイルの読み込み、Demucs音源分離、
マルチトラック同期再生、速度変更（ピッチ維持）、EQ処理、
楽器検出と楽器単位の Mute/Solo を担当。
"""

import json
import os
import hashlib
import subprocess
import threading
import tempfile
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import sounddevice as sd
import soundfile as sf
import soxr
from scipy.signal import sosfilt, sosfilt_zi, butter

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
STEM_NAMES = ["vocals", "bass", "drums", "other"]
SAMPLE_RATE = 44100
BLOCK_SIZE = 1024

EQ_BANDS = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
EQ_BAND_LABELS = ["31.5", "63", "125", "250", "500", "1K", "2K", "4K", "8K", "16K"]
NUM_EQ_BANDS = len(EQ_BANDS)

# 楽器ファミリー定義 (name, freq_lo, freq_hi, default_stem)
INSTRUMENT_DEFS = [
    ("低音弦楽器 (コントラバス等)",      30,   150,  "bass"),
    ("チェロ / バスーン",                 80,   500,  "other"),
    ("ヴィオラ / ホルン / クラリネット",  200,  1200, "other"),
    ("ヴァイオリン / オーボエ",           250,  3500, "other"),
    ("トランペット / サックス",           200,  5000, "other"),
    ("フルート / ピッコロ",               500,  8000, "other"),
    ("ピアノ / ハープ",                   30,   4500, "other"),
    ("リードギター",                     80,   5000, "other"),
    ("バッキングギター",                 80,   3000, "other"),
    ("打楽器 (ティンパニ等)",             40,   300,  "drums"),
    ("シンバル / 金属打楽器",             3000, 16000, "drums"),
]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class EQSetting:
    """時間帯ごとの 10 バンド EQ 設定"""
    id: int
    start_time: float
    end_time: float
    track: str
    preamp: float = 0.0
    gains: list = field(default_factory=lambda: [0.0] * NUM_EQ_BANDS)


@dataclass
class TrackState:
    volume: float = 1.0
    muted: bool = False
    solo: bool = False


@dataclass
class InstrumentTrack:
    """検出された楽器の仮想トラック"""
    name: str
    freq_lo: float
    freq_hi: float
    stem: str          # マッピング先の Demucs ステム
    confidence: float
    muted: bool = False
    solo: bool = False


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
def _low_shelf_sos(freq, gain_db, sr, Q=0.707):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    alpha = np.sin(w0) / (2 * Q)
    c = np.cos(w0)
    sq = 2 * np.sqrt(A) * alpha
    b0 = A * ((A+1) - (A-1)*c + sq); b1 = 2*A*((A-1) - (A+1)*c); b2 = A*((A+1) - (A-1)*c - sq)
    a0 = (A+1) + (A-1)*c + sq; a1 = -2*((A-1) + (A+1)*c); a2 = (A+1) + (A-1)*c - sq
    return np.array([[b0/a0, b1/a0, b2/a0, 1.0, a1/a0, a2/a0]])

def _high_shelf_sos(freq, gain_db, sr, Q=0.707):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    alpha = np.sin(w0) / (2 * Q)
    c = np.cos(w0)
    sq = 2 * np.sqrt(A) * alpha
    b0 = A*((A+1) + (A-1)*c + sq); b1 = -2*A*((A-1) + (A+1)*c); b2 = A*((A+1) + (A-1)*c - sq)
    a0 = (A+1) - (A-1)*c + sq; a1 = 2*((A-1) - (A+1)*c); a2 = (A+1) - (A-1)*c - sq
    return np.array([[b0/a0, b1/a0, b2/a0, 1.0, a1/a0, a2/a0]])

def _peak_eq_sos(freq, gain_db, Q, sr):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    alpha = np.sin(w0) / (2 * Q)
    c = np.cos(w0)
    b0 = 1 + alpha*A; b1 = -2*c; b2 = 1 - alpha*A
    a0 = 1 + alpha/A; a1 = -2*c; a2 = 1 - alpha/A
    return np.array([[b0/a0, b1/a0, b2/a0, 1.0, a1/a0, a2/a0]])

def design_10band_eq(gains, preamp=0.0):
    sections = []
    Q_G = 1.41
    for i, (freq, g) in enumerate(zip(EQ_BANDS, gains)):
        db = g + (preamp / NUM_EQ_BANDS)
        if abs(db) < 0.1:
            continue
        if i == 0:
            sections.append(_low_shelf_sos(freq, db, SAMPLE_RATE))
        elif i == NUM_EQ_BANDS - 1:
            sections.append(_high_shelf_sos(freq, db, SAMPLE_RATE))
        else:
            sections.append(_peak_eq_sos(freq, db, Q_G, SAMPLE_RATE))
    return np.vstack(sections) if sections else None

def _bandpass_sos(lo, hi, sr, order=3):
    nyq = sr / 2
    return butter(order, [max(lo/nyq, 0.001), min(hi/nyq, 0.999)], btype='band', output='sos')

def _bandreject_sos(lo, hi, sr, order=3):
    nyq = sr / 2
    return butter(order, [max(lo/nyq, 0.001), min(hi/nyq, 0.999)], btype='bandstop', output='sos')


# ---------------------------------------------------------------------------
# M4A 変換
# ---------------------------------------------------------------------------
_CONVERT_EXTENSIONS = {".m4a", ".aac", ".mp4", ".wma"}

def _convert_to_wav(filepath, cache_dir):
    out_path = cache_dir / (Path(filepath).stem + "_converted.wav")
    if out_path.exists():
        return str(out_path)
    try:
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16", filepath, str(out_path)],
                        check=True, capture_output=True)
        return str(out_path)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    try:
        subprocess.run(["ffmpeg", "-y", "-i", filepath, "-ar", "44100", str(out_path)],
                        check=True, capture_output=True)
        return str(out_path)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        raise RuntimeError(f"M4A 変換失敗: {e}") from e


# ---------------------------------------------------------------------------
# Resample / Time-Stretch
# ---------------------------------------------------------------------------
def resample_audio(audio, orig_sr, target_sr):
    if orig_sr == target_sr:
        return audio
    return soxr.resample(audio, orig_sr, target_sr).astype(np.float32)

def _time_stretch_mono(y, rate, n_fft=2048, hop_length=512):
    if abs(rate - 1.0) < 1e-6:
        return y.copy()
    shape = y.shape[-1]
    pad_len = n_fft // 2
    y_padded = np.pad(y, pad_len, mode="reflect")
    window = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(y_padded) - n_fft) // hop_length
    stft = np.empty((n_fft//2+1, n_frames), dtype=np.complex64)
    for i in range(n_frames):
        s = i * hop_length
        stft[:, i] = np.fft.rfft(y_padded[s:s+n_fft] * window)
    time_steps = np.arange(0, n_frames, rate, dtype=np.float64)
    n_out = len(time_steps)
    freq_bins = n_fft // 2 + 1
    phase_advance = np.linspace(0, np.pi * hop_length, freq_bins, endpoint=False)
    phase_acc = np.angle(stft[:, 0])
    stretched = np.empty((freq_bins, n_out), dtype=np.complex64)
    stretched[:, 0] = stft[:, 0]
    for i in range(1, n_out):
        t = time_steps[i]; t0 = int(t); t1 = min(t0+1, n_frames-1); alpha = t - t0
        mag = (1-alpha)*np.abs(stft[:,t0]) + alpha*np.abs(stft[:,t1])
        dphi = np.angle(stft[:,t1]) - np.angle(stft[:,t0]) - phase_advance
        dphi -= 2*np.pi*np.round(dphi/(2*np.pi))
        phase_acc += phase_advance + dphi
        stretched[:, i] = mag * np.exp(1j * phase_acc)
    out_len = n_fft + (n_out-1)*hop_length
    output = np.zeros(out_len, dtype=np.float32)
    wsum = np.zeros(out_len, dtype=np.float32)
    for i in range(n_out):
        s = i*hop_length
        frame = np.fft.irfft(stretched[:,i]).real.astype(np.float32) * window
        if s+n_fft <= out_len:
            output[s:s+n_fft] += frame; wsum[s:s+n_fft] += window**2
    nz = wsum > 1e-8; output[nz] /= wsum[nz]
    output = output[pad_len:]
    exp = int(np.ceil(shape / rate))
    return output[:exp] if len(output) > exp else output

def time_stretch(audio, rate):
    if audio.ndim == 1:
        return _time_stretch_mono(audio, rate)
    return np.column_stack([_time_stretch_mono(audio[:,ch], rate)
                            for ch in range(audio.shape[1])]).astype(np.float32)


# ---------------------------------------------------------------------------
# 楽器検出
# ---------------------------------------------------------------------------
def detect_instruments(audio, sr):
    """スペクトル解析で楽器を検出。動的に検出数が変わる。"""
    mono = np.mean(audio, axis=1) if audio.ndim > 1 else audio
    n_fft = 4096
    hop = n_fft
    n_win = max(1, len(mono) // hop - 1)
    ps = np.zeros(n_fft//2+1, dtype=np.float64)
    for i in range(n_win):
        seg = mono[i*hop:i*hop+n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        ps += np.abs(np.fft.rfft(seg * np.hanning(n_fft)))**2
    ps /= max(n_win, 1)
    total = np.sum(ps) + 1e-12
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    # オンセット (打楽器スコア)
    hop2 = 512
    energies = [np.sum(mono[i*hop2:(i+1)*hop2]**2) for i in range(max(1, len(mono)//hop2-1))]
    energies = np.array(energies)
    perc = np.mean(np.diff(energies) > np.std(energies)*0.5) if len(energies) > 1 else 0

    results = []
    for name, lo, hi, stem in INSTRUMENT_DEFS:
        mask = (freqs >= lo) & (freqs <= hi)
        ratio = np.sum(ps[mask]) / total
        if "打楽器" in name or "シンバル" in name:
            conf = min(1.0, ratio * 3 + perc * 0.5)
        else:
            conf = min(1.0, ratio * 3)
        if conf > 0.08:
            results.append(InstrumentTrack(
                name=name, freq_lo=lo, freq_hi=hi,
                stem=stem, confidence=round(conf, 2),
            ))
    results.sort(key=lambda x: x.confidence, reverse=True)
    return results


# ---------------------------------------------------------------------------
# AudioEngine
# ---------------------------------------------------------------------------
class AudioEngine:

    def __init__(self, cache_dir=None):
        self._cache_dir = Path(cache_dir or tempfile.mkdtemp(prefix="mimicopy_"))
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        self._original_audio = None
        self._original_stretched = None
        self._sr = SAMPLE_RATE
        self._filepath = None
        self._read_path = None

        self._stems: dict[str, np.ndarray] = {}
        self._stems_stretched: dict[str, np.ndarray] = {}
        self._separated = False

        self._playing = False
        self._position = 0
        self._speed = 1.0
        self._stream = None
        self._lock = threading.RLock()

        self._tracks: dict[str, TrackState] = {n: TrackState() for n in STEM_NAMES}

        self._loop_a = None
        self._loop_b = None
        self._loop_enabled = False

        self._eq_settings: list[EQSetting] = []
        self._eq_counter = 0
        self._eq_sos_cache: dict[int, Optional[np.ndarray]] = {}
        self._eq_filter_states: dict[str, np.ndarray] = {}

        # 楽器トラック
        self._instruments: list[InstrumentTrack] = []
        self._inst_bp_filters: dict[str, np.ndarray] = {}   # name -> bandpass SOS
        self._inst_br_filters: dict[str, np.ndarray] = {}   # name -> bandreject SOS
        self._inst_filter_states: dict[str, np.ndarray] = {}

    # --- Properties ---
    @property
    def duration(self):
        return len(self._original_audio) / self._sr if self._original_audio is not None else 0.0

    @property
    def position_seconds(self):
        pb = self._get_playback_buffer()
        if pb is None: return 0.0
        bl = len(next(iter(pb.values())))
        return (self._position / bl) * self.duration if bl > 0 else 0.0

    @property
    def is_playing(self): return self._playing
    @property
    def is_separated(self): return self._separated
    @property
    def speed(self): return self._speed
    @property
    def loop_a(self): return self._loop_a
    @property
    def loop_b(self): return self._loop_b
    @property
    def loop_enabled(self): return self._loop_enabled
    @property
    def instruments(self) -> list[InstrumentTrack]:
        return self._instruments

    # --- ファイル読み込み ---
    def load_file(self, filepath):
        self.stop()
        read_path = filepath
        if Path(filepath).suffix.lower() in _CONVERT_EXTENSIONS:
            read_path = _convert_to_wav(filepath, self._cache_dir)
        audio, sr = sf.read(read_path, dtype="float32", always_2d=True)
        if sr != SAMPLE_RATE:
            audio = resample_audio(audio, sr, SAMPLE_RATE)
        if audio.shape[1] == 1:
            audio = np.column_stack([audio[:,0], audio[:,0]])
        elif audio.shape[1] > 2:
            audio = audio[:,:2]
        self._original_audio = audio.astype(np.float32)
        self._sr = SAMPLE_RATE
        self._filepath = filepath
        self._read_path = read_path
        self._separated = False
        self._stems = {}
        self._stems_stretched = {}
        self._position = 0
        self._apply_speed_stretch_original()
        # キャッシュ確認
        cp = self._cache_dir / self._get_cache_key(filepath)
        if cp.exists():
            self._load_stems_from_cache(cp)
        # 楽器検出
        self._instruments = detect_instruments(self._original_audio, self._sr)
        self._build_instrument_filters()
        return self._get_waveform_for_display()

    def _get_cache_key(self, fp):
        st = os.stat(fp)
        return hashlib.md5(f"{os.path.abspath(fp)}_{st.st_size}_{st.st_mtime}".encode()).hexdigest()

    def _load_stems_from_cache(self, cp):
        try:
            for n in STEM_NAMES:
                f = cp / f"{n}.wav"
                if f.exists():
                    d, sr = sf.read(str(f), dtype="float32", always_2d=True)
                    if sr != SAMPLE_RATE: d = resample_audio(d, sr, SAMPLE_RATE)
                    self._stems[n] = d.astype(np.float32)
            if len(self._stems) == len(STEM_NAMES):
                self._separated = True
                self._align_stem_lengths()
                self._apply_speed_stretch_stems()
        except Exception:
            self._stems = {}; self._separated = False

    def _get_waveform_for_display(self, num_points=2000):
        if self._original_audio is None: return np.array([])
        mono = np.mean(self._original_audio, axis=1)
        if len(mono) <= num_points: return mono
        cs = len(mono) // num_points
        return np.array([np.max(np.abs(mono[i*cs:i*cs+cs])) for i in range(num_points)], dtype=np.float32)

    # --- 楽器フィルタ構築 ---
    def _build_instrument_filters(self):
        self._inst_bp_filters.clear()
        self._inst_br_filters.clear()
        self._inst_filter_states.clear()
        for inst in self._instruments:
            try:
                self._inst_bp_filters[inst.name] = _bandpass_sos(inst.freq_lo, inst.freq_hi, SAMPLE_RATE)
                self._inst_br_filters[inst.name] = _bandreject_sos(inst.freq_lo, inst.freq_hi, SAMPLE_RATE)
            except Exception:
                pass

    # --- 設定の保存 / 読み込み (軽量 JSON) ---
    def export_settings(self, filepath: str):
        """楽器検出 + Mute/Solo + EQ + ループ等の設定を JSON で保存"""
        data = {
            "version": 2,
            "original_file": self._filepath,
            "file_hash": self._get_cache_key(self._filepath) if self._filepath and os.path.exists(self._filepath) else None,
            "instruments": [
                {"name": i.name, "freq_lo": i.freq_lo, "freq_hi": i.freq_hi,
                 "stem": i.stem, "confidence": i.confidence,
                 "muted": i.muted, "solo": i.solo}
                for i in self._instruments
            ],
            "stem_states": {
                n: {"volume": t.volume, "muted": t.muted, "solo": t.solo}
                for n, t in self._tracks.items()
            },
            "eq_settings": [
                {"id": s.id, "start_time": s.start_time, "end_time": s.end_time,
                 "track": s.track, "preamp": s.preamp, "gains": s.gains}
                for s in self._eq_settings
            ],
            "speed": self._speed,
            "loop_a": self._loop_a,
            "loop_b": self._loop_b,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def import_settings(self, filepath: str):
        """JSON 設定ファイルを読み込み、楽器/EQ/状態を復元"""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        # 楽器トラック復元
        self._instruments = []
        for d in data.get("instruments", []):
            self._instruments.append(InstrumentTrack(
                name=d["name"], freq_lo=d["freq_lo"], freq_hi=d["freq_hi"],
                stem=d["stem"], confidence=d["confidence"],
                muted=d.get("muted", False), solo=d.get("solo", False),
            ))
        self._build_instrument_filters()
        # ステム状態復元
        for n, st in data.get("stem_states", {}).items():
            if n in self._tracks:
                self._tracks[n].volume = st.get("volume", 1.0)
                self._tracks[n].muted = st.get("muted", False)
                self._tracks[n].solo = st.get("solo", False)
        # EQ 復元
        self._eq_settings.clear()
        self._eq_sos_cache.clear()
        for d in data.get("eq_settings", []):
            s = EQSetting(id=d["id"], start_time=d["start_time"], end_time=d["end_time"],
                          track=d["track"], preamp=d.get("preamp", 0), gains=d.get("gains", [0]*NUM_EQ_BANDS))
            self._eq_settings.append(s)
            self._eq_sos_cache[s.id] = design_10band_eq(s.gains, s.preamp)
            self._eq_counter = max(self._eq_counter, s.id)
        # ループ
        self._loop_a = data.get("loop_a")
        self._loop_b = data.get("loop_b")
        self._speed = data.get("speed", 1.0)

    def export_stems(self, directory):
        if not self._separated: raise RuntimeError("未分離")
        out = Path(directory); out.mkdir(parents=True, exist_ok=True)
        for n, d in self._stems.items():
            sf.write(str(out / f"{n}.wav"), d, SAMPLE_RATE)
        self.export_settings(str(out / "settings.json"))

    def import_stems(self, directory):
        self.stop()
        d = Path(directory); stems = {}
        for n in STEM_NAMES:
            f = d / f"{n}.wav"
            if not f.exists(): raise FileNotFoundError(f"{n}.wav not found")
            data, sr = sf.read(str(f), dtype="float32", always_2d=True)
            if sr != SAMPLE_RATE: data = resample_audio(data, sr, SAMPLE_RATE)
            if data.shape[1] == 1: data = np.column_stack([data[:,0], data[:,0]])
            stems[n] = data.astype(np.float32)
        self._stems = stems
        self._align_stem_lengths()
        self._original_audio = sum(self._stems.values()).astype(np.float32)
        self._sr = SAMPLE_RATE; self._filepath = str(d); self._read_path = str(d)
        self._separated = True; self._position = 0
        self._apply_speed_stretch_original()
        self._apply_speed_stretch_stems()
        # 設定があれば復元
        sf_path = d / "settings.json"
        if sf_path.exists():
            self.import_settings(str(sf_path))
        else:
            self._instruments = detect_instruments(self._original_audio, self._sr)
            self._build_instrument_filters()
        return self._get_waveform_for_display()

    # --- Demucs ---
    def run_separation(self, progress_callback=None, done_callback=None):
        if self._filepath is None: return
        if self._separated:
            if done_callback: done_callback(True)
            return
        threading.Thread(target=self._run_demucs, args=(progress_callback, done_callback), daemon=True).start()

    def _run_demucs(self, pcb, dcb):
        try:
            if pcb: pcb(0.05)
            import torch
            from demucs.pretrained import get_model
            from demucs.apply import apply_model
            if pcb: pcb(0.15)
            model = get_model("htdemucs"); model.eval()
            if pcb: pcb(0.25)
            audio = self._original_audio.copy()
            msr = model.samplerate
            if self._sr != msr: audio = resample_audio(audio, self._sr, msr)
            # (N, 2) → (2, N) の torch テンソルに変換
            wav = torch.from_numpy(audio.T.copy()).float()
            if pcb: pcb(0.4)
            with torch.no_grad():
                sources = apply_model(model, wav[None], device="cpu", split=True)[0]
            if pcb: pcb(0.85)
            for i, sn in enumerate(model.sources):
                if sn in STEM_NAMES:
                    arr = sources[i].cpu().numpy().T.astype(np.float32)
                    if msr != SAMPLE_RATE: arr = resample_audio(arr, msr, SAMPLE_RATE)
                    if arr.ndim == 1: arr = np.column_stack([arr, arr])
                    elif arr.shape[1] == 1: arr = np.column_stack([arr[:,0], arr[:,0]])
                    elif arr.shape[1] > 2: arr = arr[:,:2]
                    self._stems[sn] = arr
            self._align_stem_lengths()
            cp = self._cache_dir / self._get_cache_key(self._filepath)
            cp.mkdir(parents=True, exist_ok=True)
            for n, d in self._stems.items():
                sf.write(str(cp / f"{n}.wav"), d, SAMPLE_RATE)
            self._separated = True; self._apply_speed_stretch_stems()
            if pcb: pcb(1.0)
            if dcb: dcb(True)
        except Exception as e:
            print(f"Demucs failed: {e}"); import traceback; traceback.print_exc()
            if dcb: dcb(False)

    def _align_stem_lengths(self):
        if not self._stems: return
        ml = max(len(s) for s in self._stems.values())
        for n in self._stems:
            if len(self._stems[n]) < ml:
                self._stems[n] = np.pad(self._stems[n], ((0, ml-len(self._stems[n])), (0,0)))

    # --- 速度 ---
    def set_speed(self, speed, done_callback=None):
        speed = round(max(0.5, min(1.5, speed)), 2)
        if abs(speed - self._speed) < 0.01:
            if done_callback: done_callback()
            return
        pb = self._get_playback_buffer()
        old_r = (self._position / len(next(iter(pb.values())))) if pb and len(next(iter(pb.values()))) > 0 else 0
        self._speed = speed
        def w():
            if self._separated: self._apply_speed_stretch_stems()
            self._apply_speed_stretch_original()
            pb2 = self._get_playback_buffer()
            if pb2:
                with self._lock:
                    self._position = int(old_r * len(next(iter(pb2.values()))))
                    self._reset_filter_states()
            if done_callback: done_callback()
        threading.Thread(target=w, daemon=True).start()

    def _apply_speed_stretch_original(self):
        if self._original_audio is None: return
        self._original_stretched = self._original_audio.copy() if abs(self._speed-1)<0.01 else time_stretch(self._original_audio, self._speed)

    def _apply_speed_stretch_stems(self):
        if not self._stems: return
        st = {n: (d.copy() if abs(self._speed-1)<0.01 else time_stretch(d, self._speed)) for n, d in self._stems.items()}
        if st:
            ml = max(len(s) for s in st.values())
            for n in st:
                if len(st[n]) < ml: st[n] = np.pad(st[n], ((0, ml-len(st[n])), (0,0)))
        with self._lock:
            self._stems_stretched = st; self._reset_filter_states()

    # --- 再生 ---
    def _get_playback_buffer(self):
        if self._separated and self._stems_stretched: return self._stems_stretched
        if self._original_stretched is not None: return {"_mix": self._original_stretched}
        return None

    def play(self):
        if self._get_playback_buffer() is None or self._playing: return
        self._playing = True
        self._stream = sd.OutputStream(samplerate=SAMPLE_RATE, channels=2, blocksize=BLOCK_SIZE,
                                       callback=self._audio_callback, finished_callback=lambda: setattr(self, '_playing', False))
        self._stream.start()

    def pause(self):
        self._playing = False
        if self._stream: self._stream.stop(); self._stream.close(); self._stream = None

    def stop(self):
        self._playing = False
        if self._stream: self._stream.stop(); self._stream.close(); self._stream = None
        with self._lock: self._position = 0; self._reset_filter_states()

    def seek(self, seconds):
        pb = self._get_playback_buffer()
        if pb is None: return
        bl = len(next(iter(pb.values())))
        with self._lock:
            self._position = max(0, min(int((seconds/self.duration)*bl), bl-1)) if self.duration > 0 else 0
            self._reset_filter_states()

    def _audio_callback(self, outdata, frames, time_info, status):
        with self._lock:
            pb = self._get_playback_buffer()
            if pb is None: outdata[:] = 0; return
            bl = len(next(iter(pb.values())))
            if self._position >= bl: outdata[:] = 0; self._playing = False; return
            ep = min(self._position + frames, bl)
            actual = ep - self._position
            ct = (self._position / bl) * self.duration
            output = np.zeros((frames, 2), dtype=np.float32)

            if self._separated and self._stems_stretched:
                any_stem_solo = any(self._tracks[n].solo for n in STEM_NAMES)
                any_inst_solo = any(i.solo for i in self._instruments)

                for sname in STEM_NAMES:
                    ts = self._tracks[sname]
                    if ts.muted: continue
                    if any_stem_solo and not ts.solo: continue
                    if sname not in self._stems_stretched: continue

                    chunk = self._stems_stretched[sname][self._position:ep].copy()
                    if len(chunk) < frames: chunk = np.pad(chunk, ((0, frames-len(chunk)), (0,0)))

                    # 楽器 Mute/Solo フィルタリング
                    chunk = self._apply_instrument_filters(chunk, sname, any_inst_solo)
                    # EQ
                    chunk = self._apply_eq_to_chunk(chunk, sname, ct)
                    chunk *= ts.volume
                    output[:actual] += chunk[:actual]
            else:
                chunk = self._original_stretched[self._position:ep]
                if len(chunk) < frames: chunk = np.pad(chunk, ((0, frames-len(chunk)), (0,0)))
                output[:actual] = chunk[:actual]

            np.clip(output, -1.0, 1.0, out=output)
            outdata[:] = output
            self._position = ep

            if self._loop_enabled and self._loop_a is not None and self._loop_b is not None:
                if (self._position / bl) * self.duration >= self._loop_b:
                    self._position = int((self._loop_a / self.duration) * bl) if self.duration > 0 else 0
                    self._reset_filter_states()

    def _apply_instrument_filters(self, chunk, stem_name, any_inst_solo):
        """楽器 Mute/Solo をバンドパス/バンドリジェクトで適用"""
        stem_insts = [i for i in self._instruments if i.stem == stem_name]
        if not stem_insts:
            return chunk

        if any_inst_solo:
            # Solo モード: Solo された楽器の帯域のみ通す
            solo_insts = [i for i in stem_insts if i.solo and i.name in self._inst_bp_filters]
            if not solo_insts:
                # このステムにソロ楽器がない → ミュート
                if any(i.solo for i in self._instruments if i.stem != stem_name):
                    return np.zeros_like(chunk)
                return chunk
            result = np.zeros_like(chunk)
            for inst in solo_insts:
                bp = self._inst_bp_filters[inst.name]
                for ch in range(chunk.shape[1]):
                    key = f"inst_bp_{inst.name}_ch{ch}"
                    if key not in self._inst_filter_states:
                        self._inst_filter_states[key] = sosfilt_zi(bp) * chunk[0, ch]
                    filtered, self._inst_filter_states[key] = sosfilt(bp, chunk[:, ch], zi=self._inst_filter_states[key])
                    result[:, ch] += filtered
            return result
        else:
            # Mute モード: Mute された楽器の帯域を除去
            muted_insts = [i for i in stem_insts if i.muted and i.name in self._inst_br_filters]
            if not muted_insts:
                return chunk
            result = chunk.copy()
            for inst in muted_insts:
                br = self._inst_br_filters[inst.name]
                for ch in range(result.shape[1]):
                    key = f"inst_br_{inst.name}_ch{ch}"
                    if key not in self._inst_filter_states:
                        self._inst_filter_states[key] = sosfilt_zi(br) * result[0, ch]
                    result[:, ch], self._inst_filter_states[key] = sosfilt(br, result[:, ch], zi=self._inst_filter_states[key])
            return result

    # --- ミキサー ---
    def set_track_volume(self, t, v):
        if t in self._tracks: self._tracks[t].volume = max(0, min(2, v))
    def set_track_mute(self, t, m):
        if t in self._tracks: self._tracks[t].muted = m
    def set_track_solo(self, t, s):
        if t in self._tracks:
            # 排他: 他のソロを解除
            if s:
                for n in STEM_NAMES:
                    if n != t:
                        self._tracks[n].solo = False
            self._tracks[t].solo = s
    def get_track_state(self, t): return self._tracks.get(t)

    # --- 楽器トラック ---
    def set_instrument_mute(self, name, muted):
        for i in self._instruments:
            if i.name == name: i.muted = muted; break

    def set_instrument_solo(self, name, solo):
        # 排他: 他のソロを解除
        if solo:
            for i in self._instruments:
                if i.name != name:
                    i.solo = False
        for i in self._instruments:
            if i.name == name: i.solo = solo; break

    # --- AB ループ ---
    def set_loop_a(self, s): self._loop_a = s
    def set_loop_b(self, s): self._loop_b = s
    def set_loop_enabled(self, e): self._loop_enabled = e

    # --- EQ ---
    def add_eq_setting(self, start_time, end_time, track, preamp=0, gains=None):
        self._eq_counter += 1
        if gains is None: gains = [0.0]*NUM_EQ_BANDS
        if track == "bass" and all(g == 0 for g in gains) and preamp == 0:
            gains = [6,5,4,2,0,-1,-2,-4,-5,-6]
        s = EQSetting(id=self._eq_counter, start_time=start_time, end_time=end_time,
                      track=track, preamp=preamp, gains=list(gains))
        self._eq_settings.append(s)
        self._eq_sos_cache[s.id] = design_10band_eq(gains, preamp)
        return self._eq_counter

    def update_eq_setting(self, eid, **kw):
        for s in self._eq_settings:
            if s.id == eid:
                for k, v in kw.items():
                    if hasattr(s, k): setattr(s, k, v)
                self._eq_sos_cache[eid] = design_10band_eq(s.gains, s.preamp)
                self._reset_filter_states(); break

    def remove_eq_setting(self, eid):
        self._eq_settings = [s for s in self._eq_settings if s.id != eid]
        self._eq_sos_cache.pop(eid, None)

    def get_eq_settings(self): return list(self._eq_settings)

    def _get_active_eq(self, track, t):
        for s in self._eq_settings:
            if s.track == track and s.start_time <= t < s.end_time: return s
        return None

    def _apply_eq_to_chunk(self, chunk, stem, ct):
        eq = self._get_active_eq(stem, ct)
        if eq is None: return chunk
        sos = self._eq_sos_cache.get(eq.id)
        if sos is None: return chunk
        result = np.empty_like(chunk)
        for ch in range(chunk.shape[1]):
            key = f"eq_{stem}_{eq.id}_ch{ch}"
            if key not in self._eq_filter_states:
                self._eq_filter_states[key] = sosfilt_zi(sos) * chunk[0, ch]
            result[:, ch], self._eq_filter_states[key] = sosfilt(sos, chunk[:, ch], zi=self._eq_filter_states[key])
        return result

    def _reset_filter_states(self):
        self._eq_filter_states.clear()
        self._inst_filter_states.clear()

    def cleanup(self):
        self.stop()
