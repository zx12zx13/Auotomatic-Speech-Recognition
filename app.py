import html
import json
import os
import re
import secrets
import shutil
import tempfile
import time
import warnings
import gradio as gr
import numpy as np
import pandas as pd
import torch
import whisper
from pyannote.audio import Pipeline
from pyannote.core import Segment, Annotation
import soundfile as sf
import noisereduce as nr
from pydub import AudioSegment, effects
from dotenv import load_dotenv

from evaluator import evaluate_response, format_hasil, format_hasil_multi, EvaluationError
from text_preprocessing import susun_teks_pembicara, daftar_pembicara
from koreksi_fonetik import koreksi_asr_aturan
from session import id_user_dari_token
import database as db

# WAJIB untuk Windows
os.environ["SB_NO_SYMLINK"] = "1"
os.environ["TORCH_AUDIOMENTATIONS_DISABLE_WARNINGS"] = "1"

warnings.filterwarnings("ignore", category=UserWarning)

load_dotenv()

HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
if not HF_TOKEN:
    raise RuntimeError(
        "HUGGINGFACE_TOKEN belum diatur. Salin .env.example menjadi .env, lalu isi token "
        "dari https://huggingface.co/settings/tokens"
    )

# Batasan masalah penelitian: maksimal 5 pembicara per rekaman.
MAX_SPEAKERS = 5

# ==============================
# LOAD MODELS
# ==============================
# Memakai GPU bila tersedia. Whisper "medium" di CPU berjalan jauh lebih lambat
# daripada durasi rekamannya sendiri; di GPU prosesnya berkali-kali lipat lebih
# cepat. Deteksi otomatis, sehingga kode yang sama tetap jalan di mesin tanpa GPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Ukuran model dikunci secara wajib ke "medium" agar seluruh pengambilan data
# penelitian dan evaluasi konsisten menggunakan satu model ASR yang sama.
WHISPER_MODEL = "medium"
BAHASA = os.getenv("WHISPER_LANGUAGE") or "id"

loaded_whisper_models = {}

def get_whisper_model(model_name: str = None):
    model_name = "medium"
    if model_name not in loaded_whisper_models:
        print(f"Memuat Whisper ({model_name}) di {DEVICE.upper()}...")
        loaded_whisper_models[model_name] = whisper.load_model(model_name, device=DEVICE)
    return loaded_whisper_models[model_name]

# Pra-muat model default
whisper_model = get_whisper_model(WHISPER_MODEL)

print(f"Memuat Pyannote (diarization) di {DEVICE.upper()}...")
diarization_pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    use_auth_token=HF_TOKEN
)
diarization_pipeline.to(torch.device(DEVICE))

print("Semua model siap.")
if DEVICE == "cpu":
    print(
        "CATATAN: GPU tidak terdeteksi, proses berjalan di CPU dan akan lambat.\n"
        "         Bila mesin ini punya GPU NVIDIA, pasang PyTorch versi CUDA."
    )

# ==============================
# PYANNOTE DIARIZATION HELPER
# ==============================
def pyannote_diarization(audio_path, num_speakers):
    original_metric = "cosine"
    try:
        original_metric = diarization_pipeline.parameters(instantiated=True)["clustering"]["metric"]
    except KeyError:
        pass
    try:
        diarization_pipeline.parameters(instantiated=True)["clustering"]["metric"] = "euclidean"
        num_spk = int(num_speakers) if num_speakers is not None else 0
        if num_spk > 0:
            diarization = diarization_pipeline(audio_path, num_speakers=num_spk)
        else:
            diarization = diarization_pipeline(audio_path)
    finally:
        diarization_pipeline.parameters(instantiated=True)["clustering"]["metric"] = original_metric
    return diarization

MIN_SPEECH_DURATION_S = 0.5

# ==============================
# AUDIO VALIDATION & UNIVERSAL FORMAT SUPPORT
# ==============================
# Seluruh format audio/media yang dapat didekode FFmpeg diterima tanpa batasan
# ekstensi (WAV, MP3, M4A, OGG, OPUS, AAC, FLAC, WMA, AMR, 3GP, WEBM, MP4, dll.).
SUPPORTED_AUDIO_FORMATS = ()

# Format yang dapat diputar secara natif di seluruh peramban (iOS Safari,
# Android Chrome, dan Desktop). Format lain dikonversi otomatis saat disimpan
# agar pemutaran ulang dari histori selalu berjalan lancar di HP maupun laptop.
BROWSER_NATIVE_AUDIO_FORMATS = (".wav", ".mp3", ".m4a")


class AudioValidationError(Exception):
    """Audio ditolak pada tahap validasi, sebelum masuk pra-pemrosesan."""
    pass


# Rekaman yang diunggah lewat Gradio berakhir di direktori sementara sistem
# operasi dan lenyap setelah beberapa waktu. Agar guru dapat memutar ulang
# audio dari histori dan mencocokkannya dengan transkrip, satu salinan
# disimpan di direktori tetap.
#
# PERINGATAN PRIVASI: sejak perubahan ini, suara siswa TERSIMPAN PERMANEN di
# mesin ini, bukan lagi berkas sementara. Rekaman suara adalah data pribadi.
# Sebelum pengambilan data penelitian, pastikan ada persetujuan (informed
# consent) siswa/wali, dan cantumkan penyimpanan ini pada bagian etika
# penelitian. Direktori di bawah sudah masuk .gitignore agar suara siswa tidak
# ikut terbit ke repositori publik.
DIR_REKAMAN = os.getenv("DIR_REKAMAN") or "rekaman"


def _nama_aman(nama):
    """Membersihkan nama berkas agar aman dipakai sebagai nama berkas di disk.

    Nama unggahan berasal dari pengguna dan tidak boleh dipercaya: tanpa
    pembersihan, nama seperti "../../evaluasi.db" dapat membuat penyimpanan
    menulis ke luar direktori rekaman.
    """
    nama = os.path.basename(nama or "rekaman")
    nama = re.sub(r"[^A-Za-z0-9._-]", "_", nama)
    return nama[-80:] or "rekaman"


def simpan_rekaman(audio_path):
    """Menyalin rekaman ke direktori tetap; mengembalikan lokasinya atau None.

    Bila format asal bukan format natif peramban lintas-perangkat (.wav/.mp3/.m4a),
    salinan dikonversi otomatis ke .mp3 via FFmpeg agar dapat diputar ulang di
    semua peramban HP (iOS Safari/Android Chrome) maupun desktop.

    Kegagalan penyalinan tidak boleh membatalkan proses yang sudah berjalan:
    transkrip dan skor tetap sahih walau audionya tidak dapat diputar ulang.
    Kegagalan dilaporkan ke konsol agar tetap terlihat.
    """
    try:
        os.makedirs(DIR_REKAMAN, exist_ok=True)
        nama_bersih = _nama_aman(audio_path)
        ext = os.path.splitext(nama_bersih)[1].lower()
        prefix = str(int(time.time() * 1000))

        if ext in BROWSER_NATIVE_AUDIO_FORMATS:
            tujuan = os.path.join(DIR_REKAMAN, f"{prefix}_{nama_bersih}")
            shutil.copy2(audio_path, tujuan)
            print(f"Salinan rekaman disimpan: {tujuan}")
            return tujuan

        # Format non-standar browser (mis. .opus, .amr, .wma, .3gp, .ogg, .webm, .flac, .aac):
        # konversi ke .mp3 agar selalu bisa diputar di iPhone & Android.
        dasar = os.path.splitext(nama_bersih)[0] or "rekaman"
        tujuan_mp3 = os.path.join(DIR_REKAMAN, f"{prefix}_{dasar}.mp3")
        try:
            seg = AudioSegment.from_file(audio_path)
            seg.export(tujuan_mp3, format="mp3", bitrate="128k")
            print(f"Salinan rekaman dikonversi & disimpan: {tujuan_mp3}")
            return tujuan_mp3
        except Exception:
            tujuan = os.path.join(DIR_REKAMAN, f"{prefix}_{nama_bersih}")
            shutil.copy2(audio_path, tujuan)
            print(f"Salinan rekaman disimpan (asli): {tujuan}")
            return tujuan
    except Exception as e:
        print(f"PERINGATAN: salinan rekaman GAGAL disimpan ({type(e).__name__}: {e}).")
        print("PERINGATAN: audio tidak akan dapat diputar ulang dari histori.")
        return None


def _siapkan_audio_pemutar(audio_path):
    """Memastikan audio dapat diputar di elemen <audio> peramban (termasuk iOS/Android).

    Untuk .wav/.mp3/.m4a langsung dipakai; untuk format lain (mis. .amr, .wma,
    .opus, .3gp, .webm, .mkv) dibuat salinan sementara .wav yang universal.
    """
    if not audio_path or not os.path.exists(audio_path):
        return audio_path
    ext = os.path.splitext(audio_path)[1].lower()
    if ext in BROWSER_NATIVE_AUDIO_FORMATS:
        return audio_path
    try:
        dasar = os.path.splitext(audio_path)[0]
        tujuan_wav = f"{dasar}_play.wav"
        if not os.path.exists(tujuan_wav):
            AudioSegment.from_file(audio_path).export(tujuan_wav, format="wav")
        return tujuan_wav
    except Exception as e:
        print(f"PERINGATAN: konversi audio pemutar gagal ({type(e).__name__}: {e}).")
        return audio_path


def validate_audio(audio_path):
    """Memvalidasi berkas audio sesuai tahap [2] pipeline penelitian.

    Menerima seluruh format audio/media yang dapat didekode FFmpeg tanpa
    pembatasan ekstensi. Memeriksa keberadaan berkas, ukuran bukan 0 byte,
    keterbacaan isi berkas, serta durasi lebih dari 0 detik. Mengembalikan
    durasi rekaman dalam detik bila seluruh kriteria terpenuhi.
    """
    print("Mulai validasi audio...")

    if not audio_path or not os.path.exists(audio_path):
        raise AudioValidationError("File audio tidak ditemukan. Silakan unggah ulang.")

    ext = os.path.splitext(audio_path)[1].lower()

    if os.path.getsize(audio_path) == 0:
        raise AudioValidationError(
            "File audio kosong (0 byte). Silakan unggah berkas yang benar-benar berisi rekaman."
        )

    # Pemeriksaan isi sebenarnya via FFmpeg/pydub: seluruh format audio valid
    # (WAV, MP3, M4A, OGG, OPUS, AAC, FLAC, WMA, AMR, 3GP, WEBM, MP4, dll.)
    # lolos di sini, sedangkan berkas non-audio atau corrupt ditolak.
    try:
        segment = AudioSegment.from_file(audio_path)
    except Exception as e:
        raise AudioValidationError(
            f"Format berkas '{ext or 'tanpa ekstensi'}' tidak didukung, tidak dapat dibaca, "
            f"atau rusak (corrupt). Pastikan berkas berisi rekaman audio yang valid. "
            f"Detail: {type(e).__name__}."
        ) from e

    duration = segment.duration_seconds
    if duration <= 0:
        raise AudioValidationError(
            "Durasi rekaman 0 detik. Silakan unggah rekaman yang berisi suara."
        )

    print(f"Validasi audio lolos: format={ext or 'auto'}, durasi={duration:.2f} detik")
    return duration


# ==============================
# AUDIO PRE-PROCESSING
# ==============================
def _muat_audio_mono_float(audio_path):
    """Memuat berkas audio dalam format apa pun menjadi sinyal mono float32 [-1, 1] + sample rate."""
    try:
        data, samplerate = sf.read(audio_path, dtype="float32")
        if data.ndim > 1:
            data = data[:, 0]
        return data, int(samplerate)
    except Exception:
        # Jalur universal melalui FFmpeg/pydub untuk M4A, MP3, AAC, OPUS, WMA, AMR, WEBM, MP4, dll.
        seg = AudioSegment.from_file(audio_path).set_channels(1)
        arr = np.array(seg.get_array_of_samples(), dtype=np.float32)
        maks_int = float(1 << (8 * seg.sample_width - 1)) if seg.sample_width else 32768.0
        data = arr / max(maks_int, 1.0)
        return data, int(seg.frame_rate)


def preprocess_audio(audio_path):
    print("Mulai pra-pemrosesan audio...")
    dasar = os.path.splitext(audio_path)[0]
    processed_audio_path = f"{dasar}_processed.wav"

    # 1. Noise Reduction
    print("   - Mengurangi noise...")
    try:
        data, samplerate = _muat_audio_mono_float(audio_path)

        # Lakukan noise reduction
        reduced_noise_data = nr.reduce_noise(y=data, sr=samplerate)
        reduced_noise_data = np.clip(reduced_noise_data, -1.0, 1.0)

        # 2. Normalisasi Volume
        print("   - Normalisasi volume...")
        # Konversi ke format yang bisa dibaca Pydub (16-bit PCM)
        normalized_data = (reduced_noise_data * 32767).astype("int16")

        # Buat AudioSegment dari data numpy
        audio_segment = AudioSegment(
            normalized_data.tobytes(),
            frame_rate=samplerate,
            sample_width=normalized_data.dtype.itemsize,
            channels=1,
        )

        # Terapkan normalisasi
        normalized_audio = effects.normalize(audio_segment)

        # Simpan file yang sudah diproses dalam format WAV standar agar kompatibel penuh dengan Whisper & Pyannote
        normalized_audio.export(processed_audio_path, format="wav")

        print(f"Pra-pemrosesan selesai. File disimpan di: {processed_audio_path}")
        return processed_audio_path

    except Exception as e:
        # Fallback: tetap konversi ke WAV agar format non-WAV (M4A/AMR/OPUS/WMA/MP4)
        # tidak membuat Pyannote gagal membaca berkas mentah.
        print(f"PERINGATAN: pra-pemrosesan GAGAL ({type(e).__name__}: {e}).")
        print("PERINGATAN: mencoba konversi langsung ke WAV tanpa noise reduction.")
        try:
            seg = AudioSegment.from_file(audio_path).set_channels(1)
            seg = effects.normalize(seg)
            seg.export(processed_audio_path, format="wav")
            return processed_audio_path
        except Exception as e2:
            print(f"PERINGATAN: konversi WAV cadangan juga gagal ({type(e2).__name__}: {e2}).")
            return audio_path  # Kembalikan path asli jika gagal total


# ==============================
# PEWARNAAN PEMBICARA, WAVEFORM, & TRANSKRIPSI PARSIAL
# ==============================
# Palet warna pembeda pembicara yang konsisten di seluruh antarmuka:
# Pembicara 1 = Merah, Pembicara 2 = Biru, Pembicara 3 = Kuning,
# Pembicara 4 = Hijau, Pembicara 5 = Ungu.
SPEAKER_PALETTE = [
    {"nama": "Merah",  "bar": "#ef4444", "accent": "#dc2626", "text": "#b91c1c", "bg": "rgba(239, 68, 68, 0.11)",  "border": "rgba(220, 38, 38, 0.42)"},
    {"nama": "Biru",   "bar": "#3b82f6", "accent": "#2563eb", "text": "#1d4ed8", "bg": "rgba(59, 130, 246, 0.11)", "border": "rgba(37, 99, 235, 0.42)"},
    {"nama": "Kuning", "bar": "#f59e0b", "accent": "#d97706", "text": "#a16207", "bg": "rgba(234, 179, 8, 0.16)",  "border": "rgba(202, 138, 4, 0.48)"},
    {"nama": "Hijau",  "bar": "#22c55e", "accent": "#16a34a", "text": "#15803d", "bg": "rgba(34, 197, 94, 0.11)",  "border": "rgba(22, 163, 74, 0.42)"},
    {"nama": "Ungu",   "bar": "#a855f7", "accent": "#9333ea", "text": "#7e22ce", "bg": "rgba(168, 85, 247, 0.11)", "border": "rgba(147, 51, 234, 0.42)"},
]


def indeks_warna_pembicara(label, daftar_label=None):
    """Menentukan indeks warna (0..4) untuk sebuah label pembicara.

    Label bernomor ('Pembicara 1', 'Pembicara 2', ...) selalu memetakan
    secara tetap: 1->Merah(0), 2->Biru(1), 3->Kuning(2), 4->Hijau(3), 5->Ungu(4).
    Label kustom tanpa angka ('Guru', 'Siswa', ...) dipetakan menurut urutan
    kemunculannya agar warna tetap konsisten antara waveform dan tabel.
    """
    label_str = str(label or "").strip()
    angka_match = re.search(r"\d+", label_str)
    if angka_match:
        nomor = int(angka_match.group())
        if nomor > 0:
            return (nomor - 1) % len(SPEAKER_PALETTE)
    if daftar_label:
        unik = []
        for item in daftar_label:
            item_s = str(item or "").strip()
            if item_s and item_s not in unik:
                unik.append(item_s)
        if label_str in unik:
            return unik.index(label_str) % len(SPEAKER_PALETTE)
    return 0


def ekstrak_waveform_peaks(audio_path, jumlah_bar=240):
    """Mengekstrak array puncak amplitudo ternormalisasi (0.06..1.0) untuk visualisasi audio."""
    if not audio_path or not os.path.exists(audio_path):
        return []
    jumlah_bar = max(20, min(int(jumlah_bar or 240), 600))
    try:
        try:
            data, _ = sf.read(audio_path, dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
        except Exception:
            seg = AudioSegment.from_file(audio_path).set_channels(1)
            arr = np.array(seg.get_array_of_samples(), dtype=np.float32)
            maks_int = float(1 << (8 * seg.sample_width - 1)) if seg.sample_width else 32768.0
            data = arr / max(maks_int, 1.0)

        n = len(data)
        if n == 0:
            return []

        abs_data = np.abs(data)
        maks = float(np.max(abs_data)) or 1.0
        step = n / float(jumlah_bar)
        peaks = []
        for i in range(jumlah_bar):
            idx0 = int(i * step)
            idx1 = max(idx0 + 1, int((i + 1) * step))
            pot = abs_data[idx0:idx1]
            val = float(np.max(pot)) / maks if len(pot) > 0 else 0.0
            peaks.append(round(max(0.06, min(1.0, val)), 3))
        return peaks
    except Exception as e:
        print(f"PERINGATAN: ekstraksi waveform gagal ({type(e).__name__}: {e}).")
        return []


def transkrip_parsial(audio_path, start_time, end_time):
    """Mentranskrip ulang hanya rentang detik tertentu [start_time, end_time] dengan Whisper.

    Dipakai saat pengguna memecah (Split) atau menambah segmen baru agar tidak
    perlu mengetik ulang transkripsi secara manual dari awal.
    """
    if not audio_path or not os.path.exists(audio_path):
        raise ValueError("Berkas audio tidak ditemukan untuk deteksi ulang parsial.")

    try:
        mulai = float(start_time)
        selesai = float(end_time)
    except (ValueError, TypeError) as e:
        raise ValueError("Rentang waktu mulai/selesai harus berupa angka detik yang valid.") from e

    if mulai < 0:
        mulai = 0.0
    if selesai <= mulai:
        raise ValueError("Waktu selesai harus lebih besar dari waktu mulai.")

    audio_penuh = AudioSegment.from_file(audio_path)
    durasi_total = audio_penuh.duration_seconds
    if durasi_total <= 0:
        raise ValueError("Durasi berkas audio 0 detik.")

    mulai = min(mulai, max(0.0, durasi_total - 0.1))
    selesai = min(selesai, durasi_total)
    if selesai - mulai < 0.08:
        raise ValueError("Rentang waktu terlalu singkat (minimal 0.1 detik).")

    mulai_ms = int(round(mulai * 1000))
    selesai_ms = int(round(selesai * 1000))
    potongan = audio_penuh[mulai_ms:selesai_ms].set_channels(1)

    try:
        if potongan.dBFS != float("-inf"):
            potongan = effects.normalize(potongan)
    except Exception:
        pass

    tmp_fd, tmp_path = tempfile.mkstemp(prefix="spektra_parsial_", suffix=".wav")
    os.close(tmp_fd)
    try:
        potongan.export(tmp_path, format="wav")
        selected_model = get_whisper_model("medium")
        if selected_model is None:
            raise RuntimeError("Model Whisper belum dimuat.")
        result = selected_model.transcribe(
            tmp_path,
            verbose=False,
            language=BAHASA,
            fp16=(DEVICE == "cuda"),
        )
        return str((result or {}).get("text") or "").strip()
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# ==============================
# VISUAL FORMATTING HELPERS (APPLE HIG)
# ==============================
def _format_detik(detik):
    """Format detik ke format MM:SS."""
    if detik is None:
        return "00:00"
    m = int(detik) // 60
    s = int(detik) % 60
    return f"{m:02d}:{s:02d}"


def _ikon_svg(nama: str, ukuran: int = 22) -> str:
    """Menghasilkan ikon vektor monokrom bergaya SF Symbols / Feather (stroke-width 1.9)."""
    paths = {
        "waveform": (
            '<path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"></path>'
            '<path d="M19 10v2a7 7 0 0 1-14 0v-2"></path>'
            '<line x1="12" y1="19" x2="12" y2="23"></line>'
            '<line x1="8" y1="23" x2="16" y2="23"></line>'
        ),
        "chat": (
            '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>'
        ),
        "spellcheck": (
            '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>'
            '<polyline points="14 2 14 8 20 8"></polyline>'
            '<path d="M9 15l2 2 4-4"></path>'
        ),
        "doc": (
            '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>'
            '<polyline points="14 2 14 8 20 8"></polyline>'
            '<line x1="16" y1="13" x2="8" y2="13"></line>'
            '<line x1="16" y1="17" x2="8" y2="17"></line>'
            '<line x1="10" y1="9" x2="8" y2="9"></line>'
        ),
        "alert": (
            '<circle cx="12" cy="12" r="10"></circle>'
            '<line x1="12" y1="8" x2="12" y2="12"></line>'
            '<line x1="12" y1="16" x2="12.01" y2="16"></line>'
        ),
        "check": (
            '<polyline points="20 6 9 17 4 12"></polyline>'
        ),
        "info": (
            '<circle cx="12" cy="12" r="10"></circle>'
            '<line x1="12" y1="16" x2="12" y2="12"></line>'
            '<line x1="12" y1="8" x2="12.01" y2="8"></line>'
        ),
        "user": (
            '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>'
            '<circle cx="12" cy="7" r="4"></circle>'
        ),
        "clock": (
            '<circle cx="12" cy="12" r="10"></circle>'
            '<polyline points="12 6 12 12 16 14"></polyline>'
        ),
        "cpu": (
            '<rect x="4" y="4" width="16" height="16" rx="2" ry="2"></rect>'
            '<rect x="9" y="9" width="6" height="6"></rect>'
            '<line x1="9" y1="1" x2="9" y2="4"></line>'
            '<line x1="15" y1="1" x2="15" y2="4"></line>'
            '<line x1="9" y1="20" x2="9" y2="23"></line>'
            '<line x1="15" y1="20" x2="15" y2="23"></line>'
            '<line x1="20" y1="9" x2="23" y2="9"></line>'
            '<line x1="20" y1="14" x2="23" y2="14"></line>'
            '<line x1="1" y1="9" x2="4" y2="9"></line>'
            '<line x1="1" y1="14" x2="4" y2="14"></line>'
        ),
    }
    isi_svg = paths.get(nama, paths["waveform"])
    return (
        f'<svg width="{ukuran}" height="{ukuran}" viewBox="0 0 24 24" '
        f'fill="none" stroke="currentColor" stroke-width="1.9" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f'{isi_svg}</svg>'
    )


def _empty_state_html(judul: str, deskripsi: str, ikon: str = "waveform"):
    """Menghasilkan kartu empty state bergaya Apple HIG dengan ikon vektor monokrom."""
    simbol = _ikon_svg(ikon, 22)
    return f"""
    <div class="empty-state-box">
        <div class="empty-state-icon">{simbol}</div>
        <div class="empty-state-title">{html.escape(judul)}</div>
        <p class="empty-state-desc">{html.escape(deskripsi)}</p>
    </div>
    """


def _empty_state_eval_md():
    return (
        "### Menunggu Evaluasi Respons Lisan\n\n"
        "Hasil penilaian rubrik akademik akan ditampilkan di sini setelah audio dianalisis.\n\n"
        "- **Empat Indikator Rubrik**: Relevansi, Ketepatan Konsep, Kelengkapan Isi, dan Koherensi/Alur Logika.\n"
        "- **Umpan Balik Naratif**: Analisis kekuatan serta bagian yang perlu ditingkatkan oleh siswa.\n"
        "- **Skor Terstruktur**: Skala 1–5 per indikator dengan rata-rata skor akhir otomatis."
    )


def _empty_state_transcript_md():
    return (
        "### Transkrip Belum Tersedia\n\n"
        "Transkrip verbatim otomatis dari model **Whisper Medium** akan muncul di sini beserta durasi rekaman dan estimasi jumlah kata."
    )


def _empty_state_editor_html():
    return f"""
    <div class="empty-state-box">
        <div class="empty-state-icon">{_ikon_svg("waveform", 22)}</div>
        <div class="empty-state-title">Siap Menganalisis Rekaman Siswa</div>
        <p class="empty-state-desc">
            Unggah berkas audio atau rekam suara di panel kiri, lalu klik <strong>1. Transkrip &amp; Pisahkan Suara</strong> 
            untuk meninjau dan menyunting pembicara sebelum dinilai, atau klik <strong>Proses Otomatis Penuh</strong>.
        </p>
    </div>
    """


def _banner_editor_siap_html(jumlah_segmen=0, jumlah_pembicara=0):
    return f"""
    <div class="editor-info-banner">
        <div class="editor-banner-icon">{_ikon_svg("check", 13)}</div>
        <div class="editor-banner-content">
            <strong>Pemisahan Suara Selesai &middot; {jumlah_segmen} segmen &middot; {jumlah_pembicara} pembicara terdeteksi</strong>
            <span>Warna gelombang suara membedakan tiap pembicara. Gunakan tombol <strong>Split</strong>, <strong>+ Tambah Segmen</strong>, sunting rentang waktu, atau klik <strong>Deteksi</strong> untuk transkrip ulang parsial. Jika sudah sesuai, klik <strong>2. Nilai dengan AI</strong>.</span>
        </div>
    </div>
    """


_AUDIO_TOKEN_MAP = {}


def _daftarkan_token_audio(audio_path):
    """Mendaftarkan path audio aktif ke token sesi sementara agar aman untuk RPC deteksi parsial."""
    if not audio_path:
        return ""
    token = secrets.token_urlsafe(16)
    _AUDIO_TOKEN_MAP[token] = audio_path
    if len(_AUDIO_TOKEN_MAP) > 64:
        kunci_lama = next(iter(_AUDIO_TOKEN_MAP))
        _AUDIO_TOKEN_MAP.pop(kunci_lama, None)
    return token


def deteksi_segmen_parsial_rpc(payload):
    """Fungsi server Gradio untuk tombol 'Deteksi' (transkrip ulang parsial pada rentang detik tertentu)."""
    if isinstance(payload, list) and payload:
        payload = payload[0]
    if not isinstance(payload, dict):
        return {"ok": False, "error": "Format permintaan deteksi tidak valid."}

    token = str(payload.get("audio_token") or "").strip()
    audio_path = _AUDIO_TOKEN_MAP.get(token)
    if not audio_path or not os.path.exists(audio_path):
        return {
            "ok": False,
            "error": "Berkas audio sesi ini tidak ditemukan. Jalankan ulang '1. Transkrip & Pisahkan Suara'.",
        }

    try:
        teks = transkrip_parsial(
            audio_path,
            payload.get("start_time", 0.0),
            payload.get("end_time", 0.0),
        )
        return {"ok": True, "teks": teks}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def konversi_segmen_ke_editor_json(segmen_terstruktur, audio_file=None, durasi_audio=0.0, peaks=None):
    """Menyusun payload JSON untuk komponen editor segmen interaktif (waveform warna + tabel)."""
    daftar = []
    for idx, seg in enumerate(segmen_terstruktur or [], 1):
        daftar.append({
            "pembicara": str(seg.get("pembicara") or f"Pembicara {idx}").strip(),
            "mulai": round(float(seg.get("mulai", 0.0) or 0.0), 2),
            "selesai": round(float(seg.get("selesai", 0.0) or 0.0), 2),
            "teks": str(seg.get("teks") or "").strip(),
        })

    if peaks is None:
        peaks = ekstrak_waveform_peaks(audio_file, jumlah_bar=240) if audio_file else []

    audio_token = _daftarkan_token_audio(audio_file) if audio_file else ""
    audio_url_path = str(audio_file or "").replace("\\", "/")

    return json.dumps(
        {
            "session_id": secrets.token_urlsafe(8),
            "audio_token": audio_token,
            "audio_url_path": audio_url_path,
            "duration": round(float(durasi_audio or 0.0), 2),
            "peaks": peaks,
            "segments": daftar,
        },
        ensure_ascii=False,
    )


def konversi_segmen_ke_df(segmen_terstruktur):
    """Mengonversi daftar segmen terstruktur menjadi pandas DataFrame untuk editor Gradio."""
    if not segmen_terstruktur:
        return pd.DataFrame(columns=["No", "Pembicara", "Mulai (dtk)", "Selesai (dtk)", "Teks Transkripsi"])

    baris = []
    for idx, seg in enumerate(segmen_terstruktur, 1):
        baris.append({
            "No": idx,
            "Pembicara": seg.get("pembicara", f"Pembicara {idx}"),
            "Mulai (dtk)": round(float(seg.get("mulai", 0.0) or 0.0), 2),
            "Selesai (dtk)": round(float(seg.get("selesai", 0.0) or 0.0), 2),
            "Teks Transkripsi": seg.get("teks", "").strip(),
        })
    return pd.DataFrame(baris)


def parse_df_ke_segmen(df_input):
    """Membaca dan menormalkan DataFrame atau payload JSON editor menjadi daftar segmen terstruktur."""
    if df_input is None:
        return []

    if isinstance(df_input, str):
        teks_raw = df_input.strip()
        if not teks_raw:
            return []
        try:
            df_input = json.loads(teks_raw)
        except Exception:
            return []

    if isinstance(df_input, pd.DataFrame):
        records = df_input.to_dict(orient="records")
    elif isinstance(df_input, dict) and isinstance(df_input.get("segments"), list):
        records = df_input["segments"]
    elif isinstance(df_input, list):
        if len(df_input) > 0 and isinstance(df_input[0], dict):
            records = df_input
        else:
            records = []
            for row in df_input:
                if len(row) >= 5:
                    records.append({
                        "No": row[0],
                        "Pembicara": row[1],
                        "Mulai (dtk)": row[2],
                        "Selesai (dtk)": row[3],
                        "Teks Transkripsi": row[4],
                    })
    elif isinstance(df_input, dict) and "data" in df_input and "headers" in df_input:
        headers = df_input["headers"]
        records = [dict(zip(headers, r)) for r in df_input["data"]]
    else:
        records = []

    segmen_terstruktur = []
    for r in records:
        spk = str(
            r.get("Pembicara") or r.get("pembicara") or r.get("speaker_label") or "Pembicara 1"
        ).strip()
        mulai_raw = (
            r["Mulai (dtk)"] if "Mulai (dtk)" in r
            else r["Mulai"] if "Mulai" in r
            else r["mulai"] if "mulai" in r
            else r.get("start_time", 0.0)
        )
        try:
            mulai = round(max(0.0, float(mulai_raw)), 2)
        except (ValueError, TypeError):
            mulai = 0.0

        selesai_raw = (
            r["Selesai (dtk)"] if "Selesai (dtk)" in r
            else r["Selesai"] if "Selesai" in r
            else r["selesai"] if "selesai" in r
            else r.get("end_time", 0.0)
        )
        try:
            selesai = round(max(mulai, float(selesai_raw)), 2)
        except (ValueError, TypeError):
            selesai = mulai

        teks = str(
            r.get("Teks Transkripsi") or r.get("Teks") or r.get("teks") or r.get("text") or ""
        ).strip()
        # Jika teks sengaja dikosongkan guru, abaikan baris tersebut (dianggap noise/potongan terbuang)
        if teks:
            segmen_terstruktur.append({
                "pembicara": spk,
                "mulai": mulai,
                "selesai": selesai,
                "teks": teks,
            })
    return segmen_terstruktur


def format_dialogue_html(segmen_terstruktur):
    """Menyusun segmen dialog menjadi kartu percakapan terstruktur berwarna per pembicara."""
    if not segmen_terstruktur:
        return _empty_state_html("Belum Ada Dialog", "Dialog yang terpisah menurut giliran bicara akan tampil di sini.", "chat")

    semua_label = [seg.get("pembicara", "TIDAK DIKETAHUI") for seg in segmen_terstruktur]
    items_html = []
    for seg in segmen_terstruktur:
        spk = seg.get("pembicara", "TIDAK DIKETAHUI")
        idx_warna = indeks_warna_pembicara(spk, semua_label)
        kelas_spk = f"badge-spk-{idx_warna + 1}"
        card_spk = f"spk-card-{idx_warna + 1}"

        mulai = _format_detik(seg.get("mulai", 0))
        selesai = _format_detik(seg.get("selesai", 0))
        teks = html.escape(seg.get("teks", "").strip())

        items_html.append(f"""
        <div class="dialogue-card {card_spk}">
            <div class="dialogue-header">
                <span class="speaker-badge {kelas_spk}">
                    <span class="speaker-dot"></span> {html.escape(spk)}
                </span>
                <span class="dialogue-time">{mulai} &ndash; {selesai}</span>
            </div>
            <div class="dialogue-text">{teks}</div>
        </div>
        """)

    return f'<div class="dialogue-list">{"".join(items_html)}</div>'


def format_nlp_html(pembicara_ada, target, teks_aturan, teks_siswa, koreksi):
    """Menyusun laporan koreksi fonetik dan pra-pemrosesan teks ke dalam visual report."""
    label_target = target or "Seluruh Pembicara"
    daftar_pembicara_str = ", ".join(pembicara_ada) if pembicara_ada else "(tidak ada)"

    # Kondisi jika target pembicara tidak ditemukan
    if target and target not in pembicara_ada:
        return f"""
        <div class="nlp-container">
            <div class="callout-card callout-warning">
                <div class="callout-icon">{_ikon_svg("alert", 17)}</div>
                <div class="callout-body">
                    <strong>{html.escape(target)} tidak ditemukan dalam rekaman.</strong><br>
                    Pembicara yang terdeteksi: <em>{html.escape(daftar_pembicara_str)}</em>.<br>
                    Silakan atur nomor target pembicara yang sesuai pada pengaturan lanjutan di panel kiri, atau gunakan nilai 0 untuk mengevaluasi seluruh pembicara.
                </div>
            </div>
        </div>
        """

    if not teks_siswa and not teks_aturan:
        return _empty_state_html("Belum Ada Pra-pemrosesan", "Hasil normalisasi teks dan koreksi fonetik salah dengar akan tampil di sini.", "spellcheck")

    status_koreksi = koreksi.get("catatan", "-")
    diterapkan = koreksi.get("diterapkan", False)
    perubahan = koreksi.get("perubahan", [])

    status_badge_class = "status-badge-ok" if diterapkan else "status-badge-neutral"

    # Tabel Perubahan Kata
    if perubahan:
        baris_tabel = []
        for a, b in perubahan:
            baris_tabel.append(f"""
            <tr>
                <td><span class="badge-kata-asli">{html.escape(a)}</span></td>
                <td style="text-align:center; color: var(--redup);">&rarr;</td>
                <td><span class="badge-kata-koreksi">{html.escape(b)}</span></td>
            </tr>
            """)
        tabel_html = f"""
        <div class="koreksi-section">
            <div class="section-subjudul">Daftar Kata yang Dikoreksi Secara Fonetik:</div>
            <table class="tabel-koreksi">
                <thead>
                    <tr>
                        <th>Bentuk Salah Dengar (ASR)</th>
                        <th style="width: 30px;"></th>
                        <th>Koreksi Berdasarkan Topik</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join(baris_tabel)}
                </tbody>
            </table>
        </div>
        """
    else:
        tabel_html = f"""
        <div class="koreksi-info-box">
            <span class="info-icon">{_ikon_svg("info", 15)}</span>
            <span>Tidak ditemukan istilah salah dengar fonetik yang perlu diperbaiki. Teks transkripsi sudah konsisten dengan leksikon topik.</span>
        </div>
        """

    return f"""
    <div class="nlp-container">
        <div class="nlp-summary-card">
            <div class="nlp-badge-group">
                <span class="status-badge {status_badge_class}">
                    <span class="dot"></span> Status: {html.escape(status_koreksi)}
                </span>
                <span class="status-badge status-badge-target">
                    {_ikon_svg("user", 13)} Target Evaluasi: {html.escape(label_target)}
                </span>
            </div>
            <div class="nlp-meta-info">
                <strong>Pembicara terdeteksi:</strong> {html.escape(daftar_pembicara_str)}
            </div>
        </div>

        {tabel_html}

        <div class="nlp-compare-grid">
            <div class="compare-card">
                <div class="compare-header">
                    <span class="compare-title">Teks Sebelum Koreksi</span>
                    <span class="compare-tag">{html.escape(label_target)}</span>
                </div>
                <div class="compare-body">{html.escape(teks_aturan or "(kosong)")}</div>
            </div>
            <div class="compare-card highlight-card">
                <div class="compare-header">
                    <span class="compare-title">Teks Terkoreksi (Dinilai LLM)</span>
                    <span class="compare-tag tag-ready">Siap Evaluasi</span>
                </div>
                <div class="compare-body">{html.escape(teks_siswa or teks_aturan or "(kosong)")}</div>
            </div>
        </div>
    </div>
    """


def format_full_transcript_markdown(full_text, durasi_audio=0, model_name="medium"):
    """Menyusun tampilan transkrip penuh dengan metadata ringkas."""
    if not full_text or full_text == "Transkripsi gagal.":
        return _empty_state_transcript_md()

    jumlah_kata = len(full_text.split())
    durasi_str = _format_detik(durasi_audio)

    return f"""
<div class="transcript-meta-bar">
    <span class="meta-pill">{_ikon_svg("clock", 13)} Durasi: <strong>{durasi_str}</strong></span>
    <span class="meta-pill">{_ikon_svg("doc", 13)} Total: <strong>{jumlah_kata} kata</strong></span>
    <span class="meta-pill">{_ikon_svg("cpu", 13)} ASR: <strong>Whisper {model_name}</strong></span>
</div>

### Teks Transkripsi Lengkap

{full_text}
"""


def deteksi_peran_ucapan(teks_pembicara, topik=""):
    """Menganalisis teks ucapan pembicara untuk memperkirakan perannya:
    'PENANYA' (Guru yang memberikan pertanyaan/instruksi) atau 
    'PENJAWAB' (Siswa yang menjelaskan materi).
    """
    if not teks_pembicara or not teks_pembicara.strip():
        return "TIDAK_BICARA", 0
    teks = teks_pembicara.lower()

    # Frasa pembuka/penanda khas siswa yang menjawab di kelas
    frasa_kunci_siswa = [
        r"\bsaya\s*,?\s*bu\b", r"\bya\s*,?\s*bu\b", r"\biya\s*,?\s*bu\b",
        r"\bsaya\s*,?\s*pak\b", r"\bya\s*,?\s*pak\b", r"\biya\s*,?\s*pak\b",
        r"\bmau\s+menjawab\b", r"\bizin\s+menjawab\b",
        r"\bmau\s+menambahkan\b", r"\bizin\s+menambahkan\b",
        r"\bmau\s+menamakan\b", r"\bmenurut\s+saya\b",
    ]
    kata_kunci_penjawab = [
        r"\bkarena\b", r"\bsehingga\b", r"\byaitu\b", r"\bmerupakan\b",
        r"\badalah\b", r"\bcontohnya\b", r"\bmisalnya\b", r"\bpertama\b",
        r"\bkedua\b", r"\bselanjutnya\b", r"\bprosesnya\b", r"\bterdiri\s+dari\b",
        r"\bfungsinya\b", r"\bberfungsi\b", r"\btujuannya\b", r"\bmenghasilkan\b",
        r"\bdapat\s+disimpulkan\b", r"\bsedangkan\b", r"\bkalau\b",
    ]
    skor_penjawab = sum(4 for p in frasa_kunci_siswa if re.search(p, teks))
    skor_penjawab += sum(2 for p in kata_kunci_penjawab if re.search(p, teks))

    # Kata/frasa kunci penanya (Guru) dengan batas kata utuh (\b)
    kata_kunci_penanya = [
        r"\bcoba\b", r"\bjelaskan\b", r"\bsebutkan\b", r"\bapakah\b",
        r"\bapa\s+itu\b", r"\bapa\s+sih\b", r"\bapasih\b", r"\bapa\s+bedanya\b",
        r"\bapa\s+fungsi\b", r"\bmengapa\b", r"\bbagaimana\b", r"\bsiapa\b",
        r"\bmana\b", r"\bpertanyaan\b", r"\bpertanyaannya\b", r"\bsilakan\b",
        r"\blanjutkan\b", r"\bbagus\b", r"\bibu\s+mau\s+tanya\b",
        r"\bbapak\s+mau\s+tanya\b", r"\bada\s+yang\s+tahu\b", r"\bjawablah\b",
    ]
    skor_penanya = sum(2 for p in kata_kunci_penanya if re.search(p, teks))
    skor_penanya += teks.count("?") * 3

    kata_ucapan = re.findall(r"\w+", teks)
    if len(kata_ucapan) >= 25:
        skor_penjawab += 4
    elif len(kata_ucapan) < 18 and skor_penanya >= 2 and skor_penjawab == 0:
        skor_penanya += 4

    # Jika pembicara jelas memperkenalkan diri sebagai siswa yang menjawab,
    # tetap tetapkan sebagai PENJAWAB walaupun transkrip ASR memuat tanda '?'
    if any(re.search(p, teks) for p in frasa_kunci_siswa):
        return "PENJAWAB", max(skor_penjawab, skor_penanya + 1)

    if skor_penanya > skor_penjawab and skor_penanya >= 3:
        return "PENANYA", skor_penanya
    return "PENJAWAB", skor_penjawab


def tentukan_pembicara_guru(pembicara_ada, segmen_terstruktur, topik=""):
    """Menemukan pembicara tunggal yang paling tepat sebagai Guru (Penanya).
    
    Di kelas/ujian lisan, penanya/guru maksimal hanya 1 orang.
    Mengembalikan label pembicara guru (mis. 'Pembicara 1') atau None jika tidak ada penanya jelas.
    """
    if len(pembicara_ada) <= 1:
        return None

    # Jika guru sudah memberi label eksplisit di tabel editor
    for spk in pembicara_ada:
        spk_low = spk.lower()
        if "guru" in spk_low or "penanya" in spk_low:
            return spk

    skor_guru = {}
    for spk in pembicara_ada:
        spk_low = spk.lower()
        if "siswa" in spk_low or "murid" in spk_low or "penjawab" in spk_low:
            continue
        t_spk = susun_teks_pembicara(segmen_terstruktur, spk)
        peran, skor = deteksi_peran_ucapan(t_spk, topik)
        if peran == "PENANYA":
            skor_guru[spk] = skor

    if not skor_guru:
        return None

    # Hanya 1 pembicara dengan skor penanya tertinggi yang ditetapkan sebagai Guru
    return max(skor_guru, key=skor_guru.get)


# ==============================
# CORE PROCESSING PIPELINES (TWO-STAGE & INSTANT)
# ==============================
def tahap1_transkrip_dan_diarisasi(
    audio_file,
    num_speakers_val,
    model_name="medium",
    progress=gr.Progress(track_tqdm=True),
):
    """Tahap 1: Validasi audio, reduksi noise, transkripsi Whisper (medium), dan diarization Pyannote.
    
    Menghasilkan data segmen ucapan dan pembicara untuk ditinjau / disunting guru di tabel editor.
    """
    model_name = "medium"
    if not audio_file:
        pesan_err = "Silakan unggah berkas audio atau rekam suara terlebih dahulu di panel kiri."
        gr.Warning(pesan_err)
        return (
            konversi_segmen_ke_editor_json([]),
            _empty_state_html("Belum Ada Rekaman", pesan_err, "alert"),
            f"> **Catatan:** *{pesan_err}*",
            {},
            None,
            gr.update(selected="tab-editor"),
            _empty_state_editor_html(),
            gr.update(visible=False),
        )

    num_speakers = min(int(num_speakers_val), MAX_SPEAKERS)
    print(f"Mulai Tahap 1: Transkripsi Whisper ({model_name}) dan Pyannote Diarization...")

    mulai_proses = time.perf_counter()
    waktu_tahap = {}

    def catat(nama, sejak):
        waktu_tahap[nama] = round(time.perf_counter() - sejak, 2)
        return time.perf_counter()

    # Validasi Audio
    progress(0.05, desc="Memvalidasi berkas audio...")
    try:
        durasi_audio = validate_audio(audio_file)
    except AudioValidationError as e:
        pesan = f"Validasi gagal: {e}"
        print(f"[GALAT] {pesan}")
        gr.Warning(pesan)
        return (
            konversi_segmen_ke_editor_json([]),
            _empty_state_html("Validasi Audio Gagal", str(e), "alert"),
            f"> **Peringatan:** *{pesan}*",
            {},
            None,
            gr.update(selected="tab-editor"),
            _empty_state_html("Validasi Audio Gagal", str(e), "alert"),
            gr.update(visible=False),
        )

    # Pra-pemrosesan Audio
    progress(0.15, desc="Pra-pemrosesan audio (noise reduction & normalisasi)...")
    processed_audio = preprocess_audio(audio_file)
    penanda = catat("audio", mulai_proses)

    try:
        # Transkripsi Whisper (wajib medium)
        selected_model = get_whisper_model("medium")
        progress(0.30, desc="Mengonversi suara ke teks dengan Whisper ASR (medium)...")
        print(f"Mulai transkripsi Whisper dengan model '{model_name}'...")
        result = selected_model.transcribe(
            processed_audio,
            verbose=False,
            language=BAHASA,
            fp16=(DEVICE == "cuda"),
        )
        full_text = result.get("text", "Transkripsi gagal.").strip()
        penanda = catat("transcribe", penanda)
        print(f"Transkripsi Whisper selesai ({waktu_tahap['transcribe']:.1f} detik).")

        # Diarisasi Pyannote
        progress(0.65, desc="Mengidentifikasi giliran pembicara (Pyannote Diarization)...")
        print("Mulai diarization Pyannote...")
        diarization_result = pyannote_diarization(processed_audio, num_speakers)
        cleaned_diarization = Annotation(uri=diarization_result.uri)
        for turn, track, label in diarization_result.itertracks(yield_label=True):
            if turn.duration > MIN_SPEECH_DURATION_S:
                cleaned_diarization[turn, track] = label

        sorted_labels = sorted(cleaned_diarization.labels())
        speaker_map = {label: f"Pembicara {i+1}" for i, label in enumerate(sorted_labels)}

        segmen_terstruktur = []
        for segment in result["segments"]:
            seg_start, seg_end = segment['start'], segment['end']
            speaker_durations = {}
            for turn, _, speaker_label in cleaned_diarization.itertracks(yield_label=True):
                intersection = turn & Segment(seg_start, seg_end)
                if intersection:
                    speaker_durations[speaker_label] = speaker_durations.get(speaker_label, 0) + intersection.duration

            if speaker_durations:
                dominant_speaker_label = max(speaker_durations, key=speaker_durations.get)
                speaker_name = speaker_map.get(dominant_speaker_label, "TIDAK DIKETAHUI")
            else:
                speaker_name = "TIDAK DIKETAHUI"

            segmen_terstruktur.append({
                "pembicara": speaker_name,
                "mulai": seg_start,
                "selesai": seg_end,
                "teks": segment['text'].strip(),
            })
        penanda = catat("diarize", penanda)
        print(f"Pipeline diarization selesai ({waktu_tahap['diarize']:.1f} detik).")

        progress(0.95, desc="Menyiapkan visualisasi audio & editor segmen...")
        audio_putar = _siapkan_audio_pemutar(audio_file)
        editor_json = konversi_segmen_ke_editor_json(
            segmen_terstruktur,
            audio_file=audio_putar,
            durasi_audio=durasi_audio,
        )
        dialogue_html = format_dialogue_html(segmen_terstruktur)
        full_text_md = format_full_transcript_markdown(full_text, durasi_audio, model_name)

        pembicara_ada = daftar_pembicara(segmen_terstruktur)
        banner_html = _banner_editor_siap_html(len(segmen_terstruktur), len(pembicara_ada))

        durasi_tahap1 = round(time.perf_counter() - mulai_proses, 2)
        audio_state = {
            "audio_file": audio_file,
            "audio_putar": audio_putar,
            "durasi_audio": durasi_audio,
            "model_name": model_name,
            "waktu_tahap": waktu_tahap,
            "segmen_terstruktur": segmen_terstruktur,
            "mulai_proses": mulai_proses,
            "durasi_tahap1": durasi_tahap1,
        }

        gr.Info(f"Transkrip & pemisahan suara selesai ({len(segmen_terstruktur)} segmen). Silakan periksa di tabel editor.")
        return (
            editor_json,
            dialogue_html,
            full_text_md,
            audio_state,
            audio_putar,
            gr.update(selected="tab-editor"),
            banner_html,
            gr.update(visible=True),
        )

    finally:
        if processed_audio != audio_file and os.path.exists(processed_audio):
            os.remove(processed_audio)
            print(f"File sementara {processed_audio} dihapus.")


def pratinjau_suntingan_dialog(df_segmen, audio_state):
    """Memperbarui pratinjau kartu dialog & transkrip teks langsung dari suntingan tabel."""
    segmen = parse_df_ke_segmen(df_segmen)
    if not segmen:
        gr.Warning("Tabel segmen kosong atau tidak ada teks yang diisi.")
        return gr.update(), gr.update()

    durasi = 0
    model_name = "medium"
    if isinstance(audio_state, dict):
        durasi = audio_state.get("durasi_audio", 0)
        model_name = audio_state.get("model_name", "medium")

    dialogue_html = format_dialogue_html(segmen)
    full_text = " ".join(s["teks"] for s in segmen)
    full_text_md = format_full_transcript_markdown(full_text, durasi, model_name)

    gr.Info("Pratinjau dialog & transkrip telah diperbarui dari suntingan tabel!")
    return dialogue_html, full_text_md


def tahap2_evaluasi_llm(
    df_segmen,
    topik,
    pembicara_dinilai,
    audio_state,
    request: gr.Request = None,
    progress=gr.Progress(track_tqdm=True),
):
    """Tahap 2: Menjalankan pra-pemrosesan teks, evaluasi LLM rubrik, dan simpan histori.
    
    Menggunakan segmen yang telah diverifikasi/disunting secara manual oleh guru.
    """
    if not audio_state or not isinstance(audio_state, dict) or not audio_state.get("audio_file"):
        pesan_err = "Silakan jalankan '1. Transkrip & Pisahkan Suara' terlebih dahulu sebelum melakukan evaluasi."
        gr.Warning(pesan_err)
        return (
            f"### Belum Ada Data Audio\n\n{pesan_err}",
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(selected="tab-editor"),
        )

    if not topik or not topik.strip():
        pesan_err = "Kolom 'Pertanyaan Guru (Rubrik)' di panel kiri belum diisi. Harap masukkan pertanyaan evaluasi terlebih dahulu."
        gr.Warning(pesan_err)
        return (
            f"### Topik Belum Diisi\n\n{pesan_err}",
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(selected="tab-penilaian"),
        )

    segmen_terstruktur = parse_df_ke_segmen(df_segmen)
    if not segmen_terstruktur:
        segmen_terstruktur = audio_state.get("segmen_terstruktur", [])

    if not segmen_terstruktur:
        pesan_err = "Tidak ada segmen percakapan yang tersedia untuk dinilai."
        gr.Warning(pesan_err)
        return (
            f"### Tidak Ada Segmen\n\n{pesan_err}",
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(selected="tab-editor"),
        )

    audio_file = audio_state.get("audio_file")
    durasi_audio = audio_state.get("durasi_audio", 0)
    model_name = "medium"
    waktu_tahap = dict(audio_state.get("waktu_tahap") or {})
    mulai_tahap2 = time.perf_counter()
    durasi_tahap1 = audio_state.get("durasi_tahap1")
    if durasi_tahap1 is None:
        durasi_tahap1 = sum(
            float(waktu_tahap.get(k) or 0.0) for k in ("audio", "transcribe", "diarize")
        )

    penanda = mulai_tahap2
    def catat(nama, sejak):
        waktu_tahap[nama] = round(time.perf_counter() - sejak, 2)
        return time.perf_counter()

    full_text = " ".join(s["teks"] for s in segmen_terstruktur)

    # Pra-pemrosesan Teks & Koreksi Fonetik
    progress(0.15, desc="Pra-pemrosesan teks & penyusunan ucapan pembicara...")
    pembicara_ada = daftar_pembicara(segmen_terstruktur)
    try:
        target_val = int(pembicara_dinilai) if pembicara_dinilai is not None else 0
    except (ValueError, TypeError):
        target_val = 0

    is_multi = (target_val == -1)
    is_auto_answer = (target_val == -2)
    target_langsung = None
    teks_aturan_multi = {}
    teks_siswa_multi = {}
    koreksi_multi = {}

    guru_terpilih = tentukan_pembicara_guru(pembicara_ada, segmen_terstruktur, topik)

    if is_auto_answer:
        daftar_siswa = [spk for spk in pembicara_ada if spk != guru_terpilih and "guru" not in spk.lower()]
        if not daftar_siswa:
            daftar_siswa = pembicara_ada

        if len(daftar_siswa) > 1:
            is_multi = True
            target_val = -1
            print(f"Otomatis Deteksi Penjawab: Terdeteksi {len(daftar_siswa)} siswa ({', '.join(daftar_siswa)}). Mengaktifkan multi-penilaian.")
        elif daftar_siswa:
            target_langsung = daftar_siswa[0]
            print(f"Otomatis Deteksi Penjawab: Memilih tunggal {target_langsung} sebagai siswa yang menjawab.")

    teks_aturan = ""
    teks_siswa = ""
    teks_llm = None
    koreksi = {}

    if is_multi:
        target = "Multi-Pembicara (Semua Siswa Terpisah)"
        for spk in pembicara_ada:
            t_raw = susun_teks_pembicara(segmen_terstruktur, spk)
            kor = koreksi_asr_aturan(t_raw, topik)
            teks_aturan_multi[spk] = t_raw
            teks_siswa_multi[spk] = kor["teks"]
            koreksi_multi[spk] = kor

        teks_aturan = "\n\n".join([f"[{spk}]: {teks_aturan_multi[spk]}" for spk in pembicara_ada if teks_aturan_multi.get(spk)])
        teks_siswa = "\n\n".join([f"[{spk}]: {teks_siswa_multi[spk]}" for spk in pembicara_ada if teks_siswa_multi.get(spk)])
        koreksi = {
            "teks": teks_siswa,
            "diterapkan": any(k.get("diterapkan") for k in koreksi_multi.values()),
            "catatan": f"Koreksi fonetik multi-pembicara ({len(pembicara_ada)} pembicara terdeteksi)",
            "perubahan": [p for k in koreksi_multi.values() for p in k.get("perubahan", [])],
        }
    elif target_langsung or target_val > 0:
        target = target_langsung or f"Pembicara {target_val}"
        if target not in pembicara_ada:
            if pembicara_ada:
                target_asli = target
                kandidat_siswa = [s for s in pembicara_ada if s != guru_terpilih and "guru" not in s.lower()]
                target = kandidat_siswa[0] if kandidat_siswa else pembicara_ada[0]
                teks_aturan = susun_teks_pembicara(segmen_terstruktur, target)
                koreksi = koreksi_asr_aturan(teks_aturan, topik)
                teks_siswa = koreksi["teks"]
                if koreksi["diterapkan"]:
                    teks_llm = teks_siswa
                koreksi["catatan"] = f"{target_asli} tidak ada dalam rekaman (terdeteksi: {', '.join(pembicara_ada)}). Dialihkan otomatis ke {target}."
            else:
                teks_siswa = ""
                koreksi = {"teks": "", "diterapkan": False, "catatan": f"{target} tidak ditemukan dalam rekaman", "perubahan": []}
        else:
            teks_aturan = susun_teks_pembicara(segmen_terstruktur, target)
            koreksi = koreksi_asr_aturan(teks_aturan, topik)
            teks_siswa = koreksi["teks"]
            if koreksi["diterapkan"]:
                teks_llm = teks_siswa
    else:
        target = None
        teks_aturan = susun_teks_pembicara(segmen_terstruktur, None)
        koreksi = koreksi_asr_aturan(teks_aturan, topik)
        teks_siswa = koreksi["teks"]
        if koreksi["diterapkan"]:
            teks_llm = teks_siswa

    penanda = catat("text", penanda)

    # Evaluasi LLM Gemini
    progress(0.40, desc="Mengevaluasi konten respons lisan dengan Gemini LLM...")
    hasil = None
    if is_multi:
        evaluasi_per_pembicara = {}
        galat_multi = []
        for idx, spk in enumerate(pembicara_ada):
            t_spk = teks_siswa_multi.get(spk, "").strip()
            if not t_spk:
                evaluasi_per_pembicara[spk] = None
                continue

            if (guru_terpilih and spk == guru_terpilih and len(pembicara_ada) > 1) or "guru" in spk.lower():
                print(f"Catatan: {spk} diidentifikasi sebagai Guru/Penanya (dilewati dari penilaian rubrik).")
                evaluasi_per_pembicara[spk] = {"_peran": "Guru / Penanya", "_dilewati": True}
                continue

            try:
                progress(0.40 + (idx / max(len(pembicara_ada), 1)) * 0.40, desc=f"Menilai respons {spk} dengan Gemini LLM...")
                h = evaluate_response(topik, t_spk)
                evaluasi_per_pembicara[spk] = h
            except EvaluationError as e:
                galat_multi.append(f"{spk}: {e}")

        if any(evaluasi_per_pembicara.values()):
            hasil = {"_multi": True, "evaluasi_per_pembicara": evaluasi_per_pembicara}
            audio_state["evaluasi_per_pembicara"] = dict(evaluasi_per_pembicara)
            audio_state["topik_terakhir"] = topik.strip()
            eval_result = format_hasil_multi(hasil)
            if galat_multi:
                eval_result += "\n\n> **Catatan:** " + "; ".join(galat_multi)
        else:
            eval_result = "### Evaluasi Multi-Pembicara Gagal\n\n" + "\n".join(galat_multi or ["Tidak ada ucapan yang dapat dinilai."])
    elif not teks_siswa:
        spk_info = ", ".join(pembicara_ada) if pembicara_ada else "Tidak ada pembicara yang terdeteksi"
        eval_result = (
            f"### Tidak Ada Teks yang Dapat Dinilai untuk {target or 'Target'}\n\n"
            f"- **Target yang dicari**: `{target or 'Tidak ditentukan'}`\n"
            f"- **Pembicara terdeteksi dalam audio**: `{spk_info}`\n\n"
            f"**Penyebab**: Rekaman ini tidak memuat ucapan dari {target or 'target'}.\n"
        )
    else:
        try:
            progress(0.70, desc="Menilai jawaban lisan dengan Gemini LLM...")
            hasil_tunggal = evaluate_response(topik, teks_siswa)
            # Bila guru menilai pembicara satu per satu pada rekaman yang sama (misal
            # memilih Pembicara 1 lalu Pembicara 2), gabungkan hasil penilaiannya agar
            # nilai siswa sebelumnya tidak hilang/tertimpa.
            if target:
                tersimpan = dict(audio_state.get("evaluasi_per_pembicara") or {})
                if (audio_state.get("topik_terakhir") or "").strip() != topik.strip():
                    tersimpan = {}
                # Hanya pertahankan pembicara yang masih ada di segmen saat ini
                tersimpan = {k: v for k, v in tersimpan.items() if k in pembicara_ada}
                tersimpan[target] = hasil_tunggal
                audio_state["evaluasi_per_pembicara"] = tersimpan
                audio_state["topik_terakhir"] = topik.strip()
                siswa_dinilai = [
                    k for k, v in tersimpan.items()
                    if v and not v.get("_dilewati")
                ]
                if len(siswa_dinilai) > 1:
                    evaluasi_urut = {
                        spk: tersimpan[spk]
                        for spk in pembicara_ada
                        if spk in tersimpan
                    }
                    hasil = {"_multi": True, "evaluasi_per_pembicara": evaluasi_urut}
                    eval_result = format_hasil_multi(hasil)
                else:
                    hasil = hasil_tunggal
                    eval_result = format_hasil(hasil)
            else:
                audio_state["evaluasi_per_pembicara"] = {}
                hasil = hasil_tunggal
                eval_result = format_hasil(hasil)
        except EvaluationError as e:
            eval_result = f"### Evaluasi Gagal\n\n{e}"

    penanda = catat("evaluate", penanda)

    # Simpan ke basis data
    progress(0.92, desc="Menyimpan rekaman dan hasil evaluasi ke histori...")
    id_user = id_user_dari_token(request.cookies.get("session-id")) if request else None
    if id_user is None:
        eval_result += "\n\n> **Sesi Tamu**: Hasil tidak otomatis tersimpan ke histori karena belum masuk akun guru."
    else:
        try:
            total_waktu_proses = round(float(durasi_tahap1) + (time.perf_counter() - mulai_tahap2), 1)
            id_audio_lama = audio_state.get("id_audio")
            if id_audio_lama and hasil:
                diperbarui = db.perbarui_hasil_evaluasi(
                    id_audio=id_audio_lama,
                    id_user=id_user,
                    segmen=segmen_terstruktur,
                    full_text=full_text,
                    corrected_text=teks_aturan,
                    llm_text=teks_llm,
                    topik=topik or None,
                    hasil_evaluasi=hasil,
                    pembicara_dinilai=target,
                    waktu_proses=total_waktu_proses,
                    waktu_tahap=waktu_tahap,
                )
                if diperbarui:
                    id_audio = id_audio_lama
                else:
                    id_audio = db.simpan_hasil(
                        id_user=id_user,
                        filename=os.path.basename(audio_file),
                        durasi=durasi_audio,
                        segmen=segmen_terstruktur,
                        full_text=full_text,
                        corrected_text=teks_aturan,
                        llm_text=teks_llm,
                        topik=topik or None,
                        hasil_evaluasi=hasil,
                        pembicara_dinilai=target,
                        filepath=simpan_rekaman(audio_file),
                        waktu_proses=total_waktu_proses,
                        waktu_tahap=waktu_tahap,
                    )
                    audio_state["id_audio"] = id_audio
            else:
                id_audio = db.simpan_hasil(
                    id_user=id_user,
                    filename=os.path.basename(audio_file),
                    durasi=durasi_audio,
                    segmen=segmen_terstruktur,
                    full_text=full_text,
                    corrected_text=teks_aturan,
                    llm_text=teks_llm,
                    topik=topik or None,
                    hasil_evaluasi=hasil,
                    pembicara_dinilai=target,
                    filepath=simpan_rekaman(audio_file),
                    waktu_proses=total_waktu_proses,
                    waktu_tahap=waktu_tahap,
                )
                audio_state["id_audio"] = id_audio
            if hasil:
                eval_result += f"\n\n> **Tersimpan ke Histori**: Rekaman dan penilaian dicatat dengan ID `{id_audio}`."
            else:
                eval_result += f"\n\n> **Tersimpan ke Histori**: Rekaman dan transkrip dicatat dengan ID `{id_audio}` (tanpa skor penilaian)."
        except Exception as e:
            eval_result += f"\n\n> **Catatan Penyimpanan**: Hasil tidak tersimpan ke histori ({type(e).__name__}). Namun transkrip dan skor di atas tetap sah."

    dialogue_html = format_dialogue_html(segmen_terstruktur)
    nlp_html = format_nlp_html(pembicara_ada, target, teks_aturan, teks_siswa, koreksi)
    full_text_md = format_full_transcript_markdown(full_text, durasi_audio, model_name)

    gr.Info("Penilaian AI selesai. Hasil evaluasi dan skor rubrik telah diperbarui.")
    return eval_result, dialogue_html, nlp_html, full_text_md, gr.update(selected="tab-penilaian")


def proses_otomatis_penuh(
    audio_file,
    num_speakers_val,
    topik,
    pembicara_dinilai,
    model_name="medium",
    request: gr.Request = None,
    progress=gr.Progress(track_tqdm=True),
):
    """Menjalankan seluruh pipeline secara langsung (otomatis tanpa henti) dengan Whisper medium."""
    model_name = "medium"
    # 1. Jalankan Tahap 1
    t1_res = tahap1_transkrip_dan_diarisasi(audio_file, num_speakers_val, model_name, progress)
    df_segmen, dialogue_html, full_text_md, audio_state, audio_path, _, banner_html, workspace_vis = t1_res

    if not audio_state or not audio_state.get("audio_file"):
        return (
            df_segmen,
            dialogue_html,
            full_text_md,
            _empty_state_html("Analisis Gagal", "Proses terhenti pada validasi audio.", "alert"),
            "### Proses Gagal\n\nAudio tidak valid.",
            audio_state,
            audio_path,
            gr.update(selected="tab-editor"),
            banner_html,
            gr.update(visible=False),
        )

    # 2. Jalankan Tahap 2
    t2_res = tahap2_evaluasi_llm(df_segmen, topik, pembicara_dinilai, audio_state, request, progress)
    eval_result, dialogue_html2, nlp_html, full_text_md2, tabs_target = t2_res

    return (
        df_segmen,
        dialogue_html2,
        full_text_md2,
        nlp_html,
        eval_result,
        audio_state,
        audio_path,
        tabs_target,
        banner_html,
        workspace_vis,
    )


def asr_pipeline(audio_file, num_speakers_val, topik="", pembicara_dinilai=1, model_name="medium",
                 request: gr.Request = None, progress=gr.Progress(track_tqdm=True)):
    """Fungsi pembungkus kompatibel untuk skrip lama / pengujian (mengembalikan tuple 4 nilai)."""
    res = proses_otomatis_penuh(audio_file, num_speakers_val, topik, pembicara_dinilai, "medium", request, progress)
    return res[1], res[2], res[3], res[4]


# ==============================
# GRADIO UNIFIED INTERFACE (APPLE HIG)
# ==============================
# Script & Viewport untuk Gradio (HP viewport-fit + bebas pilih semua format audio)
HEAD_SELARAS = """
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
<script>
(function () {
    function bukaBatasanFormatAudio() {
        document.querySelectorAll('.gradio-audio input[type="file"], input[type="file"][accept*="audio"]').forEach(function (inp) {
            if (inp.hasAttribute('accept')) {
                inp.removeAttribute('accept');
            }
        });
    }
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', bukaBatasanFormatAudio);
    } else {
        bukaBatasanFormatAudio();
    }
    var obs = new MutationObserver(bukaBatasanFormatAudio);
    var startObs = function () {
        if (document.body) {
            obs.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['accept'] });
            bukaBatasanFormatAudio();
        }
    };
    if (document.body) startObs();
    else document.addEventListener('DOMContentLoaded', startObs);
})();
</script>
"""


def tema_modul():
    return gr.themes.Soft(
        primary_hue="blue",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "-apple-system", "BlinkMacSystemFont", "system-ui", "sans-serif"],
        font_mono=["SF Mono", "ui-monospace", "Consolas", "monospace"],
    )


# Gaya modul selaras 100% dengan _tokens.css (Apple Human Interface Guidelines)
CSS_SELARAS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    /* Kanvas & Permukaan (Apple System Backgrounds - selaras _tokens.css) */
    --kertas: #f5f5f7;
    --kartu: #ffffff;
    --permukaan-2: #f8f8fa;
    --tinta: #1d1d1f;
    --redup: #636366;          /* Rasio kontras >= 5.7:1 pada putih (WCAG AA) */
    --redup-tua: #48484a;

    /* Garis Batas & Pembatas (Separators) */
    --garis: rgba(0, 0, 0, 0.08);
    --garis-tegas: rgba(0, 0, 0, 0.15);

    /* Warna Aksen Sistem (Apple System Blue) */
    --pinus: #0071e3;
    --pinus-tua: #0058b0;
    --pinus-muda: rgba(0, 113, 227, 0.08);

    /* Warna Semantik (Kontras teruji WCAG AA) */
    --amber: #c95100;
    --amber-muda: rgba(245, 99, 0, 0.09);
    --hijau-ok: #1d7d35;
    --hijau-ok-bg: rgba(52, 199, 89, 0.12);
    --merah: #c9261d;
    --merah-bg: rgba(255, 59, 48, 0.10);

    --f-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Segoe UI', Roboto, sans-serif;
    --f-mono: 'SF Mono', ui-monospace, Menlo, Monaco, Consolas, monospace;

    --radius-sm: 8px;
    --radius-md: 12px;
    --radius-lg: 16px;
}

/* Halaman dapat digeser (scroll) dengan bebas ke atas/bawah */
html, body {
    height: auto !important;
    min-height: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow-x: hidden !important;
    overflow-y: auto !important;
    background: var(--kertas) !important;
    font-family: var(--f-sans) !important;
    color: var(--tinta) !important;
    -webkit-font-smoothing: antialiased;
}

.gradio-container,
.gradio-container > .main,
.gradio-container > .main > .wrap,
.gradio-container .contain {
    background: var(--kertas) !important;
    max-width: 100% !important;
    width: 100% !important;
    height: auto !important;
    margin: 0 !important;
    padding: 0 !important;
    box-sizing: border-box !important;
    overflow: visible !important;
}

.gradio-container {
    min-height: 100vh !important;
    padding: 1.1rem 1.35rem 2.5rem !important;
}

/* Sembunyikan header internal Gradio karena sudah ada di shell aplikasi */
#judul-modul { display: none !important; }

/* Baris utama: Split-View macOS yang bebas digeser */
#row-utama {
    display: flex !important;
    flex-wrap: nowrap !important;
    gap: 1.25rem !important;
    align-items: flex-start !important;
    width: 100% !important;
    max-width: 100% !important;
    height: auto !important;
    box-sizing: border-box !important;
}

/* Panel Masukan (Kiri) dan Hasil (Kanan) tumbuh mengikuti isi dan bisa digeser */
#panel-masukan, #panel-hasil {
    background: var(--kartu) !important;
    border: 1px solid var(--garis) !important;
    border-radius: var(--radius-lg) !important;
    padding: 1.2rem 1.35rem !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04), 0 4px 12px rgba(0, 0, 0, 0.02) !important;
    box-sizing: border-box !important;
    height: auto !important;
    max-height: none !important;
    min-height: calc(100vh - 2.4rem) !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: flex-start !important;
    overflow: visible !important;
    min-width: 0 !important;
}

#panel-masukan {
    gap: 0.7rem !important;
}

#panel-masukan > * {
    flex-shrink: 0 !important;
    width: 100% !important;
}

@media (max-width: 960px) {
    #row-utama {
        flex-direction: column !important;
        gap: 0.9rem !important;
    }
    #panel-masukan, #panel-hasil {
        min-height: auto !important;
        width: 100% !important;
    }
}

@media (max-width: 768px) {
    .gradio-container {
        padding: 0.7rem max(0.65rem, env(safe-area-inset-right, 0px)) 2rem max(0.65rem, env(safe-area-inset-left, 0px)) !important;
    }

    #panel-masukan, #panel-hasil {
        padding: 0.95rem 0.9rem !important;
        border-radius: 14px !important;
    }

    .inspector-header {
        flex-wrap: wrap;
        gap: 0.4rem;
    }

    /* Target sentuh Apple HIG >= 44pt & cegah zoom otomatis iOS */
    textarea, input[type="text"] {
        font-size: 16px !important;
        padding: 0.55rem 0.75rem !important;
    }

    #tombol-step-1, #tombol-step-2-left,
    #tombol-lanjut, #tombol-instan, #tombol-step-1-ulang,
    #tombol-refresh-preview, #tombol-step-2-editor, #tombol-ubah-audio {
        min-height: 44px !important;
        font-size: 0.88rem !important;
    }

    #baris-aksi-sekunder {
        flex-direction: column !important;
        gap: 0.5rem !important;
    }

    #tombol-instan, #tombol-step-1-ulang {
        flex: 1 1 auto !important;
        width: 100% !important;
    }

    #summary-header-row {
        flex-wrap: wrap !important;
        gap: 0.55rem !important;
    }

    .audio-summary-card .summary-name {
        max-width: 220px;
    }

    #tombol-ubah-audio {
        width: 100% !important;
    }

    #editor-toolbar-row {
        flex-direction: column !important;
        align-items: stretch !important;
        gap: 0.5rem !important;
    }

    #editor-toolbar-row button {
        width: 100% !important;
    }

    #wizard-tabs > .tab-nav button, #wizard-tabs > div:first-child button,
    .tab-nav button, .tabs > div:first-child button {
        min-height: 40px !important;
        padding: 0.5rem 0.75rem !important;
        font-size: 0.82rem !important;
    }

    .tab-nav, .tabs > div:first-child {
        -webkit-overflow-scrolling: touch !important;
    }

    .empty-state-box {
        padding: 2.2rem 1rem;
    }

    #hasil-penilaian table,
    .tabel-koreksi {
        display: block;
        overflow-x: auto;
        -webkit-overflow-scrolling: touch;
    }

    .dialogue-header {
        flex-wrap: wrap;
        gap: 0.35rem;
    }

    .compare-header {
        flex-wrap: wrap;
        gap: 0.35rem;
    }
}

/* Custom scrollbars halus ala macOS */
#panel-masukan::-webkit-scrollbar, #panel-hasil::-webkit-scrollbar { width: 6px; }
#panel-masukan::-webkit-scrollbar-track, #panel-hasil::-webkit-scrollbar-track { background: transparent; }
#panel-masukan::-webkit-scrollbar-thumb, #panel-hasil::-webkit-scrollbar-thumb {
    background: rgba(0, 0, 0, 0.16);
    border-radius: 99px;
}
#panel-masukan::-webkit-scrollbar-thumb:hover, #panel-hasil::-webkit-scrollbar-thumb:hover {
    background: rgba(0, 0, 0, 0.28);
}

/* Header Inspector Panel Kiri */
.inspector-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid var(--garis);
    margin-bottom: 0.1rem;
}
.inspector-title {
    font-size: 0.98rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--tinta);
    margin: 0;
}
.model-lock-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-family: var(--f-mono);
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--pinus);
    background: var(--pinus-muda);
    border: 1px solid rgba(0, 113, 227, 0.18);
    padding: 0.22rem 0.6rem;
    border-radius: 99px;
    white-space: nowrap;
}
.model-lock-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--pinus);
}

/* Blok Langkah / Grup Form di Panel Kiri */
.form-section {
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
}
.section-header-row {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.15rem;
}
.step-badge {
    width: 20px;
    height: 20px;
    border-radius: 6px;
    background: var(--pinus-muda);
    color: var(--pinus);
    font-size: 0.72rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.step-title {
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--tinta);
    letter-spacing: -0.01em;
    margin: 0;
}
.step-subtitle {
    font-size: 0.76rem;
    color: var(--redup);
    margin: 0 0 0.2rem 0;
    line-height: 1.4;
}

/* Tipografi Label Form Gradio (Bersih tanpa kotak neon/pill yang merusak layout) */
.block-label, span[data-testid="block-info"], label > span:first-child {
    background: transparent !important;
    color: var(--tinta) !important;
    border: none !important;
    border-radius: 0 !important;
    font-family: var(--f-sans) !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.005em !important;
    padding: 0 !important;
    box-shadow: none !important;
}
.block-info, span.info {
    font-size: 0.74rem !important;
    color: var(--redup) !important;
    font-weight: 400 !important;
    line-height: 1.35 !important;
}

/* Komponen Audio Kompak & Bersih (baik saat kosong maupun saat waveform tampil) */
.gradio-audio {
    padding: 0 !important;
    margin: 0 !important;
    border-radius: var(--radius-md) !important;
}
.gradio-audio .upload-container, .gradio-audio [data-testid="dropzone"] {
    min-height: 76px !important;
    max-height: 92px !important;
    border: 1.5px dashed var(--garis-tegas) !important;
    background: var(--permukaan-2) !important;
    padding: 0.45rem !important;
    border-radius: var(--radius-md) !important;
    transition: all 0.15s ease !important;
}
.gradio-audio .upload-container:hover, .gradio-audio [data-testid="dropzone"]:hover {
    border-color: var(--pinus) !important;
    background: var(--pinus-muda) !important;
}
.gradio-audio [data-testid="dropzone"] p, .gradio-audio .upload-container p {
    color: var(--redup) !important;
    font-size: 0.78rem !important;
}
.gradio-audio [data-testid="dropzone"] svg, .gradio-audio .upload-container svg {
    color: var(--pinus) !important;
    width: 18px !important;
    height: 18px !important;
}
.gradio-audio [data-testid="dropzone"] span,
.gradio-audio .upload-container span,
.gradio-audio [data-testid="dropzone"] button,
.gradio-audio .upload-container button {
    color: var(--pinus) !important;
    font-weight: 600 !important;
}
/* Kompres tinggi waveform saat berkas audio sudah diunggah agar tombol di bawah tetap terlihat */
#panel-masukan .gradio-audio canvas,
#panel-masukan .gradio-audio [data-testid="waveform"] {
    max-height: 54px !important;
}
#panel-masukan .gradio-audio .controls {
    padding: 0.2rem 0.4rem !important;
}

/* Input Textbox & Dropdown */
textarea, input[type="text"] {
    font-family: var(--f-sans) !important;
    font-size: 0.85rem !important;
    line-height: 1.45 !important;
    color: var(--tinta) !important;
    border: 1px solid var(--garis-tegas) !important;
    border-radius: var(--radius-sm) !important;
    background: #ffffff !important;
    padding: 0.45rem 0.7rem !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
}
textarea:focus, input[type="text"]:focus {
    outline: none !important;
    border-color: var(--pinus) !important;
    box-shadow: 0 0 0 3px rgba(0, 113, 227, 0.16) !important;
}

/* Accordion Pengaturan Pembicara (Apple HIG Disclosure) */
.gradio-accordion, [data-testid="accordion"] {
    border: 1px solid var(--garis) !important;
    border-radius: var(--radius-md) !important;
    background: var(--permukaan-2) !important;
    margin: 0.1rem 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
}
.gradio-accordion > .label-wrap, [data-testid="accordion"] > .label-wrap {
    padding: 0.5rem 0.8rem !important;
    background: var(--permukaan-2) !important;
    font-weight: 600 !important;
    font-size: 0.8rem !important;
    color: var(--tinta) !important;
}
.gradio-accordion[open] > .label-wrap, [data-testid="accordion"][open] > .label-wrap {
    border-bottom: 1px solid var(--garis) !important;
    background: rgba(0, 0, 0, 0.02) !important;
}

/* Segmented Stepper Tabs di Panel Kiri (Alur Bertahap Apple HIG) */
#wizard-tabs > .tab-nav, #wizard-tabs > div:first-child {
    display: flex !important;
    background: var(--kertas) !important;
    border: 1px solid var(--garis) !important;
    border-radius: 10px !important;
    padding: 3px !important;
    margin-bottom: 0.85rem !important;
    gap: 4px !important;
}
#wizard-tabs > .tab-nav button, #wizard-tabs > div:first-child button {
    flex: 1 1 0 !important;
    text-align: center !important;
    font-family: var(--f-sans) !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    padding: 0.45rem 0.65rem !important;
    border-radius: 7px !important;
    color: var(--redup) !important;
    background: transparent !important;
    border: none !important;
    transition: all 0.15s ease !important;
}
#wizard-tabs > .tab-nav button.selected, #wizard-tabs > div:first-child button.selected {
    color: var(--pinus) !important;
    background: #ffffff !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08), 0 1px 2px rgba(0, 0, 0, 0.04) !important;
}

/* Kartu Ringkasan Audio Terpilih (Langkah 2) */
#summary-header-row {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    background: var(--pinus-muda) !important;
    border: 1px solid rgba(0, 113, 227, 0.2) !important;
    border-radius: var(--radius-md) !important;
    padding: 0.5rem 0.75rem !important;
    margin-bottom: 0.75rem !important;
    gap: 8px !important;
}
.audio-summary-card {
    display: flex;
    align-items: center;
    gap: 9px;
    min-width: 0;
}
.audio-summary-card .summary-left {
    display: flex;
    align-items: center;
    gap: 9px;
    min-width: 0;
}
.audio-summary-card .summary-icon {
    width: 22px;
    height: 22px;
    border-radius: 50%;
    background: var(--pinus);
    color: #fff;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.72rem;
    font-weight: 700;
    flex-shrink: 0;
}
.audio-summary-card .summary-info {
    display: flex;
    flex-direction: column;
    min-width: 0;
}
.audio-summary-card .summary-title {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--pinus-tua);
    letter-spacing: -0.005em;
}
.audio-summary-card .summary-name {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--tinta);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 185px;
}
#tombol-ubah-audio {
    background: #ffffff !important;
    border: 1px solid rgba(0, 113, 227, 0.28) !important;
    color: var(--pinus) !important;
    font-family: var(--f-sans) !important;
    font-size: 0.75rem !important;
    padding: 0.3rem 0.65rem !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    flex-shrink: 0;
    cursor: pointer !important;
}
#tombol-ubah-audio:hover {
    background: rgba(0, 113, 227, 0.12) !important;
}

/* Panel Tombol Aksi Bertahap */
#box-opsi-step1, #box-opsi-alur {
    display: flex !important;
    flex-direction: column !important;
    gap: 0.5rem !important;
    background: var(--permukaan-2) !important;
    border: 1px solid var(--garis) !important;
    border-radius: var(--radius-md) !important;
    padding: 0.8rem !important;
    margin-top: 0.55rem !important;
}
#baris-aksi-sekunder {
    display: flex !important;
    gap: 0.45rem !important;
    width: 100% !important;
}
#tombol-step-1, #tombol-step-2-left {
    background: var(--pinus) !important;
    color: #ffffff !important;
    font-family: var(--f-sans) !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    min-height: 42px !important;
    padding: 0.6rem 1rem !important;
    border-radius: var(--radius-sm) !important;
    border: 1px solid var(--pinus) !important;
    box-shadow: 0 2px 6px rgba(0, 113, 227, 0.24) !important;
    cursor: pointer !important;
    transition: all 0.15s ease !important;
    width: 100% !important;
}
#tombol-step-1:hover, #tombol-step-2-left:hover {
    background: var(--pinus-tua) !important;
    border-color: var(--pinus-tua) !important;
    box-shadow: 0 4px 10px rgba(0, 113, 227, 0.32) !important;
}
#tombol-lanjut {
    background: #ffffff !important;
    color: var(--pinus) !important;
    font-family: var(--f-sans) !important;
    font-weight: 600 !important;
    font-size: 0.8rem !important;
    min-height: 36px !important;
    padding: 0.45rem 0.8rem !important;
    border-radius: var(--radius-sm) !important;
    border: 1px solid rgba(0, 113, 227, 0.26) !important;
    cursor: pointer !important;
    transition: all 0.15s ease !important;
    width: 100% !important;
}
#tombol-lanjut:hover {
    background: var(--pinus-muda) !important;
}
#tombol-instan, #tombol-step-1-ulang {
    background: #ffffff !important;
    color: var(--redup-tua) !important;
    font-family: var(--f-sans) !important;
    font-weight: 500 !important;
    font-size: 0.78rem !important;
    min-height: 36px !important;
    padding: 0.45rem 0.7rem !important;
    border-radius: var(--radius-sm) !important;
    border: 1px solid var(--garis-tegas) !important;
    cursor: pointer !important;
    transition: all 0.15s ease !important;
    flex: 1 1 50% !important;
}
#tombol-instan:hover, #tombol-step-1-ulang:hover {
    background: rgba(0, 0, 0, 0.04) !important;
    color: var(--tinta) !important;
}

/* Tombol Aksi di Editor Kanan */
#tombol-step-2-editor {
    background: var(--pinus) !important;
    color: #ffffff !important;
    font-family: var(--f-sans) !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    min-height: 36px !important;
    padding: 0.45rem 0.95rem !important;
    border-radius: var(--radius-sm) !important;
    border: 1px solid var(--pinus) !important;
    box-shadow: 0 1px 2px rgba(0, 113, 227, 0.2) !important;
    cursor: pointer !important;
    transition: all 0.15s ease !important;
}
#tombol-step-2-editor:hover {
    background: var(--pinus-tua) !important;
    border-color: var(--pinus-tua) !important;
}
#tombol-refresh-preview {
    background: #ffffff !important;
    border: 1px solid var(--garis-tegas) !important;
    color: var(--tinta) !important;
    font-family: var(--f-sans) !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    min-height: 36px !important;
    border-radius: var(--radius-sm) !important;
    padding: 0.45rem 0.85rem !important;
    cursor: pointer !important;
    transition: all 0.15s ease !important;
}
#tombol-refresh-preview:hover {
    background: rgba(0, 0, 0, 0.04) !important;
}

/* Navigasi Tab Panel Kanan: Segmented Control macOS */
.tab-nav, .tabs > div:first-child {
    display: flex !important;
    flex-wrap: nowrap !important;
    overflow-x: auto !important;
    gap: 4px !important;
    background: var(--kertas) !important;
    border: 1px solid var(--garis) !important;
    border-radius: 10px !important;
    padding: 3px !important;
    margin-bottom: 1rem !important;
    scrollbar-width: none !important;
    -ms-overflow-style: none !important;
}
.tab-nav::-webkit-scrollbar, .tabs > div:first-child::-webkit-scrollbar {
    display: none !important;
}
.tab-nav button, .tabs > div:first-child button {
    flex: 1 1 auto !important;
    white-space: nowrap !important;
    padding: 0.44rem 0.75rem !important;
    font-family: var(--f-sans) !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    border-radius: 7px !important;
    color: var(--redup) !important;
    background: transparent !important;
    border: none !important;
    transition: all 0.15s ease !important;
}
.tab-nav button:hover, .tabs > div:first-child button:hover {
    color: var(--tinta) !important;
}
.tab-nav button.selected, .tabs > div:first-child button.selected {
    color: var(--tinta) !important;
    font-weight: 600 !important;
    background: #ffffff !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08), 0 1px 2px rgba(0, 0, 0, 0.04) !important;
}

/* Hilangkan tombol dropdown tiga titik bawaan Gradio */
.tab-nav + button, .tab-nav [aria-label="More tabs"], .tab-dropdown, [data-testid="overflow-menu"], button[aria-label="More tabs"] {
    display: none !important;
    visibility: hidden !important;
    width: 0 !important;
    height: 0 !important;
    pointer-events: none !important;
}

/* Callout Catatan */
.callout-card {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    background: var(--amber-muda);
    border: 1px solid rgba(201, 81, 0, 0.22);
    border-radius: var(--radius-sm);
    padding: 0.7rem 0.9rem;
    margin: 0.4rem 0 0;
    font-size: 0.8rem;
    line-height: 1.45;
    color: var(--tinta);
}
.callout-icon {
    color: var(--amber);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 1px;
}
.callout-body { flex: 1; }

/* Empty States (Apple HIG Clean Card) */
.empty-state-box {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 3.6rem 1.5rem;
    text-align: center;
    color: var(--redup);
    background: var(--permukaan-2);
    border: 1px solid var(--garis);
    border-radius: var(--radius-md);
    margin: 0.25rem 0;
}
.empty-state-icon {
    width: 44px;
    height: 44px;
    border-radius: 11px;
    background: var(--pinus-muda);
    color: var(--pinus);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 0.85rem;
}
.empty-state-icon svg {
    display: block;
}
.empty-state-title {
    font-family: var(--f-sans);
    font-weight: 600;
    font-size: 1.02rem;
    letter-spacing: -0.015em;
    color: var(--tinta);
    margin: 0 0 0.35rem 0;
}
.empty-state-desc {
    font-size: 0.85rem;
    max-width: 390px;
    line-height: 1.55;
    margin: 0;
    color: var(--redup);
}

/* Hasil Penilaian Rubrik */
#hasil-penilaian h2 {
    font-family: var(--f-sans) !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
    color: var(--pinus) !important;
    font-size: 1.25rem !important;
    margin: 0 0 0.8rem !important;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--garis);
}
#hasil-penilaian h3 {
    font-family: var(--f-sans) !important;
    font-weight: 600 !important;
    letter-spacing: -0.015em !important;
    font-size: 0.98rem !important;
    color: var(--tinta) !important;
    margin: 1.15rem 0 0.45rem !important;
}
#hasil-penilaian table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    margin: 0.65rem 0 1rem;
    font-size: 0.86rem;
    background: var(--kartu);
    border-radius: var(--radius-md);
    overflow: hidden;
    border: 1px solid var(--garis);
}
#hasil-penilaian th {
    background: var(--permukaan-2);
    color: var(--redup);
    font-family: var(--f-sans);
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.6rem 0.85rem !important;
    border-bottom: 1px solid var(--garis);
    text-align: left;
}
#hasil-penilaian td {
    padding: 0.65rem 0.85rem !important;
    border-bottom: 1px solid var(--garis);
    color: var(--tinta);
}
#hasil-penilaian tr:last-child td { border-bottom: none; }
#hasil-penilaian blockquote {
    border-left: 3px solid var(--pinus);
    background: var(--pinus-muda);
    margin: 0.85rem 0;
    padding: 0.65rem 0.9rem;
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    font-size: 0.84rem;
}

/* Kartu Dialog Pembicara */
.dialogue-list {
    display: flex;
    flex-direction: column;
    gap: 0.75rem;
    padding: 0.2rem 0;
}
.dialogue-card {
    background: var(--permukaan-2);
    border: 1px solid var(--garis);
    border-radius: var(--radius-md);
    padding: 0.8rem 1rem;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
.dialogue-card:hover {
    border-color: var(--garis-tegas);
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.03);
}
.dialogue-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.35rem;
}
.speaker-badge {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.18rem 0.6rem;
    border-radius: 99px;
    display: inline-flex;
    align-items: center;
    gap: 6px;
}
.speaker-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: currentColor;
}
.badge-spk-1 { background: rgba(239, 68, 68, 0.12); color: #b91c1c; border: 1px solid rgba(220, 38, 38, 0.35); }
.badge-spk-2 { background: rgba(59, 130, 246, 0.12); color: #1d4ed8; border: 1px solid rgba(37, 99, 235, 0.35); }
.badge-spk-3 { background: rgba(234, 179, 8, 0.18); color: #a16207; border: 1px solid rgba(202, 138, 4, 0.45); }
.badge-spk-4 { background: rgba(34, 197, 94, 0.12); color: #15803d; border: 1px solid rgba(22, 163, 74, 0.35); }
.badge-spk-5 { background: rgba(168, 85, 247, 0.12); color: #7e22ce; border: 1px solid rgba(147, 51, 234, 0.35); }

.spk-card-1 { border: 1px solid rgba(220, 38, 38, 0.24); border-left: 4px solid #ef4444; background: rgba(239, 68, 68, 0.035); }
.spk-card-2 { border: 1px solid rgba(37, 99, 235, 0.24); border-left: 4px solid #3b82f6; background: rgba(59, 130, 246, 0.035); }
.spk-card-3 { border: 1px solid rgba(202, 138, 4, 0.28); border-left: 4px solid #f59e0b; background: rgba(234, 179, 8, 0.05); }
.spk-card-4 { border: 1px solid rgba(22, 163, 74, 0.24); border-left: 4px solid #22c55e; background: rgba(34, 197, 94, 0.035); }
.spk-card-5 { border: 1px solid rgba(147, 51, 234, 0.24); border-left: 4px solid #a855f7; background: rgba(168, 85, 247, 0.035); }

.dialogue-time {
    font-family: var(--f-mono);
    font-size: 0.74rem;
    color: var(--redup);
    background: rgba(0, 0, 0, 0.04);
    padding: 0.15rem 0.5rem;
    border-radius: 5px;
    font-variant-numeric: tabular-nums;
}
.dialogue-text {
    color: var(--tinta);
    font-size: 0.88rem;
    line-height: 1.55;
    margin: 0;
}

/* Koreksi Fonetik */
.nlp-container {
    display: flex;
    flex-direction: column;
    gap: 0.9rem;
    padding: 0.2rem 0;
}
.nlp-summary-card {
    background: var(--permukaan-2);
    border: 1px solid var(--garis);
    border-radius: var(--radius-md);
    padding: 0.85rem 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
}
.nlp-badge-group {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    align-items: center;
}
.status-badge {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.22rem 0.65rem;
    border-radius: 99px;
    display: inline-flex;
    align-items: center;
    gap: 5px;
}
.status-badge-ok { background: var(--hijau-ok-bg); color: var(--hijau-ok); }
.status-badge-neutral { background: var(--pinus-muda); color: var(--pinus); }
.status-badge-target { background: var(--amber-muda); color: var(--amber); }
.nlp-meta-info { font-size: 0.8rem; color: var(--redup); }

.koreksi-section { margin-top: 0.1rem; }
.section-subjudul {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--tinta);
    margin-bottom: 0.4rem;
}
.tabel-koreksi {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    border: 1px solid var(--garis);
    border-radius: var(--radius-sm);
    overflow: hidden;
    font-size: 0.84rem;
    background: var(--kartu);
}
.tabel-koreksi th {
    background: var(--permukaan-2);
    color: var(--redup);
    font-family: var(--f-sans);
    font-size: 0.73rem;
    font-weight: 600;
    padding: 0.5rem 0.75rem;
    text-align: left;
    border-bottom: 1px solid var(--garis);
}
.tabel-koreksi td {
    padding: 0.5rem 0.75rem;
    border-bottom: 1px solid var(--garis);
}
.tabel-koreksi tr:last-child td { border-bottom: none; }
.badge-kata-asli {
    background: var(--merah-bg);
    color: var(--merah);
    padding: 0.16rem 0.45rem;
    border-radius: 5px;
    font-family: var(--f-mono);
    font-size: 0.78rem;
}
.badge-kata-koreksi {
    background: var(--hijau-ok-bg);
    color: var(--hijau-ok);
    font-weight: 600;
    padding: 0.16rem 0.45rem;
    border-radius: 5px;
    font-family: var(--f-mono);
    font-size: 0.78rem;
}
.koreksi-info-box {
    display: flex;
    align-items: center;
    gap: 8px;
    background: var(--pinus-muda);
    color: var(--pinus-tua);
    padding: 0.7rem 0.9rem;
    border-radius: var(--radius-sm);
    font-size: 0.82rem;
    line-height: 1.5;
}
.koreksi-info-box .info-icon {
    display: inline-flex;
    align-items: center;
    flex-shrink: 0;
}

.nlp-compare-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.85rem;
}
@media (max-width: 900px) {
    .nlp-compare-grid { grid-template-columns: 1fr; }
}
.compare-card {
    background: var(--permukaan-2);
    border: 1px solid var(--garis);
    border-radius: var(--radius-md);
    padding: 0.8rem 0.95rem;
    display: flex;
    flex-direction: column;
}
.highlight-card {
    border-color: rgba(0, 113, 227, 0.28);
    background: rgba(0, 113, 227, 0.03);
}
.compare-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.45rem;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid var(--garis);
}
.compare-title {
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--tinta);
}
.compare-tag {
    font-size: 0.73rem;
    background: rgba(0, 0, 0, 0.05);
    color: var(--redup);
    padding: 0.14rem 0.5rem;
    border-radius: 5px;
    font-family: var(--f-mono);
}
.tag-ready {
    background: var(--hijau-ok-bg);
    color: var(--hijau-ok);
    font-weight: 600;
}
.compare-body {
    font-size: 0.86rem;
    line-height: 1.55;
    color: var(--tinta);
    white-space: pre-wrap;
}

/* Transkrip Lengkap */
.transcript-meta-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    margin-bottom: 0.9rem;
    padding-bottom: 0.7rem;
    border-bottom: 1px solid var(--garis);
}
.meta-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.74rem;
    background: var(--permukaan-2);
    border: 1px solid var(--garis);
    color: var(--tinta);
    padding: 0.24rem 0.65rem;
    border-radius: 6px;
    font-family: var(--f-mono);
}
.meta-pill svg {
    color: var(--redup);
    flex-shrink: 0;
}

/* Editor Segmen & Kontrol Alur 2-Tahap */
.editor-info-banner {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    background: var(--pinus-muda);
    border: 1px solid rgba(0, 113, 227, 0.2);
    border-radius: var(--radius-sm);
    padding: 0.75rem 0.95rem;
    margin-bottom: 0.65rem;
    font-size: 0.82rem;
    color: var(--tinta);
    line-height: 1.45;
}
.editor-banner-icon {
    width: 20px;
    height: 20px;
    border-radius: 50%;
    background: var(--pinus);
    color: #fff;
    font-size: 0.72rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 2px;
}
.editor-banner-content strong {
    display: block;
    color: var(--tinta);
    margin-bottom: 0.15rem;
    font-size: 0.84rem;
}
.editor-banner-content span {
    color: var(--redup-tua);
}
#editor-toolbar-row {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 8px !important;
    margin: 0.35rem 0 0.5rem 0 !important;
}
#audio-review-player {
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    overflow: hidden !important;
    opacity: 0 !important;
    pointer-events: none !important;
    margin: 0 !important;
    padding: 0 !important;
    border: 0 !important;
}
#tabel-editor-segmen {
    margin-top: 0.25rem !important;
    border-radius: var(--radius-md) !important;
    overflow: visible !important;
    border: none !important;
    background: transparent !important;
}

footer { display: none !important; }
"""


EDITOR_SEGMEN_CSS = r"""
.spektra-gr-editor-root {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Segoe UI', Roboto, sans-serif;
    color: #1d1d1f;
}
.sp-wave-card {
    background: #f8f8fa;
    border: 1px solid rgba(0, 0, 0, 0.08);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.75rem;
}
.sp-wave-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.55rem;
}
.sp-legend {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
}
.sp-legend-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.34rem;
    padding: 0.18rem 0.58rem;
    border-radius: 99px;
    font-size: 0.72rem;
    font-weight: 600;
    border: 1px solid transparent;
}
.sp-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}
.sp-time-readout {
    font-family: 'SF Mono', ui-monospace, Consolas, monospace;
    font-size: 0.75rem;
    color: #48484a;
    background: #ffffff;
    border: 1px solid rgba(0, 0, 0, 0.09);
    padding: 0.18rem 0.5rem;
    border-radius: 6px;
    font-variant-numeric: tabular-nums;
}
.sp-canvas-wrap {
    position: relative;
    width: 100%;
    background: #ffffff;
    border: 1px solid rgba(0, 0, 0, 0.09);
    border-radius: 8px;
    padding: 0.4rem 0.45rem 0.3rem;
    cursor: pointer;
    user-select: none;
    box-sizing: border-box;
}
.sp-canvas {
    display: block;
    width: 100%;
    height: 82px;
}
.sp-tooltip {
    position: absolute;
    top: 5px;
    left: 0;
    transform: translateX(-50%);
    background: rgba(29, 29, 31, 0.92);
    color: #ffffff;
    font-size: 0.7rem;
    font-family: 'SF Mono', ui-monospace, Consolas, monospace;
    padding: 0.18rem 0.46rem;
    border-radius: 5px;
    pointer-events: none;
    white-space: nowrap;
    opacity: 0;
    transition: opacity 0.1s ease;
    z-index: 6;
}
.sp-audio-bar {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    margin-top: 0.55rem;
    flex-wrap: wrap;
}
.sp-audio-el {
    width: 100%;
    height: 36px;
    margin-top: 0.4rem;
}
.sp-btn-play-main {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.34rem 0.78rem;
    border-radius: 7px;
    border: 1px solid #0071e3;
    background: #0071e3;
    color: #ffffff;
    font-size: 0.76rem;
    font-weight: 600;
    cursor: pointer;
}
.sp-btn-play-main:hover {
    background: #0058b0;
}
.sp-active-info {
    font-size: 0.76rem;
    color: #48484a;
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
}
.sp-toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin: 0.45rem 0 0.55rem;
}
.sp-toolbar-grp {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
}
.sp-btn {
    display: inline-flex;
    align-items: center;
    gap: 0.28rem;
    padding: 0.34rem 0.72rem;
    border-radius: 7px;
    border: 1px solid rgba(0, 0, 0, 0.15);
    background: #ffffff;
    color: #1d1d1f;
    font-size: 0.76rem;
    font-weight: 600;
    cursor: pointer;
    transition: background-color 0.14s ease, border-color 0.14s ease;
}
.sp-btn:hover:not(:disabled) {
    background: rgba(0, 0, 0, 0.045);
}
.sp-btn:disabled {
    opacity: 0.55;
    cursor: not-allowed;
}
.sp-status {
    font-size: 0.75rem;
    padding: 0.25rem 0.6rem;
    border-radius: 6px;
    display: none;
}
.sp-status.info { display: inline-flex; background: rgba(0, 113, 227, 0.09); color: #0058b0; }
.sp-status.ok   { display: inline-flex; background: rgba(52, 199, 89, 0.13); color: #1d7d35; }
.sp-status.err  { display: inline-flex; background: rgba(255, 59, 48, 0.11); color: #c9261d; }

.sp-table-scroll {
    max-height: 410px;
    overflow-y: auto;
    border: 1px solid rgba(0, 0, 0, 0.12);
    border-radius: 10px;
    background: #ffffff;
}
.sp-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 0.8rem;
}
.sp-table thead th {
    position: sticky;
    top: 0;
    z-index: 3;
    background: #f8f8fa;
    color: #48484a;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.5rem 0.5rem;
    text-align: left;
    border-bottom: 1px solid rgba(0, 0, 0, 0.09);
}
.sp-table tbody td {
    padding: 0.45rem 0.48rem;
    border-bottom: 1px solid rgba(0, 0, 0, 0.07);
    vertical-align: middle;
}
.sp-table tbody tr:last-child td {
    border-bottom: none;
}
.sp-row {
    transition: background-color 0.14s ease;
}
.sp-row td:first-child {
    border-left: 4px solid var(--spk-accent, #94a3b8);
}
.sp-row.sp-row-active {
    background: var(--spk-bg, rgba(0, 113, 227, 0.09)) !important;
}
.sp-play-btn {
    width: 28px;
    height: 28px;
    border-radius: 50%;
    border: 1px solid rgba(0, 0, 0, 0.15);
    background: #ffffff;
    color: #636366;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    padding: 0;
    font-size: 0.72rem;
    transition: all 0.14s ease;
}
.sp-play-btn:hover {
    border-color: var(--spk-accent, #0071e3);
    color: var(--spk-accent, #0071e3);
    transform: scale(1.06);
}
.sp-row-active .sp-play-btn {
    background: var(--spk-accent, #0071e3);
    border-color: var(--spk-accent, #0071e3);
    color: #ffffff;
    box-shadow: 0 0 0 3px var(--spk-bg, rgba(0, 113, 227, 0.2));
    animation: spPulse 1.3s ease-in-out infinite;
}
@keyframes spPulse {
    0%, 100% { transform: scale(1); }
    50% { transform: scale(1.09); }
}
.sp-time-wrap {
    display: inline-flex;
    align-items: center;
    gap: 0.22rem;
    white-space: nowrap;
}
.sp-time-in {
    width: 58px;
    font-family: 'SF Mono', ui-monospace, Consolas, monospace;
    font-size: 0.75rem;
    padding: 0.26rem 0.34rem;
    border: 1px solid rgba(0, 0, 0, 0.15);
    border-radius: 6px;
    background: #ffffff;
    color: #1d1d1f;
    text-align: right;
    box-sizing: border-box;
}
.sp-time-in:focus {
    outline: none;
    border-color: var(--spk-accent, #0071e3);
    box-shadow: 0 0 0 2px rgba(0, 113, 227, 0.16);
}
.sp-spk-wrap {
    display: flex;
    align-items: center;
    gap: 0.34rem;
}
.sp-spk-sel {
    width: 100%;
    min-width: 112px;
    padding: 0.26rem 0.42rem;
    font-size: 0.76rem;
    font-weight: 600;
    border-radius: 7px;
    border: 1px solid var(--spk-border, rgba(0, 0, 0, 0.15));
    background: var(--spk-bg, #ffffff);
    color: var(--spk-text, #1d1d1f);
    cursor: pointer;
}
.sp-spk-sel:focus {
    outline: none;
    box-shadow: 0 0 0 2px rgba(0, 113, 227, 0.16);
}
.sp-text-in {
    width: 100%;
    min-width: 160px;
    padding: 0.32rem 0.5rem;
    font-size: 0.8rem;
    line-height: 1.4;
    border: 1px solid rgba(0, 0, 0, 0.14);
    border-radius: 7px;
    background: #ffffff;
    color: #1d1d1f;
    box-sizing: border-box;
}
.sp-text-in:focus {
    outline: none;
    border-color: var(--spk-accent, #0071e3);
    box-shadow: 0 0 0 2px rgba(0, 113, 227, 0.16);
}
.sp-acts {
    display: inline-flex;
    align-items: center;
    gap: 0.24rem;
    white-space: nowrap;
}
.sp-act-btn {
    padding: 0.25rem 0.46rem;
    border-radius: 6px;
    font-size: 0.71rem;
    font-weight: 600;
    border: 1px solid rgba(0, 0, 0, 0.14);
    background: #ffffff;
    color: #1d1d1f;
    cursor: pointer;
    transition: all 0.14s ease;
}
.sp-act-btn:disabled {
    opacity: 0.55;
    cursor: not-allowed;
}
.sp-act-deteksi {
    color: #0058b0;
    border-color: rgba(0, 113, 227, 0.32);
    background: rgba(0, 113, 227, 0.08);
}
.sp-act-deteksi:hover:not(:disabled) {
    background: #0071e3;
    border-color: #0071e3;
    color: #ffffff;
}
.sp-act-split {
    color: #c95100;
    border-color: rgba(201, 81, 0, 0.32);
    background: rgba(245, 99, 0, 0.09);
}
.sp-act-split:hover:not(:disabled) {
    background: #c95100;
    border-color: #c95100;
    color: #ffffff;
}
.sp-act-del {
    color: #c9261d;
    border-color: rgba(201, 38, 29, 0.24);
    background: transparent;
}
.sp-act-del:hover:not(:disabled) {
    background: #c9261d;
    border-color: #c9261d;
    color: #ffffff;
}

@media (prefers-reduced-motion: reduce) {
    .sp-row-active .sp-play-btn {
        animation: none;
    }
}

@media (max-width: 768px) {
    .sp-wave-card {
        padding: 0.75rem 0.8rem;
    }
    .sp-canvas-wrap {
        touch-action: pan-y;
    }
    .sp-btn-play-main {
        min-height: 42px;
        padding: 0.45rem 0.9rem;
        font-size: 0.84rem;
    }
    .sp-toolbar {
        flex-direction: column;
        align-items: stretch;
    }
    .sp-toolbar-grp {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.45rem;
    }
    .sp-btn {
        justify-content: center;
        min-height: 42px;
        font-size: 0.82rem;
        padding: 0.45rem 0.7rem;
    }
    .sp-table-scroll {
        max-height: none;
        overflow: visible;
        border: none;
        background: transparent;
    }
    .sp-table thead {
        display: none;
    }
    .sp-table tbody {
        display: flex;
        flex-direction: column;
        gap: 0.7rem;
    }
    .sp-table tr.sp-row {
        display: grid;
        grid-template-columns: 42px minmax(0, 1fr);
        gap: 0.5rem 0.55rem;
        align-items: center;
        background: #f8f8fa;
        border: 1px solid rgba(0, 0, 0, 0.09);
        border-left: 4px solid var(--spk-accent, #94a3b8);
        border-radius: 12px;
        padding: 0.75rem 0.8rem;
    }
    .sp-table tr.sp-row td {
        border: none;
        padding: 0;
    }
    .sp-table tr.sp-row td:first-child {
        border-left: none;
        grid-column: 1;
        grid-row: 1;
        text-align: left !important;
    }
    .sp-table tr.sp-row td:nth-child(3) {
        grid-column: 2;
        grid-row: 1;
    }
    .sp-table tr.sp-row td:nth-child(2) {
        grid-column: 1 / -1;
        grid-row: 2;
    }
    .sp-table tr.sp-row td:nth-child(4) {
        grid-column: 1 / -1;
        grid-row: 3;
    }
    .sp-table tr.sp-row td:nth-child(5) {
        grid-column: 1 / -1;
        grid-row: 4;
    }
    .sp-play-btn {
        width: 40px;
        height: 40px;
        font-size: 0.84rem;
    }
    .sp-spk-sel {
        min-height: 40px;
        font-size: 0.9rem;
        padding: 0.4rem 0.55rem;
    }
    .sp-time-wrap {
        display: flex;
        width: 100%;
        gap: 0.4rem;
    }
    .sp-time-in {
        flex: 1 1 0;
        width: auto;
        min-height: 40px;
        font-size: 16px;
        text-align: center;
    }
    .sp-text-in {
        min-width: 0;
        min-height: 44px;
        font-size: 16px;
        padding: 0.5rem 0.65rem;
    }
    .sp-acts {
        display: grid;
        grid-template-columns: 1fr 1fr 44px;
        gap: 0.45rem;
        width: 100%;
    }
    .sp-act-btn {
        min-height: 40px;
        font-size: 0.82rem;
        padding: 0.4rem 0.5rem;
        text-align: center;
    }
}
"""


EDITOR_SEGMEN_JS = r"""
const PALETTE = __PALETTE_JSON__;
const OPSI_STANDAR = ["Pembicara 1", "Pembicara 2", "Pembicara 3", "Pembicara 4", "Pembicara 5", "Guru", "Siswa"];

const root = element.querySelector('.spektra-gr-editor-root');
if (!root) return;

root.innerHTML = `
  <div class="sp-wave-card">
    <div class="sp-wave-header">
      <div class="sp-legend" data-el="legend"></div>
      <span class="sp-time-readout" data-el="time-readout">00:00.0 / 00:00.0</span>
    </div>
    <div class="sp-canvas-wrap" data-el="canvas-wrap" title="Klik pada gelombang suara berwarna untuk melompat ke detik tertentu">
      <canvas class="sp-canvas" data-el="canvas"></canvas>
      <div class="sp-tooltip" data-el="tooltip"></div>
    </div>
    <div class="sp-audio-bar">
      <button type="button" class="sp-btn-play-main" data-el="btn-play-main">
        <span data-el="play-main-icon">&#9654;</span>
        <span data-el="play-main-lbl">Putar Audio</span>
      </button>
      <span class="sp-active-info" data-el="active-info">Siap memutar rekaman</span>
    </div>
    <audio class="sp-audio-el" data-el="audio" controls preload="metadata"></audio>
  </div>
  <div class="sp-toolbar">
    <div class="sp-toolbar-grp">
      <button type="button" class="sp-btn" data-el="btn-add">+ Tambah Segmen</button>
      <button type="button" class="sp-btn" data-el="btn-sort">Urutkan Waktu</button>
    </div>
    <span class="sp-status" data-el="status"></span>
  </div>
  <div class="sp-table-scroll">
    <table class="sp-table">
      <thead>
        <tr>
          <th style="width:42px;text-align:center" title="Indikator pemutaran audio aktif">&#9654;</th>
          <th style="width:142px">Waktu (dtk)</th>
          <th style="width:148px">Pembicara</th>
          <th>Teks Transkripsi</th>
          <th style="width:168px">Aksi</th>
        </tr>
      </thead>
      <tbody data-el="tbody"></tbody>
    </table>
  </div>
`;

const q = (name) => root.querySelector(`[data-el="${name}"]`);
const legendEl = q('legend');
const timeReadoutEl = q('time-readout');
const canvasWrap = q('canvas-wrap');
const canvas = q('canvas');
const tooltipEl = q('tooltip');
const btnPlayMain = q('btn-play-main');
const playMainIcon = q('play-main-icon');
const playMainLbl = q('play-main-lbl');
const activeInfoEl = q('active-info');
const audioEl = q('audio');
const btnAdd = q('btn-add');
const btnSort = q('btn-sort');
const statusEl = q('status');
const tbody = q('tbody');

let state = {
  session_id: "",
  audio_token: "",
  audio_url_path: "",
  duration: 0,
  peaks: [],
  segments: [],
};
let lastSessionId = null;
let activeRowIdx = -1;
let rafId = null;
let suppressWatch = false;
let audioRetryCount = 0;

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showStatus(msg, kind) {
  statusEl.textContent = msg;
  statusEl.className = "sp-status " + (kind || "info");
  if (kind === "ok") {
    clearTimeout(showStatus._t);
    showStatus._t = setTimeout(() => { statusEl.className = "sp-status"; }, 4000);
  }
}

function formatTime(sec) {
  sec = Math.max(0, Number(sec) || 0);
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${String(m).padStart(2, "0")}:${s}`;
}

function getAllLabels() {
  const labels = [];
  for (const s of state.segments) {
    const l = String(s.pembicara || "").trim();
    if (l && !labels.includes(l)) labels.push(l);
  }
  return labels;
}

function speakerColorIndex(label) {
  const s = String(label || "").trim();
  const m = s.match(/\d+/);
  if (m) {
    const num = parseInt(m[0], 10);
    if (num > 0) return (num - 1) % PALETTE.length;
  }
  const labels = getAllLabels();
  const idx = labels.indexOf(s);
  return (idx >= 0 ? idx : 0) % PALETTE.length;
}

function speakerColor(label) {
  return PALETTE[speakerColorIndex(label)] || PALETTE[0];
}

function nextSuggestedSpeaker(cur) {
  const m = String(cur || "").match(/\d+/);
  if (m) {
    const nextNum = (parseInt(m[0], 10) % 5) + 1;
    return `Pembicara ${nextNum}`;
  }
  return cur === "Pembicara 1" ? "Pembicara 2" : "Pembicara 1";
}

function getEffectiveDuration() {
  let maxEnd = Number(state.duration) || 0;
  if (audioEl && isFinite(audioEl.duration) && audioEl.duration > 0) {
    maxEnd = Math.max(maxEnd, audioEl.duration);
  }
  for (const s of state.segments) {
    const e = Number(s.selesai) || 0;
    if (e > maxEnd) maxEnd = e;
  }
  return maxEnd > 0 ? maxEnd : 1;
}

function findSegmentAtTime(t) {
  for (let i = 0; i < state.segments.length; i++) {
    const s = state.segments[i];
    const st = Number(s.mulai) || 0;
    const en = Number(s.selesai) || 0;
    if (t >= st && t < en) return i;
  }
  for (let i = state.segments.length - 1; i >= 0; i--) {
    const s = state.segments[i];
    const st = Number(s.mulai) || 0;
    const en = Number(s.selesai) || 0;
    if (en > st && Math.abs(t - en) <= 0.08) return i;
  }
  return -1;
}

function syncToGradio() {
  suppressWatch = true;
  try {
    props.value = JSON.stringify(state);
  } finally {
    setTimeout(() => { suppressWatch = false; }, 0);
  }
}

function resolveAudioUrl(urlPath) {
  const bridgeAudio = document.querySelector('#audio-review-player audio');
  if (bridgeAudio && bridgeAudio.src && !bridgeAudio.src.endsWith('/')) {
    return bridgeAudio.src;
  }
  if (!urlPath) return "";
  const basePath = window.location.pathname.replace(/\/+$/, '');
  const normalized = String(urlPath).replace(/\\/g, '/');
  return `${basePath}/gradio_api/file=${encodeURI(normalized)}`;
}

function renderLegend() {
  const labels = getAllLabels();
  const display = labels.length ? labels : ["Pembicara 1", "Pembicara 2"];
  legendEl.innerHTML = display.map(lbl => {
    const c = speakerColor(lbl);
    return `<span class="sp-legend-pill" style="background:${c.bg};color:${c.text};border-color:${c.border}">
      <span class="sp-dot" style="background:${c.bar}"></span>${escapeHtml(lbl)}
    </span>`;
  }).join("");
}

function drawWaveform() {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.floor(rect.width);
  const h = Math.floor(rect.height);
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  const totalDur = getEffectiveDuration();
  const curTime = audioEl ? (audioEl.currentTime || 0) : 0;

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const stripH = 15;
  const waveH = h - stripH - 6;

  // Latar lembut segmen pembicara
  for (const s of state.segments) {
    const st = Math.max(0, Number(s.mulai) || 0);
    const en = Math.min(totalDur, Number(s.selesai) || 0);
    if (en <= st) continue;
    const x0 = (st / totalDur) * w;
    const x1 = (en / totalDur) * w;
    const col = speakerColor(s.pembicara);
    ctx.fillStyle = col.bg;
    ctx.fillRect(x0, 0, Math.max(1, x1 - x0), waveH);
  }

  // Batang gelombang audio berwarna per pembicara
  const peaks = Array.isArray(state.peaks) ? state.peaks : [];
  const numBars = peaks.length > 0 ? peaks.length : 180;
  const barSlot = w / numBars;
  const barW = Math.max(1.2, barSlot * 0.68);

  for (let i = 0; i < numBars; i++) {
    const frac = (i + 0.5) / numBars;
    const barTime = frac * totalDur;
    const segIdx = findSegmentAtTime(barTime);
    const peak = peaks.length > 0
      ? peaks[i]
      : (0.2 + 0.52 * Math.abs(Math.sin(i * 0.37) * Math.cos(i * 0.13)));
    const barH = Math.max(3, peak * (waveH - 8));
    const x = i * barSlot + (barSlot - barW) / 2;
    const y = (waveH - barH) / 2;

    if (segIdx >= 0) {
      const col = speakerColor(state.segments[segIdx].pembicara);
      ctx.fillStyle = barTime <= curTime ? col.accent : col.bar;
      ctx.globalAlpha = barTime <= curTime ? 1.0 : 0.72;
    } else {
      ctx.fillStyle = barTime <= curTime ? "#64748b" : "#cbd5e1";
      ctx.globalAlpha = 0.85;
    }
    ctx.beginPath();
    if (ctx.roundRect) {
      ctx.roundRect(x, y, barW, barH, 1.5);
    } else {
      ctx.rect(x, y, barW, barH);
    }
    ctx.fill();
  }
  ctx.globalAlpha = 1.0;

  // Strip warna batas pergantian pembicara di bawah waveform
  const stripY = waveH + 5;
  ctx.fillStyle = "#f1f5f9";
  ctx.fillRect(0, stripY, w, stripH);

  for (const s of state.segments) {
    const st = Math.max(0, Number(s.mulai) || 0);
    const en = Math.min(totalDur, Number(s.selesai) || 0);
    if (en <= st) continue;
    const x0 = (st / totalDur) * w;
    const x1 = (en / totalDur) * w;
    const segW = Math.max(2, x1 - x0);
    const col = speakerColor(s.pembicara);
    ctx.fillStyle = col.bar;
    ctx.fillRect(x0, stripY, segW, stripH);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(x0, stripY, 1, stripH);
    if (segW > 46) {
      ctx.fillStyle = "#ffffff";
      ctx.font = "600 9.5px Inter, system-ui, sans-serif";
      ctx.textBaseline = "middle";
      const lblShort = String(s.pembicara || "").replace("Pembicara ", "P");
      ctx.fillText(lblShort, x0 + 4, stripY + stripH / 2, segW - 6);
    }
  }

  // Playhead
  const playX = Math.max(0, Math.min(w, (curTime / totalDur) * w));
  ctx.fillStyle = "#1d1d1f";
  ctx.fillRect(playX - 1, 0, 2, h);
  ctx.beginPath();
  ctx.arc(playX, 4.5, 3.8, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();
  timeReadoutEl.textContent = `${formatTime(curTime)} / ${formatTime(totalDur)}`;
}

function updateActiveIndicator() {
  const curTime = audioEl ? (audioEl.currentTime || 0) : 0;
  const isPlaying = audioEl ? !audioEl.paused : false;
  const newIdx = (isPlaying || curTime > 0) ? findSegmentAtTime(curTime) : -1;
  const rows = tbody.querySelectorAll('tr.sp-row');

  if (newIdx !== activeRowIdx) {
    if (activeRowIdx >= 0 && rows[activeRowIdx]) {
      rows[activeRowIdx].classList.remove('sp-row-active');
      const oldBtn = rows[activeRowIdx].querySelector('.sp-play-btn');
      if (oldBtn) oldBtn.innerHTML = '&#9654;';
    }
    activeRowIdx = newIdx;
    if (activeRowIdx >= 0 && rows[activeRowIdx]) {
      rows[activeRowIdx].classList.add('sp-row-active');
    }
  }

  if (activeRowIdx >= 0 && rows[activeRowIdx]) {
    const btn = rows[activeRowIdx].querySelector('.sp-play-btn');
    if (btn) btn.innerHTML = isPlaying ? '&#10074;&#10074;' : '&#9654;';
  }

  playMainIcon.innerHTML = isPlaying ? '&#10074;&#10074;' : '&#9654;';
  playMainLbl.textContent = isPlaying ? 'Jeda Audio' : 'Putar Audio';

  if (activeRowIdx >= 0 && state.segments[activeRowIdx]) {
    const s = state.segments[activeRowIdx];
    const c = speakerColor(s.pembicara);
    activeInfoEl.innerHTML = `Aktif: <span class="sp-legend-pill" style="background:${c.bg};color:${c.text};border-color:${c.border}"><span class="sp-dot" style="background:${c.bar}"></span>${escapeHtml(s.pembicara)} (${Number(s.mulai).toFixed(1)}s–${Number(s.selesai).toFixed(1)}s)</span>`;
  } else {
    activeInfoEl.textContent = isPlaying ? 'Memutar rekaman...' : 'Siap memutar rekaman';
  }
}

function startAnim() {
  if (rafId !== null) return;
  function tick() {
    drawWaveform();
    updateActiveIndicator();
    if (audioEl && !audioEl.paused) {
      rafId = requestAnimationFrame(tick);
    } else {
      rafId = null;
    }
  }
  rafId = requestAnimationFrame(tick);
}

function applyRowColor(tr, label) {
  const c = speakerColor(label);
  tr.style.setProperty('--spk-accent', c.accent);
  tr.style.setProperty('--spk-text', c.text);
  tr.style.setProperty('--spk-bg', c.bg);
  tr.style.setProperty('--spk-border', c.border);
}

function buildOptions(current) {
  const opts = [...OPSI_STANDAR];
  if (current && !opts.includes(current)) opts.unshift(current);
  return opts.map(o => `<option value="${escapeHtml(o)}" ${o === current ? 'selected' : ''}>${escapeHtml(o)}</option>`).join('');
}

function renderTable() {
  tbody.innerHTML = '';
  activeRowIdx = -1;

  if (!state.segments.length) {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td colspan="5" style="text-align:center;color:#636366;padding:1.1rem">Belum ada segmen. Klik <strong>+ Tambah Segmen</strong> untuk menambah baris.</td>`;
    tbody.appendChild(tr);
    renderLegend();
    drawWaveform();
    return;
  }

  state.segments.forEach((seg, idx) => {
    const tr = document.createElement('tr');
    tr.className = 'sp-row';
    applyRowColor(tr, seg.pembicara);

    const stVal = (Number(seg.mulai) || 0).toFixed(1);
    const enVal = (Number(seg.selesai) || 0).toFixed(1);

    tr.innerHTML = `
      <td style="text-align:center">
        <button type="button" class="sp-play-btn" data-act="play" title="Putar dari detik ${stVal}s">&#9654;</button>
      </td>
      <td>
        <div class="sp-time-wrap">
          <input type="number" step="0.1" min="0" class="sp-time-in" data-fld="mulai" value="${stVal}">
          <span style="color:#636366">&ndash;</span>
          <input type="number" step="0.1" min="0" class="sp-time-in" data-fld="selesai" value="${enVal}">
        </div>
      </td>
      <td>
        <div class="sp-spk-wrap">
          <span class="sp-dot" style="background:var(--spk-accent)"></span>
          <select class="sp-spk-sel" data-fld="pembicara">${buildOptions(seg.pembicara)}</select>
        </div>
      </td>
      <td>
        <input type="text" class="sp-text-in" data-fld="teks" value="${escapeHtml(seg.teks)}" placeholder="Ketik transkrip atau klik Deteksi...">
      </td>
      <td>
        <div class="sp-acts">
          <button type="button" class="sp-act-btn sp-act-deteksi" data-act="deteksi" title="Transkrip ulang parsial hanya rentang detik ini">Deteksi</button>
          <button type="button" class="sp-act-btn sp-act-split" data-act="split" title="Pecah segmen ini menjadi 2 baris">Split</button>
          <button type="button" class="sp-act-btn sp-act-del" data-act="del" title="Hapus baris">&times;</button>
        </div>
      </td>
    `;

    const inMulai = tr.querySelector('[data-fld="mulai"]');
    const inSelesai = tr.querySelector('[data-fld="selesai"]');
    const selSpk = tr.querySelector('[data-fld="pembicara"]');
    const inTeks = tr.querySelector('[data-fld="teks"]');

    inMulai.addEventListener('input', () => {
      const v = parseFloat(inMulai.value);
      if (!isNaN(v) && v >= 0) {
        state.segments[idx].mulai = Math.round(v * 100) / 100;
        syncToGradio();
        drawWaveform();
        updateActiveIndicator();
      }
    });

    inSelesai.addEventListener('input', () => {
      const v = parseFloat(inSelesai.value);
      if (!isNaN(v) && v >= 0) {
        state.segments[idx].selesai = Math.round(v * 100) / 100;
        syncToGradio();
        drawWaveform();
        updateActiveIndicator();
      }
    });

    selSpk.addEventListener('change', () => {
      state.segments[idx].pembicara = selSpk.value;
      applyRowColor(tr, selSpk.value);
      syncToGradio();
      renderLegend();
      drawWaveform();
      updateActiveIndicator();
    });

    inTeks.addEventListener('input', () => {
      state.segments[idx].teks = inTeks.value;
      syncToGradio();
    });

    tr.querySelector('[data-act="play"]').addEventListener('click', () => {
      const targetStart = Math.max(0, Number(state.segments[idx].mulai) || 0);
      if (activeRowIdx === idx && !audioEl.paused) {
        audioEl.pause();
      } else {
        audioEl.currentTime = targetStart;
        audioEl.play().catch(() => {});
        startAnim();
      }
      updateActiveIndicator();
    });

    tr.querySelector('[data-act="split"]').addEventListener('click', () => {
      const st = Number(state.segments[idx].mulai) || 0;
      const en = Number(state.segments[idx].selesai) || (st + 2.0);
      if (en - st < 0.2) {
        showStatus("Durasi segmen terlalu pendek untuk dipecah (min. 0.2 dtk).", "err");
        return;
      }
      let splitAt = Math.round(((st + en) / 2) * 10) / 10;
      const ct = audioEl ? (audioEl.currentTime || 0) : 0;
      if (ct > st + 0.15 && ct < en - 0.15) {
        splitAt = Math.round(ct * 10) / 10;
      }
      if (splitAt <= st || splitAt >= en) {
        splitAt = Math.round(((st + en) / 2) * 100) / 100;
      }
      const spkLama = state.segments[idx].pembicara || "Pembicara 1";
      const spkBaru = nextSuggestedSpeaker(spkLama);
      state.segments[idx].selesai = splitAt;
      state.segments.splice(idx + 1, 0, {
        pembicara: spkBaru,
        mulai: splitAt,
        selesai: en,
        teks: "",
      });
      syncToGradio();
      renderTable();
      showStatus(`Segmen dipecah di detik ${splitAt.toFixed(1)}s. Klik "Deteksi" untuk transkrip otomatis.`, "ok");
    });

    const btnDet = tr.querySelector('[data-act="deteksi"]');
    btnDet.addEventListener('click', async () => {
      const st = parseFloat(inMulai.value);
      const en = parseFloat(inSelesai.value);
      if (isNaN(st) || isNaN(en) || en <= st) {
        showStatus("Rentang waktu tidak valid (selesai harus > mulai).", "err");
        return;
      }
      if (!state.audio_token || typeof server === 'undefined' || !server.deteksi_segmen_parsial_rpc) {
        showStatus("Fungsi deteksi server belum siap untuk sesi ini.", "err");
        return;
      }
      const orig = btnDet.textContent;
      btnDet.disabled = true;
      btnDet.textContent = "Mendeteksi...";
      showStatus(`Mentranskrip ulang detik ${st.toFixed(1)}s – ${en.toFixed(1)}s...`, "info");
      try {
        const res = await server.deteksi_segmen_parsial_rpc({
          audio_token: state.audio_token,
          start_time: st,
          end_time: en,
        });
        if (!res || !res.ok) {
          throw new Error((res && res.error) || "Deteksi parsial gagal.");
        }
        state.segments[idx].teks = res.teks || "";
        inTeks.value = state.segments[idx].teks;
        syncToGradio();
        showStatus(
          state.segments[idx].teks
            ? `Deteksi selesai (${st.toFixed(1)}s–${en.toFixed(1)}s).`
            : `Tidak terdengar ucapan pada rentang ${st.toFixed(1)}s–${en.toFixed(1)}s.`,
          "ok"
        );
      } catch (err) {
        showStatus((err && err.message) || "Deteksi parsial gagal.", "err");
      } finally {
        btnDet.disabled = false;
        btnDet.textContent = orig;
      }
    });

    tr.querySelector('[data-act="del"]').addEventListener('click', () => {
      state.segments.splice(idx, 1);
      syncToGradio();
      renderTable();
      showStatus("Baris segmen dihapus.", "info");
    });

    tbody.appendChild(tr);
  });

  renderLegend();
  drawWaveform();
  updateActiveIndicator();
}

btnAdd.addEventListener('click', () => {
  const dur = getEffectiveDuration();
  let stBaru = 0;
  if (audioEl && audioEl.currentTime > 0) {
    stBaru = Math.round(audioEl.currentTime * 10) / 10;
  } else if (state.segments.length > 0) {
    stBaru = Math.round((Number(state.segments[state.segments.length - 1].selesai) || 0) * 10) / 10;
  }
  const enBaru = Math.round(Math.min(dur > stBaru ? dur : stBaru + 2.0, stBaru + 2.0) * 10) / 10;
  const lastSpk = state.segments.length > 0 ? state.segments[state.segments.length - 1].pembicara : "Pembicara 1";
  const spkBaru = state.segments.length > 0 ? nextSuggestedSpeaker(lastSpk) : "Pembicara 1";

  state.segments.push({
    pembicara: spkBaru,
    mulai: stBaru,
    selesai: Math.max(stBaru + 0.5, enBaru),
    teks: "",
  });
  syncToGradio();
  renderTable();
  showStatus("Segmen baru ditambahkan. Atur waktu lalu klik Deteksi.", "ok");
});

btnSort.addEventListener('click', () => {
  state.segments.sort((a, b) => (Number(a.mulai) || 0) - (Number(b.mulai) || 0));
  syncToGradio();
  renderTable();
  showStatus("Segmen diurutkan menurut waktu mulai.", "ok");
});

btnPlayMain.addEventListener('click', () => {
  if (audioEl.paused) {
    audioEl.play().catch(() => {});
    startAnim();
  } else {
    audioEl.pause();
  }
  updateActiveIndicator();
});

function seekCanvasAtClientX(clientX) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width) return;
  const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
  audioEl.currentTime = frac * getEffectiveDuration();
  drawWaveform();
  updateActiveIndicator();
}

canvasWrap.addEventListener('click', (e) => {
  seekCanvasAtClientX(e.clientX);
});

canvasWrap.addEventListener('touchstart', (e) => {
  if (e.touches && e.touches.length > 0) {
    seekCanvasAtClientX(e.touches[0].clientX);
  }
}, { passive: true });

canvasWrap.addEventListener('touchmove', (e) => {
  if (e.touches && e.touches.length > 0) {
    seekCanvasAtClientX(e.touches[0].clientX);
  }
}, { passive: true });

canvasWrap.addEventListener('mousemove', (e) => {
  const rect = canvas.getBoundingClientRect();
  const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
  const t = (x / rect.width) * getEffectiveDuration();
  const segIdx = findSegmentAtTime(t);
  const spk = segIdx >= 0 ? ` · ${state.segments[segIdx].pembicara}` : '';
  tooltipEl.textContent = `${formatTime(t)}${spk}`;
  tooltipEl.style.left = `${Math.max(44, Math.min(rect.width - 44, x))}px`;
  tooltipEl.style.opacity = '1';
});

canvasWrap.addEventListener('mouseleave', () => {
  tooltipEl.style.opacity = '0';
});

audioEl.addEventListener('play', () => { startAnim(); updateActiveIndicator(); });
audioEl.addEventListener('pause', () => { drawWaveform(); updateActiveIndicator(); });
audioEl.addEventListener('seeked', () => { drawWaveform(); updateActiveIndicator(); });
audioEl.addEventListener('timeupdate', () => { drawWaveform(); updateActiveIndicator(); });
audioEl.addEventListener('ended', () => { drawWaveform(); updateActiveIndicator(); });
audioEl.addEventListener('loadedmetadata', () => {
  if (isFinite(audioEl.duration) && audioEl.duration > 0) {
    state.duration = audioEl.duration;
  }
  drawWaveform();
});
audioEl.addEventListener('error', () => {
  if (audioRetryCount < 3 && state.audio_url_path) {
    audioRetryCount += 1;
    setTimeout(() => {
      const url = resolveAudioUrl(state.audio_url_path);
      if (url && audioEl.src !== url) {
        audioEl.src = url;
        audioEl.load();
      }
    }, 300 * audioRetryCount);
  }
});

window.addEventListener('resize', () => drawWaveform());
if (typeof ResizeObserver !== 'undefined') {
  const ro = new ResizeObserver(() => drawWaveform());
  ro.observe(canvasWrap);
}

function loadFromProps() {
  if (suppressWatch) return;
  let parsed = null;
  try {
    parsed = typeof props.value === 'string' ? JSON.parse(props.value) : props.value;
  } catch (e) {
    parsed = null;
  }
  if (!parsed || typeof parsed !== 'object') return;
  if (parsed.session_id && parsed.session_id === lastSessionId) return;

  lastSessionId = parsed.session_id || String(Date.now());
  state = {
    session_id: lastSessionId,
    audio_token: parsed.audio_token || "",
    audio_url_path: parsed.audio_url_path || "",
    duration: Number(parsed.duration) || 0,
    peaks: Array.isArray(parsed.peaks) ? parsed.peaks : [],
    segments: Array.isArray(parsed.segments) ? parsed.segments.map(s => ({
      pembicara: String(s.pembicara || "Pembicara 1"),
      mulai: Number(s.mulai) || 0,
      selesai: Number(s.selesai) || 0,
      teks: String(s.teks || ""),
    })) : [],
  };
  audioRetryCount = 0;

  const url = resolveAudioUrl(state.audio_url_path);
  if (url) {
    audioEl.src = url;
    audioEl.load();
  } else {
    audioEl.removeAttribute('src');
  }

  renderTable();
  setTimeout(() => drawWaveform(), 80);
}

if (typeof watch === 'function') {
  watch('value', () => loadFromProps());
}
loadFromProps();
""".replace("__PALETTE_JSON__", json.dumps(SPEAKER_PALETTE, ensure_ascii=False))


def create_unified_app():
    with gr.Blocks(title="SPEKTRA — Analisis Audio") as demo:
        gr.Markdown(
            "<h1>Analisis Audio</h1>"
            "<p>Unggah atau rekam respons lisan siswa untuk transkripsi, "
            "identifikasi pembicara, dan penilaian rubrik.</p>",
            elem_id="judul-modul",
        )

        with gr.Row(equal_height=False, elem_id="row-utama"):
            # Panel Masukan (Kiri) - Alur Bertahap (Step-by-Step Wizard Apple HIG)
            with gr.Column(scale=4, elem_id="panel-masukan", min_width=0):
                gr.HTML("""
                <div class="inspector-header">
                    <h2 class="inspector-title">Alur Analisis</h2>
                    <span class="model-lock-badge" title="Model ASR dikunci pada Whisper Medium untuk menjaga konsistensi akurasi evaluasi">
                        <span class="model-lock-dot"></span> Whisper Medium
                    </span>
                </div>
                """)

                with gr.Tabs(elem_id="wizard-tabs") as wizard_tabs:
                    # --- TAHAP 1: UNGGAH AUDIO & TRANSKRIPSI ---
                    with gr.Tab("1. Audio & Transkrip", id="tab-audio"):
                        gr.HTML("""
                        <div class="form-section">
                            <div class="section-header-row">
                                <span class="step-badge">1</span>
                                <h3 class="step-title">Rekaman Suara Siswa</h3>
                            </div>
                            <p class="step-subtitle">Unggah berkas suara dalam format apa pun (MP3, WAV, M4A, OGG, OPUS, AAC, FLAC, WMA, AMR, WEBM, MP4, dll.) atau rekam langsung melalui mikrofon.</p>
                        </div>
                        """)
                        audio_input = gr.Audio(
                            label="Berkas Audio atau Mikrofon",
                            sources=["upload", "microphone"],
                            type="filepath",
                            show_label=False,
                        )

                        num_speakers_input = gr.Dropdown(
                            choices=[
                                ("0 — Deteksi Otomatis (Bawaan)", 0),
                                ("1 Pembicara (Monolog)", 1),
                                ("2 Pembicara (Tanya Jawab)", 2),
                                ("3 Pembicara", 3),
                                ("4 Pembicara", 4),
                                ("5 Pembicara (Maksimum)", 5),
                            ],
                            value=0,
                            label="Jumlah Pembicara dalam Rekaman",
                            info="0 = Sistem mendeteksi otomatis batas giliran bicara.",
                        )

                        with gr.Group(elem_id="box-opsi-step1"):
                            btn_step1 = gr.Button(
                                "1. Transkrip & Pisahkan Suara →",
                                variant="primary",
                                size="lg",
                                elem_id="tombol-step-1",
                            )
                            btn_ke_step_2 = gr.Button(
                                "Lanjut ke Pertanyaan & Evaluasi →",
                                variant="secondary",
                                size="sm",
                                elem_id="tombol-lanjut",
                            )

                    # --- TAHAP 2: PERTANYAAN RUBRIK & EVALUASI AI ---
                    with gr.Tab("2. Topik & Evaluasi AI", id="tab-topik"):
                        with gr.Row(elem_id="summary-header-row"):
                            audio_summary_html = gr.HTML(
                                value=f"""
                                <div class="audio-summary-card">
                                    <div class="summary-left">
                                        <span class="summary-icon">{_ikon_svg("check", 13)}</span>
                                        <div class="summary-info">
                                            <span class="summary-title">Berkas Audio Terpilih</span>
                                            <span class="summary-name">Siap dianalisis</span>
                                        </div>
                                    </div>
                                </div>
                                """,
                                elem_id="audio-summary-content",
                            )
                            btn_ubah_audio = gr.Button(
                                "← Ganti Audio",
                                size="sm",
                                variant="secondary",
                                elem_id="tombol-ubah-audio",
                            )

                        gr.HTML("""
                        <div class="form-section">
                            <div class="section-header-row">
                                <span class="step-badge">2</span>
                                <h3 class="step-title">Pertanyaan Guru (Rubrik)</h3>
                            </div>
                            <p class="step-subtitle">Masukkan soal/topik sebagai acuan penilaian LLM terhadap jawaban siswa.</p>
                        </div>
                        """)
                        topik_input = gr.Textbox(
                            lines=3,
                            label="Pertanyaan / Topik Evaluasi",
                            placeholder="Contoh: Jelaskan tahapan proses fotosintesis pada tumbuhan hijau beserta hasilnya.",
                            show_label=False,
                        )

                        pembicara_input = gr.Dropdown(
                            choices=[
                                ("Otomatis Deteksi Penjawab (Hanya Nilai Siswa)", -2),
                                ("Semua Siswa Terpisah (Multi-Penilaian Mandiri)", -1),
                                ("Pembicara 1", 1),
                                ("Pembicara 2", 2),
                                ("Pembicara 3", 3),
                                ("Pembicara 4", 4),
                                ("Pembicara 5", 5),
                                ("0 — Seluruh Pembicara Digabung", 0),
                            ],
                            value=-2,
                            label="Target Penilaian Pembicara",
                            info="Otomatis memisahkan penanya (guru) dan penjawab (siswa).",
                        )

                        with gr.Group(elem_id="box-opsi-alur"):
                            btn_step2_left = gr.Button(
                                "2. Nilai dengan AI (Sesuai Suntingan)",
                                variant="primary",
                                size="lg",
                                elem_id="tombol-step-2-left",
                            )
                            with gr.Row(elem_id="baris-aksi-sekunder"):
                                btn_instan = gr.Button(
                                    "Proses Otomatis Penuh",
                                    variant="secondary",
                                    size="sm",
                                    elem_id="tombol-instan",
                                )
                                btn_step1_ulang = gr.Button(
                                    "Transkrip Ulang",
                                    variant="secondary",
                                    size="sm",
                                    elem_id="tombol-step-1-ulang",
                                )

            # State penyimpanan antar tahap
            audio_state = gr.State({})

            # Panel Hasil (Kanan) - Workspace Segmented Tabs (Apple HIG)
            with gr.Column(scale=6, elem_id="panel-hasil", min_width=0):
                with gr.Tabs() as hasil_tabs:
                    with gr.Tab("Sunting Segmen", id="tab-editor"):
                        editor_banner_html = gr.HTML(
                            value=_empty_state_editor_html(),
                            elem_id="editor-banner-container",
                        )
                        with gr.Column(visible=False, elem_id="editor-workspace") as editor_workspace:
                            audio_player_review = gr.Audio(
                                label="Pemutar Audio Referensi",
                                type="filepath",
                                interactive=False,
                                elem_id="audio-review-player",
                            )
                            with gr.Row(elem_id="editor-toolbar-row"):
                                btn_refresh_preview = gr.Button(
                                    "Perbarui Pratinjau Dialog",
                                    size="sm",
                                    variant="secondary",
                                    elem_id="tombol-refresh-preview",
                                )
                                btn_step2_editor = gr.Button(
                                    "2. Nilai dengan AI Sekarang →",
                                    size="sm",
                                    variant="primary",
                                    elem_id="tombol-step-2-editor",
                                )
                            segment_editor = gr.HTML(
                                value=konversi_segmen_ke_editor_json([]),
                                html_template='<div class="spektra-gr-editor-root"></div>',
                                css_template=EDITOR_SEGMEN_CSS,
                                js_on_load=EDITOR_SEGMEN_JS,
                                server_functions=[deteksi_segmen_parsial_rpc],
                                elem_id="tabel-editor-segmen",
                            )
                    with gr.Tab("Hasil Penilaian", id="tab-penilaian"):
                        eval_out = gr.Markdown(
                            value=_empty_state_eval_md(),
                            elem_id="hasil-penilaian",
                        )
                    with gr.Tab("Dialog Pembicara", id="tab-dialog"):
                        dialogue_out = gr.HTML(
                            value=_empty_state_html("Belum Ada Dialog", "Dialog terpisah per pembicara beserta waktu bicara akan tampil di sini setelah audio diproses.", "chat"),
                            elem_id="hasil-dialog",
                        )
                    with gr.Tab("Koreksi Fonetik", id="tab-nlp"):
                        nlp_out = gr.HTML(
                            value=_empty_state_html("Belum Ada Analisis Fonetik", "Laporan koreksi salah dengar dan normalisasi teks siswa akan ditampilkan di sini.", "spellcheck"),
                            elem_id="hasil-nlp",
                        )
                    with gr.Tab("Transkrip Penuh", id="tab-transkrip"):
                        full_text_out = gr.Markdown(
                            value=_empty_state_transcript_md(),
                            elem_id="hasil-transkrip",
                        )

        def _buat_ringkasan_audio_html(audio):
            nama_file = os.path.basename(audio) if isinstance(audio, str) and audio else "Rekaman Audio"
            return f"""
            <div class="audio-summary-card">
                <div class="summary-left">
                    <span class="summary-icon">{_ikon_svg("check", 13)}</span>
                    <div class="summary-info">
                        <span class="summary-title">Berkas Audio Terpilih</span>
                        <span class="summary-name" title="{html.escape(nama_file)}">{html.escape(nama_file)}</span>
                    </div>
                </div>
            </div>
            """

        def ke_langkah_2(audio):
            if not audio:
                gr.Warning("Silakan unggah atau rekam audio siswa terlebih dahulu.")
                return gr.update(selected="tab-audio"), gr.update()
            return gr.update(selected="tab-topik"), _buat_ringkasan_audio_html(audio)

        def kembali_ke_langkah_1():
            return gr.update(selected="tab-audio")

        def jalankan_tahap1_bertahap(audio_file, num_speakers_val, progress=gr.Progress(track_tqdm=True)):
            res = tahap1_transkrip_dan_diarisasi(audio_file, num_speakers_val, "medium", progress)
            df_segmen, dialogue_html, full_text_md, state_dict, audio_path, hasil_tab, banner_html, workspace_vis = res
            if state_dict and state_dict.get("audio_file"):
                return (
                    df_segmen,
                    dialogue_html,
                    full_text_md,
                    state_dict,
                    audio_path,
                    hasil_tab,
                    banner_html,
                    workspace_vis,
                    gr.update(selected="tab-topik"),
                    _buat_ringkasan_audio_html(audio_file),
                )
            return (
                df_segmen,
                dialogue_html,
                full_text_md,
                state_dict,
                audio_path,
                hasil_tab,
                banner_html,
                workspace_vis,
                gr.update(selected="tab-audio"),
                gr.update(),
            )

        btn_ke_step_2.click(
            fn=ke_langkah_2,
            inputs=[audio_input],
            outputs=[wizard_tabs, audio_summary_html],
            show_progress="hidden",
        )
        btn_ubah_audio.click(
            fn=kembali_ke_langkah_1,
            outputs=[wizard_tabs],
            show_progress="hidden",
        )

        # Event Alur Bertahap: Tahap 1 (Transkrip & Diarisasi -> Otomatis pindah ke Langkah 2)
        for b_t1 in [btn_step1, btn_step1_ulang]:
            b_t1.click(
                fn=jalankan_tahap1_bertahap,
                inputs=[audio_input, num_speakers_input],
                outputs=[
                    segment_editor,
                    dialogue_out,
                    full_text_out,
                    audio_state,
                    audio_player_review,
                    hasil_tabs,
                    editor_banner_html,
                    editor_workspace,
                    wizard_tabs,
                    audio_summary_html,
                ],
                show_progress_on=[editor_banner_html],
            )

        # Perbarui Pratinjau Dialog dari hasil editan tabel langsung
        btn_refresh_preview.click(
            fn=pratinjau_suntingan_dialog,
            inputs=[segment_editor, audio_state],
            outputs=[dialogue_out, full_text_out],
            show_progress="hidden",
        )

        # Event Alur Bertahap: Tahap 2 (Evaluasi LLM dengan Data yang Diedit Guru)
        for b in [btn_step2_left, btn_step2_editor]:
            b.click(
                fn=tahap2_evaluasi_llm,
                inputs=[segment_editor, topik_input, pembicara_input, audio_state],
                outputs=[eval_out, dialogue_out, nlp_out, full_text_out, hasil_tabs],
                show_progress_on=[editor_banner_html],
            )

        # Event Alur Cepat (Otomatis Penuh Sekali Klik - Model terkunci Medium)
        btn_instan.click(
            fn=proses_otomatis_penuh,
            inputs=[audio_input, num_speakers_input, topik_input, pembicara_input],
            outputs=[segment_editor, dialogue_out, full_text_out, nlp_out, eval_out, audio_state, audio_player_review, hasil_tabs, editor_banner_html, editor_workspace],
            show_progress_on=[editor_banner_html],
        )
    return demo


if __name__ == "__main__":
    create_unified_app().launch(theme=tema_modul(), css=CSS_SELARAS, head=HEAD_SELARAS)

