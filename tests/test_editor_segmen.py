"""Uji fungsi editor dan penguraian segmen (Human-in-the-Loop).

Memastikan:
1. Konversi dari format list segmen terstruktur ke pandas DataFrame.
2. Penguraian balik dari DataFrame hasil suntingan guru ke list segmen terstruktur.
3. Penanganan baris yang teksnya dikosongkan (penghapusan segmen derau/batuk).
4. Penanganan perubahan nama pembicara oleh guru.
"""
import unittest
import pandas as pd
from tests import util_uji  # noqa: F401 - stub model sebelum import app
from app import konversi_segmen_ke_df, parse_df_ke_segmen, pratinjau_suntingan_dialog


class UjiEditorSegmen(unittest.TestCase):
    def test_konversi_ke_df_dan_kembali(self):
        segmen_asli = [
            {"pembicara": "Pembicara 1", "mulai": 0.0, "selesai": 3.5, "teks": "Apa itu fotosintesis?"},
            {"pembicara": "Pembicara 2", "mulai": 4.0, "selesai": 9.2, "teks": "Fotosintesis adalah pembuatan makanan pada tumbuhan."},
        ]

        df = konversi_segmen_ke_df(segmen_asli)
        self.assertEqual(len(df), 2)
        self.assertIn("Pembicara", df.columns)
        self.assertIn("Teks Transkripsi", df.columns)
        self.assertEqual(df.iloc[0]["Pembicara"], "Pembicara 1")
        self.assertEqual(df.iloc[1]["Pembicara"], "Pembicara 2")

        # Parsing balik
        segmen_hasil = parse_df_ke_segmen(df)
        self.assertEqual(len(segmen_hasil), 2)
        self.assertEqual(segmen_hasil[0]["pembicara"], "Pembicara 1")
        self.assertEqual(segmen_hasil[1]["pembicara"], "Pembicara 2")
        self.assertEqual(segmen_hasil[1]["teks"], "Fotosintesis adalah pembuatan makanan pada tumbuhan.")

    def test_suntingan_pembicara_dan_teks(self):
        # Simulasi guru mengedit pembicara: dari Pembicara 1 ditukar ke Pembicara 2, dan kata typo diperbaiki
        df_disunting = pd.DataFrame([
            {"No": 1, "Pembicara": "Pembicara 2", "Mulai (dtk)": 1.0, "Selesai (dtk)": 4.0, "Teks Transkripsi": "Jawaban yang benar"},
            {"No": 2, "Pembicara": "Guru", "Mulai (dtk)": 4.5, "Selesai (dtk)": 6.0, "Teks Transkripsi": "Bagus sekali"},
        ])

        segmen_hasil = parse_df_ke_segmen(df_disunting)
        self.assertEqual(len(segmen_hasil), 2)
        self.assertEqual(segmen_hasil[0]["pembicara"], "Pembicara 2")
        self.assertEqual(segmen_hasil[0]["teks"], "Jawaban yang benar")
        self.assertEqual(segmen_hasil[1]["pembicara"], "Guru")

    def test_pengosongan_teks_mengabaikan_segmen(self):
        # Segmen kedua dikosongkan teksnya (misal batuk/noise)
        df_dengan_kosong = pd.DataFrame([
            {"No": 1, "Pembicara": "Pembicara 1", "Mulai (dtk)": 0.0, "Selesai (dtk)": 2.0, "Teks Transkripsi": "Kalimat pertama"},
            {"No": 2, "Pembicara": "Pembicara 1", "Mulai (dtk)": 2.1, "Selesai (dtk)": 3.0, "Teks Transkripsi": "   "},
            {"No": 3, "Pembicara": "Pembicara 2", "Mulai (dtk)": 3.5, "Selesai (dtk)": 5.0, "Teks Transkripsi": "Kalimat ketiga"},
        ])

        segmen_hasil = parse_df_ke_segmen(df_dengan_kosong)
        self.assertEqual(len(segmen_hasil), 2)
        self.assertEqual(segmen_hasil[0]["teks"], "Kalimat pertama")
        self.assertEqual(segmen_hasil[1]["teks"], "Kalimat ketiga")

    def test_pratinjau_suntingan_dialog(self):
        df_disunting = pd.DataFrame([
            {"No": 1, "Pembicara": "Pembicara 1", "Mulai (dtk)": 0.0, "Selesai (dtk)": 2.0, "Teks Transkripsi": "Halo murid-murid"},
        ])
        state = {"durasi_audio": 2.0, "model_name": "medium"}
        html_out, md_out = pratinjau_suntingan_dialog(df_disunting, state)
        self.assertIn("Halo murid-murid", html_out)
        self.assertIn("Halo murid-murid", md_out)

    def test_tahap2_evaluasi_dengan_nama_pembicara_kustom_dan_waktu_murni(self):
        from unittest import mock
        import app
        from tests import util_uji

        # Guru mengubah nama pembicara menjadi "Guru" dan "Siswa" (tanpa angka)
        df_disunting = pd.DataFrame([
            {"No": 1, "Pembicara": "Guru", "Mulai (dtk)": 0.0, "Selesai (dtk)": 3.0, "Teks Transkripsi": "Jelaskan apa itu fotosintesis?"},
            {"No": 2, "Pembicara": "Siswa", "Mulai (dtk)": 3.5, "Selesai (dtk)": 9.0, "Teks Transkripsi": "Fotosintesis adalah proses tumbuhan hijau membuat makanan."},
        ])
        state = {
            "audio_file": "ujian.wav",
            "durasi_audio": 9.0,
            "model_name": "medium",
            "waktu_tahap": {"audio": 1.0, "transcribe": 10.0, "diarize": 5.0},
            "durasi_tahap1": 16.0,
            "segmen_terstruktur": parse_df_ke_segmen(df_disunting),
        }
        with mock.patch("app.evaluate_response", return_value=util_uji.HASIL_EVALUASI_CONTOH) as m_eval:
            eval_out, diag_out, nlp_out, full_out, tab_upd = app.tahap2_evaluasi_llm(
                df_disunting, "Jelaskan apa itu fotosintesis?", -2, state
            )
            # Pastikan yang dinilai adalah ucapan "Siswa", bukan "Guru"
            self.assertTrue(m_eval.called)
            teks_dinilai = m_eval.call_args[0][1]
            self.assertIn("membuat makanan", teks_dinilai)
            self.assertNotIn("Jelaskan apa itu", teks_dinilai)
            self.assertEqual(tab_upd, {"selected": "tab-penilaian", "__type__": "update"})

    def test_dua_siswa_dinilai_semua_muncul_di_penilaian_dan_histori(self):
        from unittest import mock
        import app
        from tests import util_uji
        from tests.util_uji import db

        # Skenario 1: Rekaman berisi 2 siswa yang menjawab topik (tanpa guru di tabel)
        # Siswa 1 menyebut kata dari topik dan terdapat tanda '?' dari Whisper
        df_dua_siswa = pd.DataFrame([
            {"No": 1, "Pembicara": "Pembicara 1", "Mulai (dtk)": 0.0, "Selesai (dtk)": 8.0,
             "Teks Transkripsi": "Bu, saya Adelia mau menjawab. Fungsi CPU dan RAM itu buat menyalakan laptop atau main game?"},
            {"No": 2, "Pembicara": "Pembicara 2", "Mulai (dtk)": 8.5, "Selesai (dtk)": 18.0,
             "Teks Transkripsi": "Saya mau menambahkan bu, fungsi CPU dan RAM adalah memproses instruksi serta menyimpan data sementara."},
        ])
        state = {
            "audio_file": "dua_siswa.wav",
            "durasi_audio": 18.0,
            "model_name": "medium",
            "waktu_tahap": {"audio": 1.0, "transcribe": 5.0, "diarize": 3.0},
            "durasi_tahap1": 9.0,
            "segmen_terstruktur": parse_df_ke_segmen(df_dua_siswa),
        }
        with mock.patch("app.evaluate_response", return_value=util_uji.HASIL_EVALUASI_CONTOH) as m_eval:
            eval_out, _, _, _, _ = app.tahap2_evaluasi_llm(
                df_dua_siswa, "fungsi cpu dan ram", -2, state
            )
            # Kedua siswa wajib dinilai (2 kali pemanggilan evaluate_response),
            # tidak boleh ada siswa yang dikira guru hanya karena menyebut topik / tanda '?'
            self.assertEqual(m_eval.call_count, 2)
            self.assertIn("Pembicara 1", eval_out)
            self.assertIn("Pembicara 2", eval_out)

        # Skenario 2: Guru menilai Pembicara 1 terlebih dahulu, lalu menilai Pembicara 2 satu per satu
        state_bertahap = {
            "audio_file": "dua_siswa_bertahap.wav",
            "durasi_audio": 18.0,
            "model_name": "medium",
            "waktu_tahap": {"audio": 1.0, "transcribe": 5.0, "diarize": 3.0},
            "durasi_tahap1": 9.0,
            "segmen_terstruktur": parse_df_ke_segmen(df_dua_siswa),
        }
        with mock.patch("app.evaluate_response", return_value=util_uji.HASIL_EVALUASI_CONTOH):
            app.tahap2_evaluasi_llm(df_dua_siswa, "fungsi cpu dan ram", 1, state_bertahap)
            eval_out_2, _, _, _, _ = app.tahap2_evaluasi_llm(df_dua_siswa, "fungsi cpu dan ram", 2, state_bertahap)
            # Nilai Pembicara 1 dan Pembicara 2 harus tampil bersama, tidak saling menimpa
            self.assertIn("Hasil Penilaian Multi-Pembicara", eval_out_2)
            self.assertIn("Pembicara 1", eval_out_2)
            self.assertIn("Pembicara 2", eval_out_2)

    def test_template_css_termuat_tanpa_tag_jinja_rusak(self):
        from fastapi.testclient import TestClient
        from tests import util_uji

        c, _ = util_uji.klien_login()
        for path in ("/login", "/register", "/", "/app/analisis", "/histori-content", "/nilai-content"):
            r = c.get(path)
            self.assertEqual(r.status_code, 200, f"Gagal membuka {path}")
            self.assertNotIn("% include", r.text, f"Tag include Jinja rusak pada {path}")
            self.assertIn('/styles/tokens.css', r.text, f"Stylesheet tokens.css tidak dimuat pada {path}")
            self.assertIn("viewport-fit=cover", r.text, f"Viewport mobile tidak ditemukan pada {path}")

        # Pastikan seluruh endpoint stylesheet & script benar-benar menyajikan berkas utuh
        for css_name, expected in (
            ("tokens.css", "--pinus:"),
            ("shell.css", ".sidebar"),
            ("konten.css", ".tabel-penilaian"),
            ("auth.css", ".kartu-auth"),
        ):
            rc = c.get(f"/styles/{css_name}")
            self.assertEqual(rc.status_code, 200, f"Gagal memuat /styles/{css_name}")
            self.assertIn("text/css", rc.headers.get("content-type", ""))
            self.assertIn(expected, rc.text)

        rj = c.get("/scripts/histori_detail.js")
        self.assertEqual(rj.status_code, 200, "Gagal memuat /scripts/histori_detail.js")
        self.assertIn("javascript", rj.headers.get("content-type", ""))
        self.assertIn("drawAllWaveforms", rj.text)
        self.assertIn("renderTable", rj.text)

        # Pastikan shell desktop + navigasi bawah mobile hadir di dashboard dan app_view
        for shell_path in ("/", "/app/analisis", "/app/histori", "/app/nilai"):
            rs = c.get(shell_path)
            self.assertIn("sidebar", rs.text, f"Sidebar desktop hilang pada {shell_path}")
            self.assertIn("mobile-tabbar", rs.text, f"Bottom tab bar mobile hilang pada {shell_path}")

    def test_semua_format_audio_diterima_dan_diproses(self):
        import os
        import numpy as np
        import soundfile as sf
        from pydub import AudioSegment
        from tests import util_uji
        import app

        sr = 16000
        t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False)
        wav_src = os.path.join(util_uji.DIR_UJI, "sumber_multiformat.wav")
        sf.write(wav_src, 0.25 * np.sin(2 * np.pi * 440 * t), sr)
        seg = AudioSegment.from_wav(wav_src)

        # Uji beberapa format non-WAV (format umum HP: m4a, ogg, flac, mp3, webm)
        format_uji = [
            ("uji_hp.mp3", "mp3"),
            ("uji_hp.ogg", "ogg"),
            ("uji_hp.flac", "flac"),
            ("uji_hp.m4a", "ipod"),
            ("uji_hp.webm", "webm"),
        ]
        for nama, fmt in format_uji:
            jalur = os.path.join(util_uji.DIR_UJI, nama)
            seg.export(jalur, format=fmt)
            durasi = app.validate_audio(jalur)
            self.assertGreater(durasi, 1.0, f"Validasi gagal untuk {nama}")

            hasil_wav = app.preprocess_audio(jalur)
            try:
                self.assertTrue(hasil_wav.endswith("_processed.wav"), f"Hasil preprocess bukan WAV untuk {nama}")
                self.assertTrue(os.path.exists(hasil_wav))
                data, _ = sf.read(hasil_wav)
                self.assertGreater(len(data), 0)
            finally:
                if hasil_wav != jalur and os.path.exists(hasil_wav):
                    os.remove(hasil_wav)


class UjiRevisiEditorSegmen(unittest.TestCase):
    """Menguji 3 revisi utama sistem:
    1. Pewarnaan pembicara (Merah, Biru, Kuning, Hijau, Ungu) & waveform peaks.
    2. Indikator pemutaran audio aktif & tampilan editor interaktif.
    3. Pengeditan rentang waktu, Split, Tambah Segmen, & tombol Deteksi (transkrip parsial).
    """

    @classmethod
    def setUpClass(cls):
        import os
        import numpy as np
        import soundfile as sf
        from tests import util_uji

        sr = 16000
        t = np.linspace(0, 6.0, 6 * sr, endpoint=False)
        cls.wav_6s = os.path.join(util_uji.DIR_UJI, "revisi_uji_6s.wav")
        sf.write(cls.wav_6s, 0.4 * np.sin(2 * np.pi * 440 * t), sr)

    def test_palet_warna_pembicara_dan_waveform_peaks(self):
        import app

        self.assertEqual(app.SPEAKER_PALETTE[0]["nama"], "Merah")
        self.assertEqual(app.SPEAKER_PALETTE[1]["nama"], "Biru")
        self.assertEqual(app.SPEAKER_PALETTE[2]["nama"], "Kuning")
        self.assertEqual(app.indeks_warna_pembicara("Pembicara 1"), 0)
        self.assertEqual(app.indeks_warna_pembicara("Pembicara 2"), 1)
        self.assertEqual(app.indeks_warna_pembicara("Pembicara 3"), 2)
        self.assertEqual(app.indeks_warna_pembicara("Guru", ["Guru", "Siswa"]), 0)
        self.assertEqual(app.indeks_warna_pembicara("Siswa", ["Guru", "Siswa"]), 1)

        peaks = app.ekstrak_waveform_peaks(self.wav_6s, jumlah_bar=60)
        self.assertEqual(len(peaks), 60)
        self.assertTrue(all(0.06 <= p <= 1.0 for p in peaks))

    def test_editor_json_dan_parse_balik_setelah_split_dan_tambah(self):
        import json
        import app

        awal = [
            {"pembicara": "Pembicara 1", "mulai": 0.0, "selesai": 4.0, "teks": "Gabungan dua orang"},
        ]
        payload_str = app.konversi_segmen_ke_editor_json(awal, audio_file=self.wav_6s, durasi_audio=6.0)
        payload = json.loads(payload_str)
        self.assertTrue(payload["audio_token"])
        self.assertEqual(len(payload["peaks"]), 240)

        # Simulasi split 0-4 menjadi 0-2 (P1) & 2-4 (P2) + tambah segmen 4-6 (P3)
        payload["segments"] = [
            {"pembicara": "Pembicara 1", "mulai": 0.0, "selesai": 2.0, "teks": "Bagian pertama"},
            {"pembicara": "Pembicara 2", "mulai": 2.0, "selesai": 4.0, "teks": "Bagian kedua"},
            {"pembicara": "Pembicara 3", "mulai": 4.0, "selesai": 6.0, "teks": "Tambahan ketiga"},
        ]
        hasil = app.parse_df_ke_segmen(json.dumps(payload))
        self.assertEqual(len(hasil), 3)
        self.assertEqual(hasil[0]["selesai"], 2.0)
        self.assertEqual(hasil[1]["pembicara"], "Pembicara 2")
        self.assertEqual(hasil[2]["mulai"], 4.0)
        self.assertEqual(hasil[2]["teks"], "Tambahan ketiga")

    def test_transkrip_parsial_memotong_hanya_rentang_detik_tertentu(self):
        from unittest import mock
        from pydub import AudioSegment
        import app

        durasi_potongan = []

        class _WhisperTiruan:
            def transcribe(self, path, **kwargs):
                seg = AudioSegment.from_file(path)
                durasi_potongan.append(seg.duration_seconds)
                return {"text": " Hasil deteksi detik dua sampai empat "}

        with mock.patch("app.get_whisper_model", return_value=_WhisperTiruan()):
            teks = app.transkrip_parsial(self.wav_6s, 2.0, 4.0)

        self.assertEqual(teks, "Hasil deteksi detik dua sampai empat")
        self.assertEqual(len(durasi_potongan), 1)
        self.assertAlmostEqual(durasi_potongan[0], 2.0, delta=0.1)

        with self.assertRaises(ValueError):
            app.transkrip_parsial(self.wav_6s, 4.0, 2.0)

    def test_rpc_deteksi_segmen_parsial_gradio(self):
        from unittest import mock
        import json
        import app

        payload_str = app.konversi_segmen_ke_editor_json([], audio_file=self.wav_6s, durasi_audio=6.0)
        token = json.loads(payload_str)["audio_token"]

        with mock.patch("app.transkrip_parsial", return_value="Teks parsial terdeteksi") as m_tp:
            res = app.deteksi_segmen_parsial_rpc({
                "audio_token": token,
                "start_time": 1.5,
                "end_time": 3.5,
            })
        self.assertTrue(res["ok"])
        self.assertEqual(res["teks"], "Teks parsial terdeteksi")
        m_tp.assert_called_once_with(self.wav_6s, 1.5, 3.5)

        res_bad = app.deteksi_segmen_parsial_rpc({"audio_token": "token-palsu", "start_time": 0, "end_time": 1})
        self.assertFalse(res_bad["ok"])

    def test_histori_detail_simpan_split_tambah_waveform_dan_deteksi_parsial(self):
        import json
        from unittest import mock
        from fastapi.testclient import TestClient
        from tests import util_uji
        from tests.util_uji import db

        c, id_user = util_uji.klien_login()
        id_audio = db.simpan_hasil(
            id_user=id_user,
            filename="revisi_uji_6s.wav",
            durasi=6.0,
            segmen=[
                {"pembicara": "Pembicara 1", "mulai": 0.0, "selesai": 4.0, "teks": "Gabungan awal"},
            ],
            full_text="Gabungan awal",
            corrected_text="Gabungan awal",
            topik="Jelaskan CPU",
            hasil_evaluasi=util_uji.HASIL_EVALUASI_CONTOH,
            pembicara_dinilai="Pembicara 1",
            filepath=self.wav_6s,
        )

        # Tetapkan peran Pembicara 1 -> Guru agar kita verifikasi peran tetap terjaga setelah split
        detail_awal = db.ambil_detail_audio(id_audio, id_user)
        id_spk1 = detail_awal["pembicara"][0]["id_speaker"]
        db.perbarui_peran(id_audio, id_user, {id_spk1: "Guru"})

        # 1. Halaman detail memuat elemen visualisasi warna, tombol Split, Tambah Segmen, Deteksi
        halaman = c.get(f"/histori-content/{id_audio}")
        self.assertEqual(halaman.status_code, 200)
        self.assertIn("main-waveform-canvas", halaman.text)
        self.assertIn("btn-tambah-segmen", halaman.text)
        self.assertIn("deteksi-segmen", halaman.text)

        # 2. Endpoint waveform mengembalikan peaks dan menolak guru lain
        r_wave = c.get(f"/histori/waveform/{id_audio}")
        self.assertEqual(r_wave.status_code, 200)
        self.assertEqual(len(r_wave.json()["peaks"]), 240)

        penyusup, _ = util_uji.klien_login()
        self.assertEqual(penyusup.get(f"/histori/waveform/{id_audio}").status_code, 404)
        self.assertEqual(TestClient(util_uji.main.app).get(f"/histori/waveform/{id_audio}").status_code, 403)

        # 3. Endpoint deteksi parsial memanggil transkrip_parsial & menjaga isolasi kepemilikan
        with mock.patch("main.transkrip_parsial", return_value="Jawaban siswa detik dua ke empat") as m_tp:
            r_det = c.post(
                f"/histori-content/{id_audio}/deteksi-segmen",
                json={"start_time": 2.0, "end_time": 4.0},
            )
        self.assertEqual(r_det.status_code, 200)
        self.assertEqual(r_det.json()["teks"], "Jawaban siswa detik dua ke empat")
        m_tp.assert_called_once_with(self.wav_6s, 2.0, 4.0)

        self.assertEqual(
            penyusup.post(f"/histori-content/{id_audio}/deteksi-segmen", json={"start_time": 0, "end_time": 2}).status_code,
            404,
        )

        # 4. Simpan segmen hasil ubah waktu + Split + Tambah Segmen baru
        segmen_baru = [
            {"speaker_label": "Pembicara 1", "start_time": 0.0, "end_time": 2.0, "text": "Apa itu CPU?"},
            {"speaker_label": "Pembicara 2", "start_time": 2.0, "end_time": 4.0, "text": "Jawaban siswa detik dua ke empat"},
            {"speaker_label": "Pembicara 3", "start_time": 4.2, "end_time": 5.8, "text": "Saya menambahkan penjelasan."},
        ]
        r_save = c.post(
            f"/histori-content/{id_audio}/segmen",
            data={"segmen_json": json.dumps(segmen_baru)},
            follow_redirects=False,
        )
        self.assertEqual(r_save.status_code, 303)

        detail_akhir = db.ambil_detail_audio(id_audio, id_user)
        self.assertEqual(len(detail_akhir["segmen"]), 3)
        self.assertAlmostEqual(detail_akhir["segmen"][0]["end_time"], 2.0)
        self.assertEqual(detail_akhir["segmen"][1]["speaker_label"], "Pembicara 2")
        self.assertEqual(detail_akhir["segmen"][2]["speaker_label"], "Pembicara 3")

        # Pastikan peran 'Guru' pada Pembicara 1 tidak hilang dan total_duration dihitung ulang
        peta_spk = {p["speaker_label"]: p for p in detail_akhir["pembicara"]}
        self.assertEqual(peta_spk["Pembicara 1"]["role"], "Guru")
        self.assertAlmostEqual(peta_spk["Pembicara 1"]["total_duration"], 2.0)
        self.assertAlmostEqual(peta_spk["Pembicara 2"]["total_duration"], 2.0)
        self.assertAlmostEqual(peta_spk["Pembicara 3"]["total_duration"], 1.6)


if __name__ == "__main__":
    unittest.main()

