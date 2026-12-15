(function () {
    const configEl = document.getElementById("spektra-detail-data");
    let CFG = {};
    try {
        CFG = configEl ? JSON.parse(configEl.dataset.config || "{}") : {};
    } catch (e) {
        CFG = {};
    }

    const ID_AUDIO = CFG.id_audio;
    const DETEKSI_URL = (configEl && configEl.dataset.deteksiUrl) || `/histori-content/${ID_AUDIO}/deteksi-segmen`;
    const AUDIO_DURATION_INIT = Number(CFG.audio_duration) || 0;
    const ADA_BERKAS_AUDIO = Boolean(CFG.ada_berkas_audio);
    const PALETTE = Array.isArray(CFG.palette) && CFG.palette.length > 0
        ? CFG.palette
        : [
            { nama: "Merah", bar: "#ef4444", accent: "#dc2626", text: "#b91c1c", bg: "rgba(239, 68, 68, 0.11)", border: "rgba(220, 38, 38, 0.42)" },
            { nama: "Biru", bar: "#3b82f6", accent: "#2563eb", text: "#1d4ed8", bg: "rgba(59, 130, 246, 0.11)", border: "rgba(37, 99, 235, 0.42)" },
            { nama: "Kuning", bar: "#f59e0b", accent: "#d97706", text: "#a16207", bg: "rgba(234, 179, 8, 0.16)", border: "rgba(202, 138, 4, 0.48)" },
            { nama: "Hijau", bar: "#22c55e", accent: "#16a34a", text: "#15803d", bg: "rgba(34, 197, 94, 0.11)", border: "rgba(22, 163, 74, 0.42)" },
            { nama: "Ungu", bar: "#a855f7", accent: "#9333ea", text: "#7e22ce", bg: "rgba(168, 85, 247, 0.11)", border: "rgba(147, 51, 234, 0.42)" },
        ];
    const PETA_PERAN = CFG.peta_peran || {};
    const OPSI_STANDAR = ["Pembicara 1", "Pembicara 2", "Pembicara 3", "Pembicara 4", "Pembicara 5"];

    let segments = Array.isArray(CFG.segments) ? CFG.segments : [];
    let waveformPeaks = [];
    let audioDuration = AUDIO_DURATION_INIT;
    let activeRowIdx = -1;
    let rafId = null;

    const audioEl = document.getElementById("audio-player");
    const tbody = document.getElementById("segmen-tbody");
    const formSegmen = document.getElementById("form-segmen");
    const segJsonInput = document.getElementById("segmen-json-input");
    const statusMsgEl = document.getElementById("seg-status-msg");
    const btnTambah = document.getElementById("btn-tambah-segmen");
    const btnUrutkan = document.getElementById("btn-urutkan-segmen");
    const btnMiniPlay = document.getElementById("btn-mini-play");
    const miniPlayIcon = document.getElementById("mini-play-icon");
    const miniPlayLabel = document.getElementById("mini-play-label");
    const activeSegInfo = document.getElementById("active-seg-info");

    const canvases = [
        {
            canvas: document.getElementById("main-waveform-canvas"),
            wrap: document.getElementById("main-waveform-wrap"),
            tooltip: document.getElementById("main-waveform-tooltip"),
            legend: document.getElementById("main-speaker-legend"),
            timeEl: document.getElementById("main-time-readout"),
            mini: false,
        },
        {
            canvas: document.getElementById("editor-waveform-canvas"),
            wrap: document.getElementById("editor-waveform-wrap"),
            tooltip: document.getElementById("editor-waveform-tooltip"),
            legend: document.getElementById("editor-speaker-legend"),
            timeEl: document.getElementById("editor-time-readout"),
            mini: true,
        },
    ].filter(c => c.canvas && c.wrap);

    function showStatus(text, kind) {
        if (!statusMsgEl) return;
        statusMsgEl.textContent = text;
        statusMsgEl.className = "seg-status-msg " + (kind || "info");
        if (kind === "ok") {
            clearTimeout(showStatus._t);
            showStatus._t = setTimeout(() => {
                statusMsgEl.className = "seg-status-msg";
            }, 4000);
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
        for (const s of segments) {
            const l = (s.speaker_label || "").trim();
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

    function nextSuggestedSpeaker(currentLabel) {
        const m = String(currentLabel || "").match(/\d+/);
        if (m) {
            const nextNum = (parseInt(m[0], 10) % 5) + 1;
            return `Pembicara ${nextNum}`;
        }
        return currentLabel === "Pembicara 1" ? "Pembicara 2" : "Pembicara 1";
    }

    function getEffectiveDuration() {
        let maxEnd = audioDuration || 0;
        if (audioEl && isFinite(audioEl.duration) && audioEl.duration > 0) {
            maxEnd = Math.max(maxEnd, audioEl.duration);
        }
        for (const s of segments) {
            const e = Number(s.end_time) || 0;
            if (e > maxEnd) maxEnd = e;
        }
        return maxEnd > 0 ? maxEnd : 1;
    }

    function findSegmentAtTime(t) {
        for (let i = 0; i < segments.length; i++) {
            const s = segments[i];
            const start = Number(s.start_time) || 0;
            const end = Number(s.end_time) || 0;
            if (t >= start && t < end) return i;
        }
        for (let i = segments.length - 1; i >= 0; i--) {
            const s = segments[i];
            const start = Number(s.start_time) || 0;
            const end = Number(s.end_time) || 0;
            if (end > start && Math.abs(t - end) <= 0.08) return i;
        }
        return -1;
    }

    function escapeHtml(str) {
        return String(str || "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
    }

    function renderLegends() {
        const labels = getAllLabels();
        const displayLabels = labels.length ? labels : ["Pembicara 1", "Pembicara 2"];
        const html = displayLabels.map(lbl => {
            const c = speakerColor(lbl);
            const role = PETA_PERAN[lbl] ? ` (${PETA_PERAN[lbl]})` : "";
            return `<span class="legend-pill" style="background:${c.bg};color:${c.text};border-color:${c.border}">
                <span class="legend-dot" style="background:${c.bar}"></span>${escapeHtml(lbl + role)}
            </span>`;
        }).join("");
        for (const item of canvases) {
            if (item.legend) item.legend.innerHTML = html;
        }
    }

    function drawAllWaveforms() {
        const totalDur = getEffectiveDuration();
        const curTime = audioEl ? (audioEl.currentTime || 0) : 0;

        for (const item of canvases) {
            const canvas = item.canvas;
            const rect = canvas.getBoundingClientRect();
            if (!rect.width || !rect.height) continue;
            const dpr = window.devicePixelRatio || 1;
            const w = Math.floor(rect.width);
            const h = Math.floor(rect.height);
            if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
                canvas.width = Math.floor(w * dpr);
                canvas.height = Math.floor(h * dpr);
            }
            const ctx = canvas.getContext("2d");
            ctx.save();
            ctx.scale(dpr, dpr);
            ctx.clearRect(0, 0, w, h);

            const stripH = item.mini ? 12 : 16;
            const waveH = h - stripH - 6;

            // 1. Latar segmen pembicara tipis pada area gelombang
            for (const s of segments) {
                const st = Math.max(0, Number(s.start_time) || 0);
                const en = Math.min(totalDur, Number(s.end_time) || 0);
                if (en <= st) continue;
                const x0 = (st / totalDur) * w;
                const x1 = (en / totalDur) * w;
                const col = speakerColor(s.speaker_label);
                ctx.fillStyle = col.bg;
                ctx.fillRect(x0, 0, Math.max(1, x1 - x0), waveH);
            }

            // 2. Batang gelombang audio (berwarna sesuai pembicara per detik)
            const numBars = waveformPeaks.length > 0 ? waveformPeaks.length : 180;
            const barSlot = w / numBars;
            const barW = Math.max(1.2, barSlot * 0.68);
            for (let i = 0; i < numBars; i++) {
                const frac = (i + 0.5) / numBars;
                const barTime = frac * totalDur;
                const segIdx = findSegmentAtTime(barTime);
                const peak = waveformPeaks.length > 0
                    ? waveformPeaks[i]
                    : (0.22 + 0.5 * Math.abs(Math.sin(i * 0.37) * Math.cos(i * 0.13)));
                const barH = Math.max(3, peak * (waveH - 8));
                const x = i * barSlot + (barSlot - barW) / 2;
                const y = (waveH - barH) / 2;

                if (segIdx >= 0) {
                    const col = speakerColor(segments[segIdx].speaker_label);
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

            // 3. Garis pemisah tipis antara waveform & strip segmen
            ctx.fillStyle = "rgba(0,0,0,0.06)";
            ctx.fillRect(0, waveH + 2, w, 1);

            // 4. Strip timeline blok warna pembicara di bawah waveform
            const stripY = waveH + 5;
            ctx.fillStyle = "#f1f5f9";
            ctx.fillRect(0, stripY, w, stripH);

            for (const s of segments) {
                const st = Math.max(0, Number(s.start_time) || 0);
                const en = Math.min(totalDur, Number(s.end_time) || 0);
                if (en <= st) continue;
                const x0 = (st / totalDur) * w;
                const x1 = (en / totalDur) * w;
                const segW = Math.max(2, x1 - x0);
                const col = speakerColor(s.speaker_label);

                ctx.fillStyle = col.bar;
                ctx.fillRect(x0, stripY, segW, stripH);

                ctx.fillStyle = "#ffffff";
                ctx.fillRect(x0, stripY, 1, stripH);

                if (!item.mini && segW > 52) {
                    ctx.fillStyle = "#ffffff";
                    ctx.font = "600 10px Inter, system-ui, sans-serif";
                    ctx.textBaseline = "middle";
                    const labelShort = String(s.speaker_label || "").replace("Pembicara ", "P");
                    ctx.fillText(labelShort, x0 + 5, stripY + stripH / 2, segW - 8);
                }
            }

            // 5. Playhead (garis vertikal bergerak mengikuti detik audio)
            const playX = Math.max(0, Math.min(w, (curTime / totalDur) * w));
            ctx.fillStyle = "#1d1d1f";
            ctx.fillRect(playX - 1, 0, 2, h);
            ctx.beginPath();
            ctx.arc(playX, 5, 4, 0, Math.PI * 2);
            ctx.fill();

            ctx.restore();

            if (item.timeEl) {
                item.timeEl.textContent = `${formatTime(curTime)} / ${formatTime(totalDur)}`;
            }
        }
    }

    function updateActivePlayIndicator() {
        const curTime = audioEl ? (audioEl.currentTime || 0) : 0;
        const isPlaying = audioEl ? !audioEl.paused : false;
        const newIdx = (isPlaying || curTime > 0) ? findSegmentAtTime(curTime) : -1;

        if (newIdx !== activeRowIdx) {
            const rows = tbody ? tbody.querySelectorAll("tr.seg-row") : [];
            if (activeRowIdx >= 0 && rows[activeRowIdx]) {
                rows[activeRowIdx].classList.remove("seg-row-active");
                const oldBtn = rows[activeRowIdx].querySelector(".play-ind-btn");
                if (oldBtn) oldBtn.innerHTML = "&#9654;";
            }
            activeRowIdx = newIdx;
            if (activeRowIdx >= 0 && rows[activeRowIdx]) {
                rows[activeRowIdx].classList.add("seg-row-active");
                const newBtn = rows[activeRowIdx].querySelector(".play-ind-btn");
                if (newBtn) newBtn.innerHTML = "&#9654;";
            }
        }

        if (tbody && activeRowIdx >= 0) {
            const activeRow = tbody.querySelectorAll("tr.seg-row")[activeRowIdx];
            if (activeRow) {
                const btn = activeRow.querySelector(".play-ind-btn");
                if (btn) {
                    btn.innerHTML = isPlaying ? "&#10074;&#10074;" : "&#9654;";
                    btn.title = isPlaying
                        ? "Sedang berbunyi (klik untuk jeda)"
                        : "Posisi aktif (klik untuk lanjutkan)";
                }
            }
        }

        if (miniPlayIcon && miniPlayLabel) {
            miniPlayIcon.innerHTML = isPlaying ? "&#10074;&#10074;" : "&#9654;";
            miniPlayLabel.textContent = isPlaying ? "Jeda Audio" : "Putar Audio";
        }

        if (activeSegInfo) {
            if (activeRowIdx >= 0 && segments[activeRowIdx]) {
                const s = segments[activeRowIdx];
                const c = speakerColor(s.speaker_label);
                activeSegInfo.innerHTML = `Sedang aktif: <span class="spk-pill-inline" style="background:${c.bg};color:${c.text};border-color:${c.border}"><span class="legend-dot" style="background:${c.bar}"></span>${escapeHtml(s.speaker_label)} (${Number(s.start_time).toFixed(1)}s–${Number(s.end_time).toFixed(1)}s)</span>`;
            } else {
                activeSegInfo.textContent = isPlaying ? "Memutar rekaman (jeda antar segmen)..." : "Siap memutar rekaman";
            }
        }
    }

    function startAnimLoop() {
        if (rafId !== null) return;
        function step() {
            drawAllWaveforms();
            updateActivePlayIndicator();
            if (audioEl && !audioEl.paused) {
                rafId = requestAnimationFrame(step);
            } else {
                rafId = null;
            }
        }
        rafId = requestAnimationFrame(step);
    }

    function applyRowColorStyle(tr, label) {
        const c = speakerColor(label);
        tr.style.setProperty("--spk-accent", c.accent);
        tr.style.setProperty("--spk-bar", c.bar);
        tr.style.setProperty("--spk-text", c.text);
        tr.style.setProperty("--spk-bg", c.bg);
        tr.style.setProperty("--spk-border", c.border);
    }

    function buildSpeakerOptions(currentLabel) {
        const list = [...OPSI_STANDAR];
        if (currentLabel && !list.includes(currentLabel)) {
            list.unshift(currentLabel);
        }
        return list.map(lbl => {
            const role = PETA_PERAN[lbl] ? ` (${PETA_PERAN[lbl]})` : "";
            const sel = lbl === currentLabel ? "selected" : "";
            return `<option value="${escapeHtml(lbl)}" ${sel}>${escapeHtml(lbl + role)}</option>`;
        }).join("");
    }

    function renderTable() {
        if (!tbody) return;
        tbody.innerHTML = "";
        activeRowIdx = -1;

        if (segments.length === 0) {
            const tr = document.createElement("tr");
            tr.innerHTML = `<td colspan="5" style="text-align:center;color:var(--redup);padding:1.2rem">
                Belum ada segmen. Klik <strong>+ Tambah Segmen</strong> untuk menambahkan baris baru.
            </td>`;
            tbody.appendChild(tr);
            renderLegends();
            drawAllWaveforms();
            return;
        }

        segments.forEach((seg, idx) => {
            const tr = document.createElement("tr");
            tr.className = "seg-row";
            tr.dataset.index = String(idx);
            applyRowColorStyle(tr, seg.speaker_label);

            const startVal = (Number(seg.start_time) || 0).toFixed(1);
            const endVal = (Number(seg.end_time) || 0).toFixed(1);

            tr.innerHTML = `
                <td style="text-align:center">
                    <button type="button" class="play-ind-btn" data-action="play" title="Putar dari detik ${startVal}s" aria-label="Putar segmen ${idx + 1}">&#9654;</button>
                </td>
                <td>
                    <div class="time-range-wrap">
                        <input type="number" step="0.1" min="0" class="time-input" data-field="start_time" value="${startVal}" aria-label="Waktu mulai detik">
                        <span class="time-sep">&ndash;</span>
                        <input type="number" step="0.1" min="0" class="time-input" data-field="end_time" value="${endVal}" aria-label="Waktu selesai detik">
                    </div>
                </td>
                <td>
                    <div class="spk-select-wrap">
                        <span class="spk-color-dot"></span>
                        <select class="spk-select" data-field="speaker_label" aria-label="Pilih pembicara">
                            ${buildSpeakerOptions(seg.speaker_label)}
                        </select>
                    </div>
                </td>
                <td>
                    <input type="text" class="seg-text-input" data-field="text" value="${escapeHtml(seg.text)}" placeholder="Ketik transkrip atau klik Deteksi...">
                </td>
                <td>
                    <div class="seg-row-actions">
                        <button type="button" class="btn-seg-act btn-deteksi" data-action="deteksi" ${ADA_BERKAS_AUDIO ? "" : "disabled"} title="${ADA_BERKAS_AUDIO ? "Transkrip ulang otomatis hanya pada rentang detik ini" : "Berkas rekaman tidak tersedia di server"}">
                            Deteksi
                        </button>
                        <button type="button" class="btn-seg-act btn-split" data-action="split" title="Pecah segmen ini menjadi 2 baris">
                            Split
                        </button>
                        <button type="button" class="btn-seg-act btn-hapus-seg" data-action="hapus" title="Hapus baris segmen ini" aria-label="Hapus segmen">&times;</button>
                    </div>
                </td>
            `;

            const startInput = tr.querySelector('[data-field="start_time"]');
            const endInput = tr.querySelector('[data-field="end_time"]');
            const spkSelect = tr.querySelector('[data-field="speaker_label"]');
            const textInput = tr.querySelector('[data-field="text"]');

            startInput.addEventListener("input", () => {
                const v = parseFloat(startInput.value);
                if (!isNaN(v) && v >= 0) {
                    segments[idx].start_time = Math.round(v * 100) / 100;
                    drawAllWaveforms();
                    updateActivePlayIndicator();
                }
            });

            endInput.addEventListener("input", () => {
                const v = parseFloat(endInput.value);
                if (!isNaN(v) && v >= 0) {
                    segments[idx].end_time = Math.round(v * 100) / 100;
                    drawAllWaveforms();
                    updateActivePlayIndicator();
                }
            });

            spkSelect.addEventListener("change", () => {
                segments[idx].speaker_label = spkSelect.value;
                applyRowColorStyle(tr, spkSelect.value);
                renderLegends();
                drawAllWaveforms();
                updateActivePlayIndicator();
            });

            textInput.addEventListener("input", () => {
                segments[idx].text = textInput.value;
            });

            // Tombol Play pada sisi kiri baris
            tr.querySelector('[data-action="play"]').addEventListener("click", () => {
                if (!audioEl) {
                    showStatus("Berkas rekaman tidak tersedia untuk diputar.", "err");
                    return;
                }
                const targetStart = Math.max(0, Number(segments[idx].start_time) || 0);
                if (activeRowIdx === idx && !audioEl.paused) {
                    audioEl.pause();
                } else {
                    audioEl.currentTime = targetStart;
                    audioEl.play().catch(() => {});
                    startAnimLoop();
                }
                updateActivePlayIndicator();
            });

            // Tombol Split (Memecah Segmen menjadi 2)
            tr.querySelector('[data-action="split"]').addEventListener("click", () => {
                const st = Number(segments[idx].start_time) || 0;
                const en = Number(segments[idx].end_time) || (st + 2.0);
                if (en - st < 0.2) {
                    showStatus("Durasi segmen terlalu pendek untuk dipecah (minimal 0.2 detik).", "err");
                    return;
                }
                let splitAt = Math.round(((st + en) / 2) * 10) / 10;
                if (audioEl) {
                    const ct = audioEl.currentTime || 0;
                    if (ct > st + 0.15 && ct < en - 0.15) {
                        splitAt = Math.round(ct * 10) / 10;
                    }
                }
                if (splitAt <= st || splitAt >= en) {
                    splitAt = Math.round(((st + en) / 2) * 100) / 100;
                }

                const spkLama = segments[idx].speaker_label || "Pembicara 1";
                const spkBaru = nextSuggestedSpeaker(spkLama);
                segments[idx].end_time = splitAt;
                segments.splice(idx + 1, 0, {
                    id_segment: null,
                    speaker_label: spkBaru,
                    role: PETA_PERAN[spkBaru] || "",
                    start_time: splitAt,
                    end_time: en,
                    text: "",
                });
                renderTable();
                showStatus(`Segmen dipecah di detik ${splitAt.toFixed(1)}s. Klik "Deteksi" pada masing-masing baris untuk transkrip otomatis.`, "ok");
            });

            // Tombol Deteksi (Transkrip Ulang Parsial via Whisper)
            const btnDeteksi = tr.querySelector('[data-action="deteksi"]');
            btnDeteksi.addEventListener("click", async () => {
                const st = parseFloat(startInput.value);
                const en = parseFloat(endInput.value);
                if (isNaN(st) || isNaN(en) || en <= st) {
                    showStatus("Rentang waktu tidak valid: waktu selesai harus lebih besar dari waktu mulai.", "err");
                    return;
                }
                const labelAsli = btnDeteksi.textContent;
                btnDeteksi.disabled = true;
                btnDeteksi.textContent = "Mendeteksi...";
                showStatus(`Mentranskrip ulang detik ${st.toFixed(1)}s – ${en.toFixed(1)}s dengan Whisper...`, "info");
                try {
                    const resp = await fetch(DETEKSI_URL, {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ start_time: st, end_time: en }),
                    });
                    const data = await resp.json();
                    if (!resp.ok) {
                        throw new Error(data.detail || "Gagal mendeteksi segmen.");
                    }
                    segments[idx].text = data.teks || "";
                    textInput.value = segments[idx].text;
                    showStatus(
                        segments[idx].text
                            ? `Deteksi selesai (${st.toFixed(1)}s–${en.toFixed(1)}s). Jangan lupa klik Simpan perubahan segmen.`
                            : `Tidak terdengar ucapan pada rentang ${st.toFixed(1)}s–${en.toFixed(1)}s.`,
                        "ok"
                    );
                } catch (err) {
                    showStatus(err.message || "Deteksi parsial gagal.", "err");
                } finally {
                    btnDeteksi.disabled = !ADA_BERKAS_AUDIO;
                    btnDeteksi.textContent = labelAsli;
                }
            });

            // Tombol Hapus Baris
            tr.querySelector('[data-action="hapus"]').addEventListener("click", () => {
                segments.splice(idx, 1);
                renderTable();
                showStatus("Baris segmen dihapus (klik Simpan perubahan segmen untuk menyimpan).", "info");
            });

            tbody.appendChild(tr);
        });

        renderLegends();
        drawAllWaveforms();
        updateActivePlayIndicator();
    }

    // Tambah Segmen Baru
    if (btnTambah) {
        btnTambah.addEventListener("click", () => {
            const dur = getEffectiveDuration();
            let startBaru = 0;
            if (audioEl && audioEl.currentTime > 0) {
                startBaru = Math.round(audioEl.currentTime * 10) / 10;
            } else if (segments.length > 0) {
                startBaru = Math.round((Number(segments[segments.length - 1].end_time) || 0) * 10) / 10;
            }
            const endBaru = Math.round(Math.min(dur > startBaru ? dur : startBaru + 2.0, startBaru + 2.0) * 10) / 10;
            const lastSpk = segments.length > 0 ? segments[segments.length - 1].speaker_label : "Pembicara 1";
            const spkBaru = segments.length > 0 ? nextSuggestedSpeaker(lastSpk) : "Pembicara 1";

            segments.push({
                id_segment: null,
                speaker_label: spkBaru,
                role: PETA_PERAN[spkBaru] || "",
                start_time: startBaru,
                end_time: Math.max(startBaru + 0.5, endBaru),
                text: "",
            });
            renderTable();
            showStatus("Baris segmen baru ditambahkan. Atur rentang waktu lalu klik Deteksi untuk transkrip otomatis.", "ok");
        });
    }

    // Urutkan Segmen menurut Waktu Mulai
    if (btnUrutkan) {
        btnUrutkan.addEventListener("click", () => {
            segments.sort((a, b) => (Number(a.start_time) || 0) - (Number(b.start_time) || 0));
            renderTable();
            showStatus("Segmen telah diurutkan berdasarkan waktu mulai.", "ok");
        });
    }

    // Submit form: serialisasi seluruh segmen ke JSON
    if (formSegmen) {
        formSegmen.addEventListener("submit", () => {
            const payload = segments.map(s => ({
                speaker_label: (s.speaker_label || "Pembicara 1").trim(),
                start_time: Math.max(0, Number(s.start_time) || 0),
                end_time: Math.max(0, Number(s.end_time) || 0),
                text: String(s.text || "").trim(),
            }));
            segJsonInput.value = JSON.stringify(payload);
        });
    }

    // Kontrol Mini Play Button
    if (btnMiniPlay && audioEl) {
        btnMiniPlay.addEventListener("click", () => {
            if (audioEl.paused) {
                audioEl.play().catch(() => {});
                startAnimLoop();
            } else {
                audioEl.pause();
            }
            updateActivePlayIndicator();
        });
    }

    // Interaksi Klik, Sentuh (HP), & Hover pada Waveform Canvas
    function seekWaveAtClientX(item, clientX) {
        if (!audioEl) return;
        const rect = item.canvas.getBoundingClientRect();
        if (!rect.width) return;
        const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
        audioEl.currentTime = frac * getEffectiveDuration();
        drawAllWaveforms();
        updateActivePlayIndicator();
    }

    for (const item of canvases) {
        item.wrap.addEventListener("click", (e) => {
            seekWaveAtClientX(item, e.clientX);
        });

        item.wrap.addEventListener("touchstart", (e) => {
            if (e.touches && e.touches.length > 0) {
                seekWaveAtClientX(item, e.touches[0].clientX);
            }
        }, { passive: true });

        item.wrap.addEventListener("touchmove", (e) => {
            if (e.touches && e.touches.length > 0) {
                seekWaveAtClientX(item, e.touches[0].clientX);
            }
        }, { passive: true });

        item.wrap.addEventListener("mousemove", (e) => {
            const rect = item.canvas.getBoundingClientRect();
            const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
            const frac = x / rect.width;
            const t = frac * getEffectiveDuration();
            const segIdx = findSegmentAtTime(t);
            const spkLabel = segIdx >= 0 ? ` · ${segments[segIdx].speaker_label}` : "";
            item.tooltip.textContent = `${formatTime(t)}${spkLabel}`;
            item.tooltip.style.left = `${Math.max(46, Math.min(rect.width - 46, x))}px`;
            item.tooltip.style.opacity = "1";
        });

        item.wrap.addEventListener("mouseleave", () => {
            item.tooltip.style.opacity = "0";
        });
    }

    // Sinkronisasi event elemen <audio>
    if (audioEl) {
        audioEl.addEventListener("play", () => {
            startAnimLoop();
            updateActivePlayIndicator();
        });
        audioEl.addEventListener("pause", () => {
            drawAllWaveforms();
            updateActivePlayIndicator();
        });
        audioEl.addEventListener("seeked", () => {
            drawAllWaveforms();
            updateActivePlayIndicator();
        });
        audioEl.addEventListener("timeupdate", () => {
            drawAllWaveforms();
            updateActivePlayIndicator();
        });
        audioEl.addEventListener("loadedmetadata", () => {
            if (isFinite(audioEl.duration) && audioEl.duration > 0) {
                audioDuration = audioEl.duration;
            }
            drawAllWaveforms();
        });
        audioEl.addEventListener("ended", () => {
            drawAllWaveforms();
            updateActivePlayIndicator();
        });
    }

    window.addEventListener("resize", () => {
        drawAllWaveforms();
    });
    if (typeof ResizeObserver !== "undefined") {
        const ro = new ResizeObserver(() => drawAllWaveforms());
        for (const item of canvases) {
            ro.observe(item.wrap);
        }
    }

    // Muat data peaks waveform dari backend
    if (ADA_BERKAS_AUDIO) {
        fetch(`/histori/waveform/${ID_AUDIO}`)
            .then(r => r.ok ? r.json() : null)
            .then(data => {
                if (data && Array.isArray(data.peaks)) {
                    waveformPeaks = data.peaks;
                }
                if (data && Number(data.duration) > 0 && !audioDuration) {
                    audioDuration = Number(data.duration);
                }
                drawAllWaveforms();
            })
            .catch(() => {
                drawAllWaveforms();
            });
    }

    // Warnai badge pembicara di tabel Peran Pembicara agar selaras dengan waveform
    document.querySelectorAll("[data-spk-pill]").forEach(el => {
        const c = speakerColor(el.getAttribute("data-spk-pill"));
        el.style.background = c.bg;
        el.style.color = c.text;
        el.style.borderColor = c.border;
        const dot = el.querySelector(".legend-dot");
        if (dot) dot.style.background = c.bar;
    });

    renderTable();
})();
