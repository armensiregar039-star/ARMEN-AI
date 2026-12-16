"""ARMN AI - Animation Engine: gambar + audio -> video 9:16 (Reels/TikTok)."""
import io
import math
import os
import re
import subprocess
import tempfile
import uuid
from pathlib import Path

import imageio_ffmpeg
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
OUT_DIR = Path(tempfile.gettempdir()) / "armn_video"
OUT_DIR.mkdir(exist_ok=True)
FPS = 24
ZOOM = 1.15

def urut_alami(nama):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", nama)]

def durasi_audio(path):
    log = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True,
                         text=True, errors="ignore").stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", log)
    if not m:
        raise ValueError("Durasi audio tidak terbaca. Coba MP3 atau WAV.")
    j, mnt, dtk = m.groups()
    return int(j) * 3600 + int(mnt) * 60 + float(dtk)

def font(ukuran):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", ukuran)
    except OSError:
        return ImageFont.load_default(size=ukuran)

def lapisan_teks(teks, w, h, posisi_y, ukuran, warna):
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f = font(ukuran)
    baris = [""]
    for kata in teks.split():
        coba = f"{baris[-1]} {kata}".strip()
        if baris[-1] and d.textlength(coba, font=f) > w * 0.84:
            baris.append(kata)
        else:
            baris[-1] = coba
    tinggi = int(ukuran * 1.25)
    y = int(h * posisi_y) - tinggi * len(baris) // 2
    for b in baris:
        d.text((w / 2, y), b, font=f, fill=warna, anchor="ma",
               stroke_width=max(2, ukuran // 12), stroke_fill="black")
        y += tinggi
    return layer

def frame_gerak(dasar, w, h, t, jenis):
    t = t * t * (3 - 2 * t)
    bw, bh = dasar.size
    skala = 1.0
    px = py = 0.5
    if jenis == 0:
        skala = ZOOM - (ZOOM - 1) * t
    elif jenis == 1:
        px = t
    elif jenis == 2:
        skala = 1 + (ZOOM - 1) * t
    else:
        py = 1 - t
    cw, ch = w * skala, h * skala
    x, y = (bw - cw) * px, (bh - ch) * py
    return dasar.resize((w, h), Image.BILINEAR, box=(x, y, x + cw, y + ch))

# 1. PECAH SKRIP JADI LIST ADEGAN
def pecah_adegan(subtitle):
    subtitle = (subtitle or "").strip()
    if not subtitle:
        return []
    baris = [b.strip() for b in subtitle.splitlines() if b.strip()]
    if len(baris) >= 2:
        return baris
    kalimat = [k.strip() for k in re.split(r"(?<=[.!?])\s+", baris[0]) if k.strip()]
    return kalimat if len(kalimat) >= 2 else baris

def render(gambar, audio, hook, subtitle, detik, w, h, keluaran, progress, peta=None, durasi_per_adegan=None):
    with tempfile.TemporaryDirectory() as tmp:
        perintah = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo",
                    "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-"]
        if audio:
            path_audio = Path(tmp) / ("audio" + Path(audio.name).suffix)
            path_audio.write_bytes(audio.getvalue())
            total = durasi_audio(path_audio)
            perintah += ["-i", str(path_audio), "-c:a", "aac", "-b:a", "128k"]
        else:
            total = detik * len(gambar)
        perintah += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                     "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(keluaran)]

        n = len(gambar)
        total_frame = math.ceil(total * FPS)

        # 4. BAGI DURASI SESUAI PANJANG TEKS
        if durasi_per_adegan and len(durasi_per_adegan) == n and sum(durasi_per_adegan) > 0:
            frame_per_adegan = [max(1, int(d * FPS)) for d in durasi_per_adegan]
            selisih = total_frame - sum(frame_per_adegan)
            frame_per_adegan[-1] += selisih
        else:
            per = total_frame / n
            frame_per_adegan = [int(per)] * n
            frame_per_adegan[-1] += total_frame - sum(frame_per_adegan)

        batas_awal = [0]
        for f in frame_per_adegan:
            batas_awal.append(batas_awal[-1] + f)

        def cari_adegan(frame_idx):
            for i in range(n):
                if batas_awal[i] <= frame_idx < batas_awal[i+1]:
                    return i, frame_idx - batas_awal[i], frame_per_adegan[i]
            return n-1, 0, frame_per_adegan[-1]

        baris = [b.strip() for b in subtitle.splitlines() if b.strip()]
        kata = " ".join(baris).split()
        potongan = [" ".join(kata[i:i + 4]) for i in range(0, len(kata), 4)]

        lapisan_hook = (lapisan_teks(hook, w, h, 0.2, w // 12, "#FFD60A")
                        if hook.strip() else None)
        cache_sub = (None, None)
        dasar, adegan_kini = None, -1

        log = open(Path(tmp) / "ffmpeg.log", "w+")
        proses = subprocess.Popen(perintah, stdin=subprocess.PIPE, stderr=log)
        try:
            for i in range(total_frame):
                adegan, offset, per_adegan = cari_adegan(i)
                if adegan != adegan_kini:
                    img = ImageOps.exif_transpose(Image.open(io.BytesIO(gambar[adegan].getvalue())))
                    dasar = ImageOps.fit(img.convert("RGB"),
                                         (int(w * ZOOM), int(h * ZOOM)), Image.LANCZOS)
                    adegan_kini = adegan
                t = min(max(offset / max(per_adegan, 1), 0), 1)
                jenis_gerak = adegan % 4
                if peta and adegan < len(peta):
                    g = peta[adegan].get("gerak", "")
                    if g == "zoom_in":
                        jenis_gerak = 0
                    elif g == "pan_kanan":
                        jenis_gerak = 1
                    elif g == "zoom_out":
                        jenis_gerak = 2
                    elif g == "pan_kiri":
                        jenis_gerak = 3
                frame = frame_gerak(dasar, w, h, t, jenis_gerak)

                if lapisan_hook and i < 3 * FPS:
                    frame.paste(lapisan_hook, (0, 0), lapisan_hook)
                if potongan:
                    k = min(i * len(potongan) // total_frame, len(potongan) - 1)
                    if cache_sub[0] != k:
                        cache_sub = (k, lapisan_teks(potongan[k], w, h, 0.72, w // 15, "white"))
                    frame.paste(cache_sub[1], (0, 0), cache_sub[1])

                proses.stdin.write(frame.tobytes())
                if i % FPS == 0:
                    progress.progress(i / total_frame, f"Merender {i // FPS}/{int(total)} detik")
            proses.stdin.close()
            if proses.wait() != 0:
                log.seek(0)
                raise RuntimeError(log.read()[-800:])
        finally:
            if proses.poll() is None:
                proses.kill()
            log.close()
    progress.progress(1.0, "Selesai")

def render_page():
    st.title("🎬 Animation Engine")
    gambar = st.file_uploader("Gambar adegan (urut sesuai nama file)",
                              ["png", "jpg", "jpeg", "webp"], accept_multiple_files=True)
    audio = st.file_uploader("Voice over (opsional)", ["mp3", "wav", "m4a"])
    hook = st.text_input("Hook (tampil 3 detik pertama)")
    subtitle = st.text_area("Naskah subtitle (opsional) - 1 baris = 1 adegan")
    detik = st.slider("Detik per gambar (dipakai jika tanpa audio)", 2, 10, 4)
    mutu = st.radio("Resolusi", ["720p (cepat)", "1080p (lambat)"], horizontal=True)

    adegan_list = pecah_adegan(subtitle)

    if "peta" not in st.session_state:
        st.session_state["peta"] = None
    if "subtitle_terakhir" not in st.session_state:
        st.session_state["subtitle_terakhir"] = subtitle

    # FIX 2 - Kalau subtitle diubah, reset peta
    if st.session_state["subtitle_terakhir"] != subtitle:
        st.session_state["subtitle_terakhir"] = subtitle
        st.session_state["peta"] = None

    if adegan_list and gambar:
        st.markdown("---")
        st.subheader(f"🎯 Peta Adegan - {len(adegan_list)} adegan dari subtitle")

        # 2. JALANKAN LEWAT TOMBOL, SIMPAN DI session_state["peta"]
        if st.button("🔍 Cocokkan Gambar Sekarang", type="secondary"):
            urut = sorted(gambar, key=lambda g: urut_alami(g.name))
            peta_baru = []
            gerak_default = ["zoom_in", "pan_kanan", "zoom_out", "pan_kiri"]
            for i, teks in enumerate(adegan_list):
                peta_baru.append({
                    "adegan": i,
                    "teks": teks,
                    "gambar": min(i, len(urut)-1),
                    "gerak": gerak_default[i % len(gerak_default)],
                })
            st.session_state["peta"] = peta_baru
            st.success("Tersimpan di session_state['peta']. Nggak keulang tiap rerun, Kak!")
            st.rerun()

        peta = st.session_state.get("peta")
        if peta is not None:
            # FIX - Kalau jumlah adegan berubah, potong peta biar nggak kelebihan
            if len(peta) != len(adegan_list):
                st.warning("Jumlah adegan berubah. Pencet Cocokkan Gambar lagi ya, Kak!")
                st.session_state["peta"] = None
                st.rerun()

            st.write("Cek di bawah, Kak! Kalau ada gambar yang salah, ganti di selectbox-nya aja, Kak!")
            urut = sorted(gambar, key=lambda g: urut_alami(g.name))
            nama_gambar = [f"Gambar {i} - {g.name}" for i, g in enumerate(urut)]

            for item in peta:
                idx = item["adegan"]
                # FIX 1 - Pengaman index gambar
                if item["gambar"] >= len(urut):
                    item["gambar"] = 0

                with st.expander(f"Adegan {idx+1}: {item['teks'][:70]}...", expanded=True):
                    col1, col2 = st.columns([1, 1])
                    with col1:
                        st.write("**Teks adegan:**")
                        st.write(item["teks"])
                        # 3. SELECTBOX UNTUK GANTI GAMBAR YANG SALAH
                        pilihan = st.selectbox(
                            f"Ganti gambar untuk Adegan {idx+1}",
                            options=list(range(len(urut))),
                            format_func=lambda x: nama_gambar[x],
                            index=int(item["gambar"]),
                            key=f"gambar_peta_{idx}"
                        )
                        item["gambar"] = pilihan
                        gerak = st.selectbox(
                            "Gerak kamera",
                            ["zoom_in", "pan_kanan", "zoom_out", "pan_kiri"],
                            index=["zoom_in", "pan_kanan", "zoom_out", "pan_kiri"].index(item["gerak"]) if item["gerak"] in ["zoom_in", "pan_kanan", "zoom_out", "pan_kiri"] else 0,
                            key=f"gerak_peta_{idx}"
                        )
                        item["gerak"] = gerak
                    with col2:
                        st.image(urut[item["gambar"]], caption=f"Gambar {item['gambar']} - {item['gerak']}", use_container_width=True)

            total_karakter = sum(len(x["teks"]) for x in peta) or 1
            st.info(f"Total karakter: {total_karakter} huruf. Durasi dibagi sesuai panjang teks, bukan rata, Kak!")
            for item in peta:
                persen = len(item["teks"]) / total_karakter * 100
                st.write(f"Adegan {item['adegan']+1} ({len(item['teks'])} huruf) -> {persen:.1f}% durasi")

    if st.button("Render video", type="primary", disabled=not gambar):
        w, h = (720, 1280) if mutu.startswith("720") else (1080, 1920)
        job = uuid.uuid4().hex
        keluaran = OUT_DIR / f"{job}.mp4"
        try:
            urut = sorted(gambar, key=lambda g: urut_alami(g.name))
            peta = st.session_state.get("peta")
            gambar_final = urut
            durasi_per_adegan = None
            if peta and len(peta) == len(adegan_list) and len(peta) > 0:
                gambar_final = [urut[item["gambar"]] for item in peta]
                total_karakter = sum(len(x["teks"]) for x in peta) or 1
                if audio:
                    # FIX 3 - File sementara langsung dihapus
                    with tempfile.NamedTemporaryFile(suffix="." + audio.name.split(".")[-1], delete=False) as _f:
                        _f.write(audio.getvalue())
                        _path = _f.name
                    try:
                        total_audio = durasi_audio(_path)
                    finally:
                        try:
                            os.unlink(_path)
                        except Exception:
                            pass
                    durasi_per_adegan = [(len(x["teks"]) / total_karakter) * total_audio for x in peta]
                else:
                    total_tanpa_audio = detik * len(peta)
                    durasi_per_adegan = [(len(x["teks"]) / total_karakter) * total_tanpa_audio for x in peta]

            render(gambar_final, audio, hook, subtitle, detik, w, h, keluaran, st.progress(0.0), peta=peta, durasi_per_adegan=durasi_per_adegan)
            st.query_params["job"] = job
        except Exception as e:
            keluaran.unlink(missing_ok=True)
            st.error(f"Render gagal: {e}")
