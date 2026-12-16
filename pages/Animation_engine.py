"""ARMN AI - Animation Engine: gambar + audio -> video 9:16 (Reels/TikTok)."""
import io
import math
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
ZOOM = 1.15  # ruang gerak kamera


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
    """Teks rata tengah dengan garis tepi, dibungkus otomatis."""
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
    """Efek Ken Burns. t berjalan 0..1."""
    t = t * t * (3 - 2 * t)  # halus di awal dan akhir
    bw, bh = dasar.size
    skala = 1.0
    px = py = 0.5
    if jenis == 0:    # zoom in
        skala = ZOOM - (ZOOM - 1) * t
    elif jenis == 1:  # geser kanan
        px = t
    elif jenis == 2:  # zoom out
        skala = 1 + (ZOOM - 1) * t
    else:             # geser atas
        py = 1 - t
    cw, ch = w * skala, h * skala
    x, y = (bw - cw) * px, (bh - ch) * py
    return dasar.resize((w, h), Image.BILINEAR, box=(x, y, x + cw, y + ch))


def render(gambar, audio, hook, subtitle, detik, w, h, keluaran, progress):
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
        per_adegan = total_frame / n
        baris = [b.strip() for b in subtitle.splitlines() if b.strip()]
        # potong subtitle jadi 4 kata, waktunya dibagi rata sepanjang video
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
                adegan = min(int(i / per_adegan), n - 1)
                if adegan != adegan_kini:
                    img = ImageOps.exif_transpose(Image.open(io.BytesIO(gambar[adegan].getvalue())))
                    dasar = ImageOps.fit(img.convert("RGB"),
                                         (int(w * ZOOM), int(h * ZOOM)), Image.LANCZOS)
                    adegan_kini = adegan
                t = min(max((i - adegan * per_adegan) / per_adegan, 0), 1)
                frame = frame_gerak(dasar, w, h, t, adegan % 4)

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
    subtitle = st.text_area("Naskah subtitle (opsional)")
    detik = st.slider("Detik per gambar (dipakai jika tanpa audio)", 2, 10, 4)
    mutu = st.radio("Resolusi", ["720p (cepat)", "1080p (lambat)"], horizontal=True)

    if st.button("Render video", type="primary", disabled=not gambar):
        w, h = (720, 1280) if mutu.startswith("720") else (1080, 1920)
        job = uuid.uuid4().hex
        keluaran = OUT_DIR / f"{job}.mp4"
        try:
            urut = sorted(gambar, key=lambda g: urut_alami(g.name))
            render(urut, audio, hook, subtitle, detik, w, h, keluaran, st.progress(0.0))
            st.query_params["job"] = job  # hasil tetap ada setelah refresh
        except Exception as e:
            keluaran.unlink(missing_ok=True)
            st.error(f"Render gagal: {e}")

    job = st.query_params.get("job", "")
    hasil = OUT_DIR / f"{job}.mp4"
    if re.fullmatch(r"[0-9a-f]{32}", job) and hasil.exists():
        st.video(str(hasil))
        st.download_button("Unduh MP4", hasil.read_bytes(), "armn_video.mp4", "video/mp4")


render_page()
