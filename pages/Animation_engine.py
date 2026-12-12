import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import streamlit as st
from PIL import Image

st.set_page_config(page_title="ARMN AI - Animation Engine", page_icon="🎞️", layout="wide")

# ==========================================
# PENGATURAN
# ==========================================
RESOLUSI = {
    "720p (cepat)": (1280, 720),
    "1080p (lebih jernih, lebih lama)": (1920, 1080),
}
INTENSITAS = {"Halus": 1.10, "Sedang": 1.20, "Kuat": 1.32}

VOICE_DIR = os.path.join(tempfile.gettempdir(), "armn_voice")
VISUAL_DIR = os.path.join(tempfile.gettempdir(), "armn_visual")
ANIM_DIR = os.path.join(tempfile.gettempdir(), "armn_anim")
os.makedirs(ANIM_DIR, exist_ok=True)

RESAMPLE = getattr(Image, "Resampling", Image)
BICUBIC = RESAMPLE.BICUBIC
LANCZOS = RESAMPLE.LANCZOS


# ==========================================
# PENYIMPANAN JOB (tetap jalan walau halaman ditutup)
# ==========================================
@st.cache_resource
def get_store():
    return {"jobs": {}, "lock": threading.Lock()}


STORE = get_store()


def bersihkan_id(x):
    return "".join(c for c in str(x or "") if c.isalnum())[:32]


def path_job(jid):
    return os.path.join(ANIM_DIR, f"{jid}.json")


def folder_job(jid):
    return os.path.join(ANIM_DIR, f"video_{jid}")


def simpan_job(jid):
    with STORE["lock"]:
        job = dict(STORE["jobs"].get(jid, {}))
    if not job:
        return
    try:
        tmp = path_job(jid) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(job, f, ensure_ascii=False)
        os.replace(tmp, path_job(jid))
    except Exception:
        pass


def update_job(jid, **kw):
    with STORE["lock"]:
        STORE["jobs"][jid].update(kw)
    simpan_job(jid)


def ambil_job(jid):
    if not jid:
        return None
    with STORE["lock"]:
        job = STORE["jobs"].get(jid)
        if job:
            return dict(job)
    try:
        with open(path_job(jid), encoding="utf-8") as f:
            job = json.load(f)
    except Exception:
        return None
    if job.get("status") == "running":
        job["status"] = "error"
        job["error"] = "Proses terputus karena server dimulai ulang. Silakan buat ulang."
    return job


def muat_job_file(direktori, jid):
    try:
        with open(os.path.join(direktori, f"{jid}.json"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def daftar_job(direktori, maks=10, hanya_selesai=False):
    try:
        nama = [fn for fn in os.listdir(direktori) if fn.endswith(".json")]
    except Exception:
        return []
    item = []
    for fn in nama:
        fp = os.path.join(direktori, fn)
        try:
            item.append((os.path.getmtime(fp), fn[:-5], fp))
        except Exception:
            pass
    item.sort(reverse=True)
    hasil = []
    for waktu, jid, fp in item:
        try:
            with open(fp, encoding="utf-8") as f:
                job = json.load(f)
        except Exception:
            continue
        if hanya_selesai and not (job.get("status") == "done" and job.get("hasil")):
            continue
        hasil.append((waktu, jid, job))
        if len(hasil) >= maks:
            break
    return hasil


# ==========================================
# MESIN ANIMASI (gerak kamera pada ilustrasi)
# ==========================================
def get_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def pilih_codec(ffmpeg):
    try:
        r = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=30)
        if "libx264" in r.stdout:
            return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p"]
    except Exception:
        pass
    return ["-c:v", "mpeg4", "-q:v", "4", "-pix_fmt", "yuv420p"]


URUTAN_GERAKAN = ["zoom_in", "pan_kanan", "zoom_out", "pan_kiri", "zoom_in", "pan_atas"]


def pilih_gerakan(teks, idx):
    """Baca arahan kamera dari Story Engine; jika tidak jelas, gilir otomatis."""
    t = (teks or "").lower()
    pola = [
        ("zoom_out", ["zoom out", "zoom-out", "menjauh", "mundur", "pull back", "pull-back"]),
        ("zoom_in", ["zoom in", "zoom-in", "mendekat", "push in", "push-in", "close-up", "perbesar"]),
        ("pan_kiri", ["kanan ke kiri", "pan kiri", "pan left", "geser ke kiri", "ke kiri"]),
        ("pan_kanan", ["kiri ke kanan", "pan kanan", "pan right", "geser ke kanan", "ke kanan"]),
        ("pan_atas", ["tilt up", "ke atas", "mendongak"]),
        ("pan_bawah", ["tilt down", "ke bawah"]),
    ]
    for nama, kunci in pola:
        if any(k in t for k in kunci):
            return nama
    return URUTAN_GERAKAN[idx % len(URUTAN_GERAKAN)]


def hitung_kotak(gerakan, e, iw, ih, zoom):
    """Kotak potong (kiri, atas, kanan, bawah) pada gambar sumber untuk kemajuan e (0..1)."""
    if gerakan == "zoom_in":
        z = 1 + (zoom - 1) * e
    elif gerakan == "zoom_out":
        z = zoom - (zoom - 1) * e
    else:
        z = zoom
    vw, vh = iw / z, ih / z
    cx, cy = iw / 2, ih / 2
    if gerakan == "pan_kanan":
        cx = vw / 2 + (iw - vw) * e
    elif gerakan == "pan_kiri":
        cx = iw - vw / 2 - (iw - vw) * e
    elif gerakan == "pan_atas":
        cy = ih - vh / 2 - (ih - vh) * e
    elif gerakan == "pan_bawah":
        cy = vh / 2 + (ih - vh) * e
    return (cx - vw / 2, cy - vh / 2, cx + vw / 2, cy + vh / 2)


def siapkan_sumber(path, w, h, zoom):
    img = Image.open(path).convert("RGB")
    iw, ih = img.size
    rasio = w / h
    if iw / ih > rasio:
        baru = int(ih * rasio)
        x0 = (iw - baru) // 2
        img = img.crop((x0, 0, x0 + baru, ih))
    else:
        baru = int(iw / rasio)
        y0 = (ih - baru) // 2
        img = img.crop((0, y0, iw, y0 + baru))
    iw, ih = img.size
    maks_lebar = int(w * zoom * 1.5)
    if iw > maks_lebar:
        img = img.resize((maks_lebar, max(1, round(maks_lebar * ih / iw))), LANCZOS)
    return img


def render_klip(ffmpeg, codec, img_path, out_path, durasi, w, h, fps, gerakan, zoom, fade, log_path):
    sumber = siapkan_sumber(img_path, w, h, zoom)
    iw, ih = sumber.size
    n = max(2, int(round(durasi * fps)))
    cmd = [
        ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
        "-r", str(fps), "-i", "pipe:0", "-an",
    ] + codec + ["-movflags", "+faststart", out_path]
    hitam = Image.new("RGB", (w, h), (0, 0, 0))
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
        try:
            for i in range(n):
                t = i / (n - 1)
                e = t * t * (3 - 2 * t)  # gerak mulus: pelan di awal dan akhir
                frame = sumber.resize((w, h), BICUBIC, box=hitung_kotak(gerakan, e, iw, ih, zoom))
                if fade > 0:
                    detik = i / fps
                    a = max(0.0, min(1.0, detik / fade, (durasi - detik) / fade))
                    if a < 1.0:
                        frame = Image.blend(hitam, frame, a)
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        except Exception:
            proc.kill()
            proc.wait()
            raise
        kode = proc.wait()
    if kode != 0:
        try:
            with open(log_path, "rb") as f:
                ekor = f.read()[-400:].decode(errors="ignore")
        except Exception:
            ekor = ""
        raise RuntimeError(f"ffmpeg gagal (kode {kode}): {ekor}")


def gabung_pratinjau(ffmpeg, daftar_klip, audio_path, out_path, folder):
    daftar = os.path.join(folder, "daftar.txt")
    with open(daftar, "w", encoding="utf-8") as f:
        for k in daftar_klip:
            f.write(f"file '{k}'\n")
    cmd = [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", daftar]
    if audio_path and os.path.exists(audio_path):
        cmd += ["-i", audio_path, "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest"]
    else:
        cmd += ["-c:v", "copy"]
    cmd += ["-movflags", "+faststart", out_path]
    r = subprocess.run(cmd, capture_output=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError("Gagal menggabungkan pratinjau: " + r.stderr[-300:].decode(errors="ignore"))


def gambar_terdekat(nomor, peta):
    if nomor in peta:
        return peta[nomor]
    return peta[min(peta, key=lambda k: abs(k - nomor))]


# ==========================================
# PROSES LATAR BELAKANG
# ==========================================
def jalankan_job(jid, p):
    detail = []
    try:
        ffmpeg = get_ffmpeg()
        if not ffmpeg:
            raise RuntimeError("ffmpeg tidak tersedia. Tambahkan imageio-ffmpeg ke requirements.txt, lalu reboot aplikasi.")
        codec = pilih_codec(ffmpeg)

        voice = muat_job_file(VOICE_DIR, p["voice_jid"])
        visual = muat_job_file(VISUAL_DIR, p["visual_jid"])
        if not voice or not voice.get("hasil"):
            raise RuntimeError("Hasil Voice Engine tidak ditemukan di server. Buat suaranya lagi.")
        if not visual or not visual.get("hasil"):
            raise RuntimeError("Hasil Visual Engine tidak ditemukan di server. Buat ilustrasinya lagi.")
        mv, mi = voice["hasil"], visual["hasil"]
        folder_audio = os.path.join(VOICE_DIR, f"audio_{p['voice_jid']}")
        folder_gambar = os.path.join(VISUAL_DIR, f"gambar_{p['visual_jid']}")

        peta = {}
        for e in mi["gambar"]:
            if e.get("file"):
                fp = os.path.join(folder_gambar, e["file"])
                if os.path.exists(fp):
                    peta[e["nomor"]] = fp
        if not peta:
            raise RuntimeError("File gambar sudah tidak ada di server. Buat ilustrasinya lagi.")

        adegan = sorted(mv["adegan"], key=lambda a: a["nomor"])
        jadwal = []
        for k, a in enumerate(adegan):
            mulai = float(a["mulai_detik"])
            akhir = float(adegan[k + 1]["mulai_detik"]) if k + 1 < len(adegan) else float(mv["total_detik"])
            jadwal.append({
                "nomor": a["nomor"],
                "mulai": mulai,
                "durasi": max(0.5, akhir - mulai),
                "gambar": gambar_terdekat(a["nomor"], peta),
                "gerakan": pilih_gerakan(a.get("gerakan_kamera", ""), k),
                "narasi": a.get("narasi", ""),
            })

        folder = folder_job(jid)
        os.makedirs(folder, exist_ok=True)
        w, h = p["resolusi"]
        total = len(jadwal)
        update_job(jid, pesan=f"Membuat {total} klip animasi...", progress=0.02)

        def kerja(s):
            nama = f"klip_{s['nomor']:02d}.mp4"
            render_klip(
                ffmpeg, codec, s["gambar"], os.path.join(folder, nama), s["durasi"],
                w, h, p["fps"], s["gerakan"], p["zoom"], p["fade"],
                os.path.join(folder, f"log_{s['nomor']:02d}.txt"),
            )
            return s["nomor"], nama

        klip = {}
        selesai = 0
        galat = []
        with ThreadPoolExecutor(max_workers=p["paralel"]) as ex:
            futures = {ex.submit(kerja, s): s["nomor"] for s in jadwal}
            for f in as_completed(futures):
                try:
                    n, nama = f.result()
                    klip[n] = nama
                except Exception as e:
                    galat.append(f"Adegan {futures[f]}: {e}")
                selesai += 1
                update_job(jid, pesan=f"Klip selesai: {selesai} dari {total}", progress=0.02 + 0.88 * selesai / total)
        if galat:
            detail = galat[:6]
            raise RuntimeError("Sebagian klip gagal dibuat.")

        pratinjau = None
        if p["pratinjau"]:
            update_job(jid, pesan="Menggabungkan pratinjau dengan suara...", progress=0.93)
            pratinjau = "pratinjau_motion_comic.mp4"
            daftar_klip = [os.path.join(folder, klip[s["nomor"]]) for s in jadwal]
            audio = os.path.join(folder_audio, mv["file_gabungan"])
            gabung_pratinjau(ffmpeg, daftar_klip, audio, os.path.join(folder, pratinjau), folder)

        manifest = {
            "judul": mv.get("judul", ""),
            "resolusi": f"{w}x{h}",
            "fps": p["fps"],
            "total_detik": round(sum(s["durasi"] for s in jadwal), 2),
            "audio_narasi": mv["file_gabungan"],
            "voice_jid": p["voice_jid"],
            "visual_jid": p["visual_jid"],
            "pratinjau": pratinjau,
            "klip": [
                {
                    "nomor": s["nomor"],
                    "file": klip[s["nomor"]],
                    "mulai_detik": round(s["mulai"], 2),
                    "durasi_detik": round(s["durasi"], 2),
                    "gerakan": s["gerakan"],
                    "gambar": os.path.basename(s["gambar"]),
                    "narasi": s["narasi"],
                }
                for s in jadwal
            ],
        }
        with open(os.path.join(folder, "armn_animation.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)
        with zipfile.ZipFile(os.path.join(folder, "armn_animation.zip"), "w", zipfile.ZIP_STORED) as z:
            z.write(os.path.join(folder, "armn_animation.json"), "armn_animation.json")
            for s in jadwal:
                z.write(os.path.join(folder, klip[s["nomor"]]), f"klip/{klip[s['nomor']]}")
        update_job(jid, status="done", progress=1.0, pesan="Selesai", hasil=manifest)
    except Exception as e:
        update_job(jid, status="error", error=str(e), detail=detail)


def mulai_job(params):
    jid = uuid.uuid4().hex[:12]
    with STORE["lock"]:
        STORE["jobs"][jid] = {
            "id": jid, "status": "running", "progress": 0.0, "pesan": "Memulai...",
            "judul": params["judul"], "dibuat": time.time(),
            "hasil": None, "error": "", "detail": [],
        }
    simpan_job(jid)
    threading.Thread(target=jalankan_job, args=(jid, params), daemon=True).start()
    return jid


def baca_file(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except Exception:
        return None


# ===== TAMPILAN =====
st.markdown("""
<style>
#MainMenu, footer, .stAppDeployButton, div[class*="viewerBadge"] {
    visibility: hidden !important; display: none !important;
}
.stApp { background: #0b1726; color: white; }
.block-container { max-width: 1100px; padding-top: 2rem; }
h1, h2, h3, p, label { color: white !important; }
div.stButton > button {
    background: #087a55; color: white; border: none;
    border-radius: 10px; height: 48px; font-weight: bold;
}
div.stButton > button:hover { background: #0a9b6b; color: white; }
div.stButton > button:disabled { background: #3a4a5a; color: #aaa; }
</style>
""", unsafe_allow_html=True)

st.title("🎞️ ARMN AI: Animation Engine")
st.caption("TAHAP 4: ILUSTRASI MENJADI VIDEO MOTION-COMIC")
st.markdown("---")

ajid = bersihkan_id(st.query_params.get("ajid", ""))
job = ambil_job(ajid)
sedang_jalan = bool(job and job["status"] == "running")


def label_job(w, j):
    return f"{j.get('judul', '(tanpa judul)')} • {time.strftime('%d/%m %H:%M', time.localtime(w))}"


# ---------- 1. BAHAN ----------
st.subheader("1. Bahan")
daftar_suara = daftar_job(VOICE_DIR, 10, hanya_selesai=True)
daftar_gambar = daftar_job(VISUAL_DIR, 10, hanya_selesai=True)

voice_jid = visual_jid = None
judul_cerita = ""
if not daftar_suara:
    st.info("Belum ada hasil Voice Engine di server ini. Buat suaranya dulu di halaman Voice Engine.")
if not daftar_gambar:
    st.info("Belum ada hasil Visual Engine di server ini. Buat ilustrasinya dulu di halaman Visual Engine.")

if daftar_suara and daftar_gambar:
    i_suara = st.selectbox(
        "Suara (Voice Engine)", list(range(len(daftar_suara))),
        format_func=lambda i: label_job(daftar_suara[i][0], daftar_suara[i][2]),
    )
    i_gambar = st.selectbox(
        "Ilustrasi (Visual Engine)", list(range(len(daftar_gambar))),
        format_func=lambda i: label_job(daftar_gambar[i][0], daftar_gambar[i][2]),
    )
    voice_jid, voice_job = daftar_suara[i_suara][1], daftar_suara[i_suara][2]
    visual_jid, visual_job = daftar_gambar[i_gambar][1], daftar_gambar[i_gambar][2]
    mv, mi = voice_job["hasil"], visual_job["hasil"]
    judul_cerita = mv.get("judul", "")
    n_suara = len(mv.get("adegan", []))
    n_gambar = sum(1 for e in mi.get("gambar", []) if e.get("file"))
    st.success(f"{judul_cerita}: {n_suara} adegan suara ({mv.get('total_detik', 0):.0f} detik), {n_gambar} ilustrasi.")
    if mv.get("judul") != mi.get("judul"):
        st.warning("Judul suara dan ilustrasi berbeda. Pastikan keduanya berasal dari cerita yang sama.")
    if n_gambar < n_suara:
        st.warning("Jumlah ilustrasi lebih sedikit dari adegan. Adegan yang kosong memakai gambar terdekat.")

# ---------- 2. PENGATURAN ----------
st.subheader("2. Gerakan")
c1, c2, c3 = st.columns(3)
with c1:
    nama_resolusi = st.selectbox("Resolusi video", list(RESOLUSI))
with c2:
    nama_intensitas = st.selectbox("Kekuatan gerakan kamera", list(INTENSITAS), index=1)
with c3:
    fps = st.selectbox("Frame per detik", [24, 30])

fade = st.slider("Transisi masuk dan keluar tiap adegan (detik)", 0.0, 0.8, 0.25, 0.05,
                 help="Efek memudar singkat di awal dan akhir klip. 0 berarti tanpa transisi.")
pratinjau = st.toggle("Buat pratinjau gabungan dengan suara narasi", value=True,
                      help="Hasil sementara untuk dicek: belum ada subtitle dan musik.")
with st.expander("Pengaturan lanjutan"):
    paralel = st.slider("Klip diproses bersamaan", 1, 2, 2,
                        help="Turunkan ke 1 kalau server terasa berat atau proses sering gagal.")

# ---------- 3. BUAT ----------
st.subheader("3. Buat animasi")
if st.button("🎞️ BUAT VIDEO MOTION-COMIC", use_container_width=True, disabled=sedang_jalan):
    if not (voice_jid and visual_jid):
        st.warning("Pilih bahan suara dan ilustrasi terlebih dahulu.")
    else:
        baru = mulai_job({
            "judul": judul_cerita, "voice_jid": voice_jid, "visual_jid": visual_jid,
            "resolusi": RESOLUSI[nama_resolusi], "fps": fps, "zoom": INTENSITAS[nama_intensitas],
            "fade": fade, "pratinjau": pratinjau, "paralel": paralel,
        })
        st.query_params["ajid"] = baru
        st.rerun()


@st.fragment(run_every=3)
def panel_status(ajid):
    j = ambil_job(ajid)
    if not j:
        return
    if j["status"] != "running":
        st.rerun()
        return
    st.progress(min(max(j["progress"], 0.0), 1.0), text=j["pesan"])
    st.caption(
        f"Sudah berjalan {int(time.time() - j['dibuat'])} detik. Kakak boleh keluar dari halaman ini; "
        "proses tetap jalan. Buka lagi link yang sama (jangan hapus ?ajid=...) "
        "atau pilih dari Riwayat animasi di bawah."
    )


def tampil_hasil(ajid, job):
    m = job["hasil"]
    folder = folder_job(ajid)
    st.header("🎞️ Hasil Animation Engine")
    st.caption(f"{m['resolusi']} • {m['fps']} fps • {m['total_detik']:.0f} detik • {len(m['klip'])} klip")

    if m.get("pratinjau"):
        pv = os.path.join(folder, m["pratinjau"])
        if os.path.exists(pv):
            st.markdown("### Pratinjau")
            st.video(pv)
            data = baca_file(pv)
            if data:
                st.download_button(
                    "⬇️ Download pratinjau (MP4)", data=data,
                    file_name="pratinjau_motion_comic.mp4", mime="video/mp4",
                    use_container_width=True,
                )
        else:
            st.error("File pratinjau sudah tidak ada di server (server dimulai ulang). Silakan buat ulang.")

    paket = baca_file(os.path.join(folder, "armn_animation.zip"))
    if paket:
        st.download_button(
            "⬇️ Download semua klip (ZIP + manifest)", data=paket,
            file_name="armn_animation.zip", mime="application/zip", use_container_width=True,
        )
    st.download_button(
        "⬇️ Download manifest (armn_animation.json) untuk tahap berikutnya",
        data=json.dumps(m, ensure_ascii=False, indent=2),
        file_name="armn_animation.json", mime="application/json", use_container_width=True,
    )

    with st.expander("Daftar klip"):
        for k in m["klip"]:
            st.write(f"Adegan {k['nomor']}: {k['durasi_detik']:.1f} detik • gerakan {k['gerakan'].replace('_', ' ')}")


if job:
    st.markdown("---")
    if job["status"] == "running":
        st.subheader(f"⏳ Sedang dibuat: {job.get('judul', '')}")
        panel_status(ajid)
    elif job["status"] == "error":
        st.error(job.get("error") or "Terjadi kesalahan pada Animation Engine.")
        if job.get("detail"):
            with st.expander("Detail kesalahan"):
                for d in job["detail"]:
                    st.write(d)
    elif job.get("hasil"):
        tampil_hasil(ajid, job)

# ---------- RIWAYAT ----------
daftar_r = daftar_job(ANIM_DIR, 5)
if daftar_r:
    st.markdown("---")
    with st.expander("📂 Riwayat animasi"):
        for waktu, rid, rj in daftar_r:
            status = {"running": "⏳", "done": "✅", "error": "⚠️"}.get(rj.get("status"), "")
            if st.button(f"{status} {label_job(waktu, rj)}", key=f"riwayat_{rid}", use_container_width=True):
                st.query_params["ajid"] = rid
                st.rerun()
