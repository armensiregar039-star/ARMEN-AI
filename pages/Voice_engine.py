import base64
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import streamlit as st
from google import genai
from google.genai import errors, types

st.set_page_config(page_title="ARMN AI - Voice Engine", page_icon="🎙️", layout="wide")

# ==========================================
# PENGATURAN
# ==========================================
MODELS_TTS = [
    "gemini-3.8-flash-tts",       # kualitas terbaik
    "gemini-3.8-flash-lite-tts",  # cadangan: lebih cepat dan hemat
]
SAMPLE_RATE = 24000             # 24 kHz, 16-bit, mono
TIMEOUT_MS = 180_000
JEDA_ANTAR_ADEGAN = 0.4         # detik, hanya di file gabungan
MAKS_KARAKTER = 1200            # teks lebih panjang dipecah per kalimat

SUARA = {
    "Charon: informatif (cocok dokumenter)": "Charon",
    "Sadaltager: berpengetahuan": "Sadaltager",
    "Rasalgethi: informatif": "Rasalgethi",
    "Kore: tegas": "Kore",
    "Orus: tegas": "Orus",
    "Alnilam: tegas": "Alnilam",
    "Sulafat: hangat": "Sulafat",
    "Gacrux: dewasa": "Gacrux",
    "Schedar: tenang dan rata": "Schedar",
    "Achird: ramah": "Achird",
    "Iapetus: jernih": "Iapetus",
    "Algieba: halus": "Algieba",
    "Fenrir: bersemangat": "Fenrir",
    "Puck: ceria": "Puck",
}

GAYA = {
    "Alami (tanpa pengaturan gaya)": "",
    "Hangat dan bercerita": "warm and storytelling",
    "Tenang dan khidmat": "calm and reverent",
    "Dramatis dan emosional": "dramatic and emotional",
    "Tegas dan berwibawa": "firm and authoritative",
    "Inspiratif": "inspiring and uplifting",
}

KECEPATAN = {
    "Normal": "",
    "Agak lambat": "speaking slowly",
    "Agak cepat": "speaking a little faster",
}

MIME = {"mp3": "audio/mpeg", "wav": "audio/wav"}

STORY_DIR = os.path.join(tempfile.gettempdir(), "armn_jobs")          # hasil Story Engine
VOICE_DIR = os.path.join(tempfile.gettempdir(), "armn_voice")         # hasil Voice Engine
os.makedirs(VOICE_DIR, exist_ok=True)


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
    return os.path.join(VOICE_DIR, f"{jid}.json")


def folder_job(jid):
    return os.path.join(VOICE_DIR, f"audio_{jid}")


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


def riwayat_suara(maks=5):
    hasil = []
    try:
        for fn in os.listdir(VOICE_DIR):
            if fn.endswith(".json"):
                fp = os.path.join(VOICE_DIR, fn)
                hasil.append((os.path.getmtime(fp), fn[:-5]))
    except Exception:
        return []
    hasil.sort(reverse=True)
    out = []
    for waktu, jid in hasil[:maks]:
        job = ambil_job(jid)
        if job:
            out.append((waktu, jid, job))
    return out


def daftar_story(maks=10):
    """Hasil Story Engine (Tahap 1) yang sudah selesai di server ini."""
    items = []
    try:
        for fn in os.listdir(STORY_DIR):
            if fn.endswith(".json"):
                fp = os.path.join(STORY_DIR, fn)
                items.append((os.path.getmtime(fp), fp))
    except Exception:
        return []
    items.sort(reverse=True)
    out = []
    for waktu, fp in items:
        try:
            with open(fp, encoding="utf-8") as f:
                job = json.load(f)
        except Exception:
            continue
        if job.get("status") == "done" and job.get("hasil"):
            out.append((waktu, job))
        if len(out) >= maks:
            break
    return out


# ==========================================
# NASKAH
# ==========================================
def bersihkan_teks(t):
    t = str(t or "")
    t = re.sub(r"[*_#`]+", "", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def siapkan_adegan(data):
    hasil = []
    for a in data.get("adegan") or []:
        if not isinstance(a, dict):
            continue
        teks = bersihkan_teks(a.get("narasi", ""))
        item = dict(a)
        item["nomor"] = len(hasil) + 1
        item["narasi"] = teks
        item["gagal"] = (not teks) or teks.startswith("[Adegan ini gagal")
        hasil.append(item)
    if not hasil and data.get("narasi"):
        for p in re.split(r"\n+", str(data["narasi"])):
            teks = bersihkan_teks(p)
            if teks:
                hasil.append({
                    "nomor": len(hasil) + 1, "durasi": "", "narasi": teks,
                    "visual": "", "prompt_gambar": "", "gerakan_kamera": "",
                    "gagal": teks.startswith("[Adegan ini gagal"),
                })
    return hasil


def pecah_teks(teks, maks=MAKS_KARAKTER):
    if len(teks) <= maks:
        return [teks]
    kalimat = re.split(r"(?<=[.!?])\s+", teks)
    potongan, sekarang = [], ""
    for k in kalimat:
        if sekarang and len(sekarang) + len(k) + 1 > maks:
            potongan.append(sekarang)
            sekarang = k
        else:
            sekarang = f"{sekarang} {k}".strip()
    if sekarang:
        potongan.append(sekarang)
    return potongan


# ==========================================
# MESIN SUARA (fallback model, ulang otomatis)
# ==========================================
def ke_pcm(data):
    """Pastikan hasilnya PCM mentah 16-bit (buang header WAV bila ada)."""
    if data[:4] == b"RIFF":
        with wave.open(io.BytesIO(data)) as w:
            return w.readframes(w.getnframes())
    return data


def panggil_tts(client, teks, voice, style, daftar_error, model_buruk):
    item = {"type": "text", "text": teks}
    if style:
        item["annotations"] = [{"type": "speech_metadata", "style": style}]
    for model in MODELS_TTS:
        if model in model_buruk:
            continue
        for percobaan in range(4):
            try:
                it = client.interactions.create(
                    model=model,
                    input=[{"type": "user_input", "content": [item]}],
                    response_format={
                        "type": "audio",
                        "mime_type": "audio/l16",
                        "sample_rate": SAMPLE_RATE,
                    },
                    generation_config={"speech_config": [{"voice": voice}]},
                )
                audio = getattr(it, "output_audio", None)
                if not audio or not audio.data:
                    raise ValueError("Respons tidak berisi audio.")
                return ke_pcm(base64.b64decode(audio.data)), model
            except errors.APIError as e:
                daftar_error.append(f"{model}: {e.code} {e.message}")
                if e.code in (401, 403):
                    raise RuntimeError("API key ditolak. Periksa GEMINI_API_KEY di Secrets.")
                if e.code == 404:
                    model_buruk.add(model)
                    break
                if e.code == 400:
                    break
                time.sleep(4 * (percobaan + 1))   # 429 / 5xx: tunggu lalu ulang
            except Exception as e:
                daftar_error.append(f"{model}: {e}")
                time.sleep(2)
    raise RuntimeError("Semua model suara gagal digunakan.")


def sintesis_teks(client, teks, voice, style, daftar_error, model_buruk):
    bagian, model_terakhir = [], ""
    for potongan in pecah_teks(teks):
        pcm, model_terakhir = panggil_tts(client, potongan, voice, style, daftar_error, model_buruk)
        bagian.append(pcm)
    return b"".join(bagian), model_terakhir


def encode_audio(pcm):
    """PCM -> MP3 (lameenc, lalu ffmpeg). Jika keduanya tidak ada, simpan WAV."""
    try:
        import lameenc
        enc = lameenc.Encoder()
        enc.set_bit_rate(128)
        enc.set_in_sample_rate(SAMPLE_RATE)
        enc.set_channels(1)
        enc.set_quality(2)
        return bytes(enc.encode(pcm)) + bytes(enc.flush()), "mp3"
    except Exception:
        pass
    if shutil.which("ffmpeg"):
        try:
            r = subprocess.run(
                ["ffmpeg", "-y", "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1",
                 "-i", "pipe:0", "-codec:a", "libmp3lame", "-b:a", "128k", "-f", "mp3", "pipe:1"],
                input=pcm, capture_output=True, timeout=300,
            )
            if r.returncode == 0 and r.stdout:
                return r.stdout, "mp3"
        except Exception:
            pass
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    return buf.getvalue(), "wav"


# ==========================================
# PROSES LATAR BELAKANG
# ==========================================
def jalankan_job(jid, api_key, p):
    daftar_error = []
    model_buruk = set()
    model_dipakai = set()
    try:
        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1beta", timeout=TIMEOUT_MS))
        if not hasattr(client, "interactions"):
            raise RuntimeError("Versi google-genai terlalu lama. Pasang google-genai>=2.25.0 di requirements.txt.")

        adegan = [a for a in p["adegan"] if not a["gagal"]]
        total = len(adegan)
        if not total:
            raise RuntimeError("Tidak ada narasi yang bisa dibacakan.")

        folder = folder_job(jid)
        os.makedirs(folder, exist_ok=True)

        pcm_adegan = {}
        gagal = []
        selesai = 0
        update_job(jid, pesan=f"Mengubah {total} adegan menjadi suara...", progress=0.05)

        def kerja(a):
            pcm, m = sintesis_teks(client, a["narasi"], p["voice"], p["style"], daftar_error, model_buruk)
            return a["nomor"], pcm, m

        with ThreadPoolExecutor(max_workers=p["paralel"]) as ex:
            futures = {ex.submit(kerja, a): a["nomor"] for a in adegan}
            for f in as_completed(futures):
                nomor = futures[f]
                try:
                    n, pcm, m = f.result()
                    pcm_adegan[n] = pcm
                    model_dipakai.add(m)
                except Exception:
                    gagal.append(nomor)
                selesai += 1
                update_job(
                    jid,
                    pesan=f"Adegan selesai: {selesai} dari {total}",
                    progress=0.05 + 0.8 * selesai / total,
                )

        if gagal:
            update_job(jid, pesan="Mengulang adegan yang gagal...")
            peta = {a["nomor"]: a for a in adegan}
            for nomor in list(gagal):
                try:
                    n, pcm, m = kerja(peta[nomor])
                    pcm_adegan[n] = pcm
                    model_dipakai.add(m)
                    gagal.remove(nomor)
                except Exception:
                    pass

        if not pcm_adegan:
            raise RuntimeError("Semua adegan gagal diubah menjadi suara.")

        update_job(jid, pesan="Menyimpan MP3 dan menggabungkan audio...", progress=0.9)
        jeda = b"\x00\x00" * int(SAMPLE_RATE * JEDA_ANTAR_ADEGAN)
        gabungan = b""
        offset = 0.0
        entri = []
        ext = "mp3"
        for a in adegan:
            n = a["nomor"]
            if n not in pcm_adegan:
                continue
            pcm = pcm_adegan[n]
            detik = len(pcm) / (SAMPLE_RATE * 2)
            audio, ext = encode_audio(pcm)
            nama = f"adegan_{n:02d}.{ext}"
            with open(os.path.join(folder, nama), "wb") as fh:
                fh.write(audio)
            item = {k: v for k, v in a.items() if k != "gagal"}
            item.update({"file": nama, "mulai_detik": round(offset, 2), "durasi_detik": round(detik, 2)})
            entri.append(item)
            gabungan += pcm + jeda
            offset += detik + JEDA_ANTAR_ADEGAN

        audio_penuh, ext = encode_audio(gabungan)
        nama_penuh = f"narasi_lengkap.{ext}"
        with open(os.path.join(folder, nama_penuh), "wb") as fh:
            fh.write(audio_penuh)

        manifest = {
            "judul": p["judul"],
            "suara": p["voice"],
            "gaya": p["style"],
            "model": ", ".join(sorted(model_dipakai)),
            "sample_rate": SAMPLE_RATE,
            "format": ext,
            "file_gabungan": nama_penuh,
            "total_detik": round(len(gabungan) / (SAMPLE_RATE * 2), 2),
            "adegan": entri,
            "adegan_gagal": sorted(gagal),
        }
        with open(os.path.join(folder, "armn_voice.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)

        with zipfile.ZipFile(os.path.join(folder, "armn_voice.zip"), "w", zipfile.ZIP_DEFLATED) as z:
            z.write(os.path.join(folder, nama_penuh), nama_penuh)
            z.write(os.path.join(folder, "armn_voice.json"), "armn_voice.json")
            for e in entri:
                z.write(os.path.join(folder, e["file"]), f"adegan/{e['file']}")

        update_job(
            jid, status="done", progress=1.0, pesan="Selesai",
            hasil=manifest, detail=daftar_error[-8:],
        )
    except Exception as e:
        update_job(jid, status="error", error=str(e), detail=daftar_error[-8:])


def mulai_job(api_key, params):
    jid = uuid.uuid4().hex[:12]
    with STORE["lock"]:
        STORE["jobs"][jid] = {
            "id": jid, "status": "running", "progress": 0.0, "pesan": "Memulai...",
            "judul": params["judul"], "dibuat": time.time(),
            "hasil": None, "error": "", "detail": [],
        }
    simpan_job(jid)
    threading.Thread(target=jalankan_job, args=(jid, api_key, params), daemon=True).start()
    return jid


def ambil_api_key():
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        return ""


# ==========================================
# TAMPILAN
# ==========================================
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

st.title("🎙️ ARMN AI: Voice Engine")
st.caption("TAHAP 2: NARASI MENJADI SUARA")
st.markdown("---")

vjid = bersihkan_id(st.query_params.get("vjid", ""))
job = ambil_job(vjid)
sedang_jalan = bool(job and job["status"] == "running")

# ---------- 1. SUMBER NASKAH ----------
st.subheader("1. Naskah")
sumber = st.radio(
    "Sumber naskah",
    ["Dari Story Engine (hasil terakhir)", "Upload armn_story.json"],
    horizontal=True,
)

data = None
if sumber.startswith("Dari"):
    daftar = daftar_story()
    if not daftar:
        st.info("Belum ada hasil Story Engine di server ini. Buat cerita dulu di halaman utama, atau upload armn_story.json.")
    else:
        label = [
            f"{j.get('judul', '(tanpa judul)')} • {time.strftime('%d/%m %H:%M', time.localtime(w))}"
            for w, j in daftar
        ]
        idx = st.selectbox("Pilih cerita", list(range(len(daftar))), format_func=lambda i: label[i])
        data = daftar[idx][1]["hasil"]
else:
    up = st.file_uploader("Upload armn_story.json", type=["json"])
    if up:
        try:
            data = json.load(up)
        except Exception:
            st.error("File JSON tidak bisa dibaca.")

adegan = siapkan_adegan(data) if isinstance(data, dict) else []
judul_cerita = (data or {}).get("judul_youtube", "Cerita ARMN AI") if isinstance(data, dict) else ""

if data is not None and not adegan:
    st.error("Tidak ada narasi di file ini.")
if adegan:
    kata = sum(len(a["narasi"].split()) for a in adegan if not a["gagal"])
    st.success(f"{judul_cerita}: {len(adegan)} adegan, sekitar {kata} kata (±{kata / 150:.1f} menit suara).")
    gagal_awal = [a["nomor"] for a in adegan if a["gagal"]]
    if gagal_awal:
        st.warning("Adegan ini kosong atau gagal di Story Engine, akan dilewati: " + ", ".join(map(str, gagal_awal)))

# ---------- 2. PENGATURAN SUARA ----------
st.subheader("2. Suara")
c1, c2, c3 = st.columns(3)
with c1:
    nama_suara = st.selectbox("Suara narator", list(SUARA))
with c2:
    nama_gaya = st.selectbox("Gaya", list(GAYA))
with c3:
    nama_kecepatan = st.selectbox("Kecepatan", list(KECEPATAN))

with st.expander("Pengaturan lanjutan"):
    paralel = st.slider("Adegan diproses bersamaan", 1, 3, 2,
                        help="Turunkan ke 1 kalau sering muncul error 429 (terlalu banyak permintaan).")

voice = SUARA[nama_suara]
style = ", ".join(x for x in [GAYA[nama_gaya], KECEPATAN[nama_kecepatan]] if x)

if st.button("🔊 Dengarkan contoh suara"):
    api_key = ambil_api_key()
    pertama = next((a for a in adegan if not a["gagal"]), None)
    if not api_key:
        st.error("GEMINI_API_KEY belum dipasang di Streamlit Secrets.")
    elif not pertama:
        st.warning("Pilih naskah dulu.")
    else:
        cuplikan = pecah_teks(pertama["narasi"], 220)[0]
        with st.spinner("Membuat contoh suara..."):
            try:
                client = genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1beta", timeout=TIMEOUT_MS))
                if not hasattr(client, "interactions"):
                    raise RuntimeError("Versi google-genai terlalu lama. Pasang google-genai>=2.25.0.")
                pcm, _ = panggil_tts(client, cuplikan, voice, style, [], set())
                audio, ext = encode_audio(pcm)
                st.audio(audio, format=MIME[ext])
            except Exception as e:
                st.error(str(e))

if st.button("🔍 Cek model suara yang tersedia"):
    api_key = ambil_api_key()
    if not api_key:
        st.error("GEMINI_API_KEY belum dipasang di Streamlit Secrets.")
    else:
        try:
            c = genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1beta"))
            nama = sorted(m.name for m in c.models.list() if "tts" in (m.name or "").lower())
            if nama:
                st.write(nama)
            else:
                st.warning("Tidak ada model TTS untuk API key ini.")
        except Exception as e:
            st.error(str(e))

# ---------- 3. BUAT SUARA ----------
st.subheader("3. Buat suara")
if st.button("🎙️ BUAT SUARA (MP3)", use_container_width=True, disabled=sedang_jalan):
    api_key = ambil_api_key()
    if not api_key:
        st.error("GEMINI_API_KEY belum dipasang di Streamlit Secrets.")
    elif not any(not a["gagal"] for a in adegan):
        st.warning("Pilih atau upload naskah yang berisi narasi terlebih dahulu.")
    else:
        baru = mulai_job(api_key, {
            "judul": judul_cerita, "adegan": adegan, "voice": voice,
            "style": style, "paralel": paralel,
        })
        st.query_params["vjid"] = baru
        st.rerun()


@st.fragment(run_every=3)
def panel_status(vjid):
    j = ambil_job(vjid)
    if not j:
        return
    if j["status"] != "running":
        st.rerun()
        return
    st.progress(min(max(j["progress"], 0.0), 1.0), text=j["pesan"])
    st.caption(
        f"Sudah berjalan {int(time.time() - j['dibuat'])} detik. Kakak boleh keluar dari halaman ini; "
        "proses tetap jalan. Buka lagi link yang sama (jangan hapus ?vjid=...) "
        "atau pilih dari Riwayat suara di bawah."
    )


def baca_file(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except Exception:
        return None


def tampil_hasil(vjid, job):
    m = job["hasil"]
    folder = folder_job(vjid)
    ext = m.get("format", "mp3")
    st.header("🎧 Hasil Voice Engine")
    st.caption(f"Suara: {m['suara']} • Model: {m['model']} • Durasi: {m['total_detik']:.0f} detik")

    if ext != "mp3":
        st.warning("Encoder MP3 tidak tersedia di server, jadi hasilnya disimpan sebagai WAV. "
                   "Tambahkan lameenc ke requirements.txt untuk mendapatkan MP3.")
    if m.get("adegan_gagal"):
        st.warning("Adegan yang gagal diubah menjadi suara: "
                   + ", ".join(map(str, m["adegan_gagal"])) + ". Buat ulang untuk melengkapinya.")
        if job.get("detail"):
            with st.expander("Detail kesalahan"):
                for d in job["detail"]:
                    st.write(d)

    penuh = baca_file(os.path.join(folder, m["file_gabungan"]))
    if penuh is None:
        st.error("File audio sudah tidak ada di server (server dimulai ulang). Silakan buat ulang.")
        return

    st.markdown("### Narasi lengkap")
    st.audio(penuh, format=MIME.get(ext, "audio/mpeg"))

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            f"⬇️ Download narasi lengkap ({ext.upper()})", data=penuh,
            file_name=m["file_gabungan"], mime=MIME.get(ext, "audio/mpeg"),
            use_container_width=True,
        )
    with d2:
        paket = baca_file(os.path.join(folder, "armn_voice.zip"))
        if paket:
            st.download_button(
                "⬇️ Download semua (ZIP: per adegan + manifest)", data=paket,
                file_name="armn_voice.zip", mime="application/zip",
                use_container_width=True,
            )

    st.download_button(
        "⬇️ Download manifest (armn_voice.json) untuk tahap video",
        data=json.dumps(m, ensure_ascii=False, indent=2),
        file_name="armn_voice.json", mime="application/json",
        use_container_width=True,
    )

    if st.toggle("Tampilkan pemutar tiap adegan"):
        for e in m["adegan"]:
            with st.expander(f"Adegan {e['nomor']} • {e['durasi_detik']:.1f} detik"):
                st.write(e["narasi"])
                audio = baca_file(os.path.join(folder, e["file"]))
                if audio:
                    st.audio(audio, format=MIME.get(ext, "audio/mpeg"))


if job:
    st.markdown("---")
    if job["status"] == "running":
        st.subheader(f"⏳ Sedang dibuat: {job.get('judul', '')}")
        panel_status(vjid)
    elif job["status"] == "error":
        st.error(job.get("error") or "Terjadi kesalahan pada Voice Engine.")
        if job.get("detail"):
            with st.expander("Detail kesalahan"):
                for d in job["detail"]:
                    st.write(d)
    elif job.get("hasil"):
        tampil_hasil(vjid, job)

# ---------- RIWAYAT ----------
daftar_r = riwayat_suara()
if daftar_r:
    st.markdown("---")
    with st.expander("📂 Riwayat suara"):
        for waktu, rid, rj in daftar_r:
            status = {"running": "⏳", "done": "✅", "error": "⚠️"}.get(rj.get("status"), "")
            label = f"{status} {rj.get('judul', '(tanpa judul)')} • {time.strftime('%d/%m %H:%M', time.localtime(waktu))}"
            if st.button(label, key=f"riwayat_{rid}", use_container_width=True):
                st.query_params["vjid"] = rid
                st.rerun()
