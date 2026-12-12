import base64
import io
import json
import os
import re
import tempfile
import threading
import time
import uuid
import zipfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import streamlit as st
from google import genai
from google.genai import errors, types
from PIL import Image

st.set_page_config(page_title="ARMN AI - Visual Engine", page_icon="🖼️", layout="wide")

# ==========================================
# PENGATURAN
# ==========================================
MODEL_PILIHAN = {
    "Terbaik (Nano Banana 3)": [
        "gemini-nano-banana-3", "gemini-nano-banana-2.1",
        "gemini-3.1-flash-image", "gemini-3.1-flash-lite-image",
    ],
    "Seimbang (Nano Banana 2.1)": [
        "gemini-nano-banana-2.1", "gemini-3.1-flash-image", "gemini-3.1-flash-lite-image",
    ],
    "Hemat dan cepat (Nano Banana 2 Lite)": [
        "gemini-3.1-flash-lite-image", "gemini-3.1-flash-image",
    ],
}

GAYA_VISUAL = {
    "Sinematik realistis": "cinematic historical documentary still, photorealistic, dramatic lighting, rich atmosphere, shallow depth of field",
    "Lukisan digital epik": "epic digital painting, detailed concept art, painterly brushwork, dramatic golden light",
    "Ilustrasi komik (motion comic)": "graphic novel illustration, bold ink outlines, rich colors, comic book panel style, dynamic composition",
    "Lukisan cat minyak klasik": "classical oil painting, museum quality, warm earthy tones, chiaroscuro lighting",
    "Ilustrasi hangat ala buku cerita": "warm storybook illustration, soft colors, gentle lighting, hand-painted look",
}

TIMEOUT_MS = 60_000  # Batas waktu satu permintaan gambar (60 detik).
ASPEK = "16:9"

ATURAN_UMUM = "16:9 widescreen composition. No text, no letters, no captions, no watermark, no logo."
ATURAN_WAJAH = (
    "Do not show the faces of prophets, companions of the Prophet, or religious figures: "
    "depict them as silhouettes, from behind, or far away."
)

STORY_DIR = os.path.join(tempfile.gettempdir(), "armn_jobs")
VISUAL_DIR = os.path.join(tempfile.gettempdir(), "armn_visual")
os.makedirs(VISUAL_DIR, exist_ok=True)


class GambarKosong(Exception):
    """Model tidak mengembalikan gambar (biasanya diblokir filter keamanan)."""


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
    return os.path.join(VISUAL_DIR, f"{jid}.json")


def folder_job(jid):
    return os.path.join(VISUAL_DIR, f"gambar_{jid}")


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


def muat_ke_memori(jid):
    with STORE["lock"]:
        if jid in STORE["jobs"]:
            return
    try:
        with open(path_job(jid), encoding="utf-8") as f:
            job = json.load(f)
    except Exception:
        return
    with STORE["lock"]:
        STORE["jobs"].setdefault(jid, job)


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
# NASKAH DAN PROMPT
# ==========================================
def siapkan_adegan(data):
    hasil = []
    for a in data.get("adegan") or []:
        if not isinstance(a, dict):
            continue
        narasi = str(a.get("narasi") or "").strip()
        item = {
            "nomor": len(hasil) + 1,
            "prompt_gambar": str(a.get("prompt_gambar") or "").strip(),
            "visual": str(a.get("visual") or "").strip(),
            "narasi": narasi,
        }
        gagal = narasi.startswith("[Adegan ini gagal")
        item["ada"] = bool(item["prompt_gambar"] or item["visual"] or (narasi and not gagal))
        hasil.append(item)
    return hasil


def bangun_prompt(item, gaya, hindari_wajah, utama=True):
    if utama:
        isi = item.get("prompt_gambar") or item.get("visual")
    else:
        isi = item.get("visual") or item.get("prompt_gambar")
    isi = isi or str(item.get("narasi", ""))[:300]
    bagian = [isi.strip(), f"Style: {gaya}.", ATURAN_UMUM]
    if hindari_wajah:
        bagian.append(ATURAN_WAJAH)
    return " ".join(bagian)


# ==========================================
# MESIN GAMBAR (fallback model, ulang otomatis)
# ==========================================
def panggil_gambar(client, prompt, daftar_model, ukuran, daftar_error, model_buruk):
    for model in daftar_model:
        if model in model_buruk:
            continue
        for pakai_ukuran in ([True, False] if ukuran else [False]):
            fmt = {"type": "image", "aspect_ratio": ASPEK}
            if pakai_ukuran:
                fmt["image_size"] = ukuran
            ganti_varian = False
            for percobaan in range(2):
                try:
                    it = client.interactions.create(model=model, input=prompt, response_format=fmt)
                    out = getattr(it, "output_image", None)
                    if not out or not out.data:
                        raise GambarKosong("Model tidak mengembalikan gambar (mungkin diblokir filter keamanan).")
                    return base64.b64decode(out.data), model
                except GambarKosong as e:
                    daftar_error.append(f"{model}: {e}")
                    raise
                except errors.APIError as e:
                    daftar_error.append(f"{model}: {e.code} {e.message}")
                    if e.code in (401, 403):
                        raise RuntimeError("API key ditolak. Periksa GEMINI_API_KEY di Secrets.")
                    if e.code == 400:
                        ganti_varian = True
                        break
                    if e.code == 404:
                        model_buruk.add(model)
                        break
                    time.sleep(2 * (percobaan + 1))
                except Exception as e:
                    daftar_error.append(f"{model}: {e}")
                    time.sleep(2)
            if not ganti_varian:
                break
    ringkasan = " | ".join(str(x) for x in daftar_error[-3:])
    pesan = "Semua model gambar gagal digunakan."
    if ringkasan:
        pesan += " Kesalahan terakhir: " + ringkasan
    raise RuntimeError(pesan)


def buat_gambar_adegan(client, item, setelan, daftar_error, model_buruk):
    kandidat = []
    for utama in (True, False):
        pr = bangun_prompt(item, setelan["gaya"], setelan["hindari_wajah"], utama)
        if pr not in kandidat:
            kandidat.append(pr)
    terakhir = None
    for pr in kandidat:
        try:
            return panggil_gambar(client, pr, setelan["models"], setelan["ukuran"], daftar_error, model_buruk)
        except GambarKosong as e:
            terakhir = e
    raise RuntimeError(str(terakhir) if terakhir else "Gambar gagal dibuat.")


def simpan_jpeg(data, path):
    im = Image.open(io.BytesIO(data)).convert("RGB")
    im.save(path, "JPEG", quality=92)
    return list(im.size)


def tulis_paket(folder, manifest):
    with open(os.path.join(folder, "armn_visual.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    with zipfile.ZipFile(os.path.join(folder, "armn_visual.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(folder, "armn_visual.json"), "armn_visual.json")
        for e in manifest["gambar"]:
            if e.get("file"):
                z.write(os.path.join(folder, e["file"]), f"gambar/{e['file']}")


def buat_klien(api_key):
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1beta", timeout=TIMEOUT_MS))
    if not hasattr(client, "interactions"):
        raise RuntimeError("Versi google-genai terlalu lama. Pasang google-genai>=2.25.0 di requirements.txt.")
    return client


# ==========================================
# PROSES LATAR BELAKANG
# ==========================================
def jalankan_job(jid, api_key, p):
    daftar_error = []
    model_buruk = set()
    model_dipakai = set()
    try:
        client = buat_klien(api_key)
        setelan = p["setelan"]
        semua = p["adegan"]
        adegan = [a for a in semua if a["ada"]]
        total = len(adegan)
        if not total:
            raise RuntimeError("Tidak ada deskripsi gambar yang bisa dipakai.")

        folder = folder_job(jid)
        os.makedirs(folder, exist_ok=True)

        hasil = {}
        gagal = []
        detail_gagal = {}
        selesai = 0
        update_job(
            jid,
            pesan=f"Menyiapkan {total} ilustrasi...",
            progress=0.03,
            detail=[],
        )

        def kerja(a):
            nomor = a["nomor"]
            update_job(
                jid,
                pesan=f"Sedang membuat ilustrasi adegan {nomor} dari {total}...",
                detail=daftar_error[-4:],
            )
            data, model = buat_gambar_adegan(
                client, a, setelan, daftar_error, model_buruk
            )
            nama = f"adegan_{nomor:02d}.jpg"
            ukuran_px = simpan_jpeg(data, os.path.join(folder, nama))
            return nomor, nama, model, ukuran_px

        with ThreadPoolExecutor(max_workers=p["paralel"]) as ex:
            futures = {ex.submit(kerja, a): a["nomor"] for a in adegan}
            menunggu = set(futures)
            while menunggu:
                selesai_now, menunggu = wait(menunggu, timeout=5, return_when=FIRST_COMPLETED)
                update_job(jid, detail=daftar_error[-4:])
                for f in selesai_now:
                    nomor = futures[f]
                    try:
                        n, nama, model, ukuran_px = f.result()
                        hasil[n] = (nama, model, ukuran_px)
                        model_dipakai.add(model)
                    except Exception as exc:
                        gagal.append(nomor)
                        detail_gagal[nomor] = str(exc)
                    selesai += 1
                    update_job(
                        jid,
                        pesan=f"Ilustrasi selesai: {selesai} dari {total}",
                        progress=0.03 + 0.92 * selesai / total,
                    )

        if gagal:
            update_job(
                jid,
                pesan=f"Mengulang {len(gagal)} ilustrasi yang gagal (satu kali)...",
                detail=daftar_error[-6:],
            )
            peta = {a["nomor"]: a for a in adegan}
            for nomor in list(gagal):
                try:
                    n, nama, model, ukuran_px = kerja(peta[nomor])
                    hasil[n] = (nama, model, ukuran_px)
                    model_dipakai.add(model)
                    gagal.remove(nomor)
                    detail_gagal.pop(nomor, None)
                except Exception as exc:
                    detail_gagal[nomor] = str(exc)

        if not hasil:
            rincian = " | ".join(
                f"Adegan {n}: {pesan}" for n, pesan in sorted(detail_gagal.items())
            )
            raise RuntimeError(
                "Semua ilustrasi gagal dibuat."
                + (f" Rincian: {rincian}" if rincian else "")
            )

        entri = []
        for a in semua:
            n = a["nomor"]
            e = {
                "nomor": n, "file": None, "model": "", "ukuran_px": [],
                "prompt_gambar": a["prompt_gambar"], "visual": a["visual"], "narasi": a["narasi"],
            }
            if n in hasil:
                e["file"], e["model"], e["ukuran_px"] = hasil[n]
            entri.append(e)

        manifest = {
            "judul": p["judul"],
            "gaya": setelan["gaya"],
            "ukuran": setelan["ukuran"],
            "aspek": ASPEK,
            "model": ", ".join(sorted(model_dipakai)),
            "gambar": entri,
            "gagal": sorted(gagal),
        }
        tulis_paket(folder, manifest)
        ringkasan_gagal = [
            f"Adegan {n}: {detail_gagal.get(n, 'Gagal dibuat.')}"
            for n in sorted(gagal)
        ]
        update_job(
            jid,
            status="done",
            progress=1.0,
            pesan="Selesai",
            hasil=manifest,
            detail=(daftar_error[-6:] + ringkasan_gagal)[-10:],
        )
    except Exception as e:
        update_job(jid, status="error", error=str(e), detail=daftar_error[-8:])


def mulai_job(api_key, params):
    jid = uuid.uuid4().hex[:12]
    with STORE["lock"]:
        STORE["jobs"][jid] = {
            "id": jid, "status": "running", "progress": 0.0, "pesan": "Memulai...",
            "judul": params["judul"], "dibuat": time.time(), "setelan": params["setelan"],
            "hasil": None, "error": "", "detail": [],
        }
    simpan_job(jid)
    threading.Thread(target=jalankan_job, args=(jid, api_key, params), daemon=True).start()
    return jid


def buat_ulang(jid, nomor, api_key):
    """Buat ulang satu ilustrasi (sinkron) lalu perbarui file, manifest, dan ZIP."""
    muat_ke_memori(jid)
    job = ambil_job(jid)
    setelan = job["setelan"]
    manifest = job["hasil"]
    e = next(x for x in manifest["gambar"] if x["nomor"] == nomor)
    item = {"nomor": nomor, "prompt_gambar": e["prompt_gambar"], "visual": e["visual"], "narasi": e.get("narasi", "")}
    client = buat_klien(api_key)
    data, model = buat_gambar_adegan(client, item, setelan, [], set())
    folder = folder_job(jid)
    nama = f"adegan_{nomor:02d}.jpg"
    e["ukuran_px"] = simpan_jpeg(data, os.path.join(folder, nama))
    e["file"], e["model"] = nama, model
    manifest["gagal"] = [x for x in manifest.get("gagal", []) if x != nomor]
    tulis_paket(folder, manifest)
    update_job(jid, hasil=manifest)
    return model


def ambil_api_key():
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        return ""


def baca_file(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except Exception:
        return None


# ===== TAMPILAN =====
st.markdown(""" <style> #MainMenu, footer, .stAppDeployButton, div[class*="viewerBadge"] { visibility: hidden !important; display: none !important; } .stApp { background: #0b1726; color: white; } .block-container { max-width: 1100px; padding-top: 2rem; } h1, h2, h3, p, label { color: white !important; } div.stButton > button { background: #087a55; color: white; border: none; border-radius: 10px; height: 48px; font-weight: bold; } div.stButton > button:hover { background: #0a9b6b; color: white; } div.stButton > button:disabled { background: #3a4a5a; color: #aaa; } </style> """, unsafe_allow_html=True)

st.title("🖼️ ARMN AI: Visual Engine")
st.caption("TAHAP 3: ADEGAN MENJADI ILUSTRASI")
st.markdown("---")

ijid = bersihkan_id(st.query_params.get("ijid", ""))
job = ambil_job(ijid)
sedang_jalan = bool(job and job["status"] == "running")

# ---------- 1. NASKAH ----------
st.subheader("1. Naskah")
sumber = st.radio(
    "Sumber naskah",
    ["Dari Story Engine (hasil terakhir)", "Upload armn_story.json atau armn_voice.json"],
    horizontal=True,
)

data = None
if sumber.startswith("Dari"):
    daftar = daftar_job(STORY_DIR, 10, hanya_selesai=True)
    if not daftar:
        st.info("Belum ada hasil Story Engine di server ini. Buat cerita dulu di halaman utama, atau upload file JSON.")
    else:
        label = [
            f"{j.get('judul', '(tanpa judul)')} • {time.strftime('%d/%m %H:%M', time.localtime(w))}"
            for w, _, j in daftar
        ]
        idx = st.selectbox("Pilih cerita", list(range(len(daftar))), format_func=lambda i: label[i])
        data = daftar[idx][2]["hasil"]
else:
    up = st.file_uploader("Upload file JSON", type=["json"])
    if up:
        try:
            data = json.load(up)
        except Exception:
            st.error("File JSON tidak bisa dibaca.")

adegan = siapkan_adegan(data) if isinstance(data, dict) else []
judul_cerita = ""
if isinstance(data, dict):
    judul_cerita = data.get("judul_youtube") or data.get("judul") or "Cerita ARMN AI"

if data is not None and not adegan:
    st.error("Tidak ada adegan di file ini.")
jumlah = sum(1 for a in adegan if a["ada"])
if adegan:
    st.success(f"{judul_cerita}: {len(adegan)} adegan, {jumlah} ilustrasi akan dibuat.")

# ---------- 2. PENGATURAN ----------
st.subheader("2. Gaya gambar")
c1, c2, c3 = st.columns(3)
with c1:
    nama_gaya = st.selectbox("Gaya visual", list(GAYA_VISUAL))
with c2:
    nama_model = st.selectbox("Kualitas dan biaya", list(MODEL_PILIHAN))
with c3:
    ukuran = st.selectbox("Ukuran gambar", ["2K", "1K"], help="2K lebih tajam untuk video 1080p, 1K lebih hemat.")

hindari_wajah = st.toggle(
    "Hindari wajah tokoh agama (siluet, dari belakang, atau jauh)",
    value=True,
    help="Disarankan untuk kisah Islami: nabi dan sahabat tidak digambarkan wajahnya.",
)
with st.expander("Pengaturan lanjutan"):
    paralel = st.slider(
        "Gambar dibuat bersamaan",
        1, 3, 1,
        help="Disarankan 1 agar permintaan API lebih stabil. Naikkan hanya jika akun/API mendukung permintaan paralel.",
    )

setelan = {
    "gaya": GAYA_VISUAL[nama_gaya],
    "models": MODEL_PILIHAN[nama_model],
    "ukuran": ukuran,
    "hindari_wajah": hindari_wajah,
}

if st.button("🔍 Cek model gambar yang tersedia"):
    api_key = ambil_api_key()
    if not api_key:
        st.error("GEMINI_API_KEY belum dipasang di Streamlit Secrets.")
    else:
        try:
            c = genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1beta"))
            nama = sorted(m.name for m in c.models.list() if "image" in (m.name or "").lower() or "banana" in (m.name or "").lower())
            if nama:
                st.write(nama)
            else:
                st.warning("Tidak ada model gambar untuk API key ini.")
        except Exception as e:
            st.error(str(e))

if st.button("🎨 Buat contoh gambar (adegan pertama)"):
    api_key = ambil_api_key()
    pertama = next((a for a in adegan if a["ada"]), None)
    if not api_key:
        st.error("GEMINI_API_KEY belum dipasang di Streamlit Secrets.")
    elif not pertama:
        st.warning("Pilih naskah dulu.")
    else:
        with st.spinner("Membuat contoh gambar..."):
            try:
                client = buat_klien(api_key)
                gambar, model = buat_gambar_adegan(client = buat_klien(api_key)
                gambar, model = buat_gambar_adegan(client, pertama, setelan, [], set())
                st.image(gambar, caption=f"Contoh adegan 1 • {model}")
            except Exception as e:
                st.error(str(e))

# ---------- 3. BUAT GAMBAR ----------
st.subheader("3. Buat ilustrasi")
if st.button("🖼️ BUAT SEMUA ILUSTRASI", use_container_width=True, disabled=sedang_jalan):
    api_key = ambil_api_key()
    if not api_key:
        st.error("GEMINI_API_KEY belum dipasang di Streamlit Secrets.")
    elif not jumlah:
        st.warning("Pilih atau upload naskah yang berisi adegan terlebih dahulu.")
    else:
        baru = mulai_job(api_key, {
            "judul": judul_cerita, "adegan": adegan, "setelan": setelan, "paralel": paralel,
        })
        st.query_params["ijid"] = baru
        st.rerun()


@st.fragment(run_every=3)
def panel_status(ijid):
    j = ambil_job(ijid)
    if not j:
        return
    if j["status"] != "running":
        st.rerun()
        return
    st.progress(min(max(j["progress"], 0.0), 1.0), text=j["pesan"])
    st.caption(
        f"Sudah berjalan {int(time.time() - j['dibuat'])} detik. Jika satu adegan sedang diproses, "
        "permintaan gambar dapat memerlukan waktu hingga sekitar 60 detik per percobaan. "
        "Kakak boleh keluar dari halaman ini; proses tetap berjalan selama server aktif. "
        "Buka lagi link yang sama (jangan hapus ?ijid=...) atau pilih dari Riwayat ilustrasi di bawah."
    )
    for d in (j.get("detail") or [])[-4:]:
        st.caption("Catatan: " + str(d)[:400])


def tampil_hasil(ijid, job):
    m = job["hasil"]
    folder = folder_job(ijid)
    st.header("🖼️ Hasil Visual Engine")
    st.caption(f"Model: {m['model']} • Gaya: {m['gaya'][:60]}...")

    if m.get("gagal"):
        st.warning("Ilustrasi yang gagal dibuat: " + ", ".join(map(str, m["gagal"])) + ". Gunakan tombol Ulangi di bawahnya.")
        if job.get("detail"):
            with st.expander("Detail kesalahan"):
                for d in job["detail"]:
                    st.write(d)

    paket = baca_file(os.path.join(folder, "armn_visual.zip"))
    if paket:
        st.download_button(
            "⬇️ Download semua (ZIP: gambar + manifest)", data=paket,
            file_name="armn_visual.zip", mime="application/zip", use_container_width=True,
        )
    st.download_button(
        "⬇️ Download manifest (armn_visual.json)",
        data=json.dumps(m, ensure_ascii=False, indent=2),
        file_name="armn_visual.json", mime="application/json", use_container_width=True,
    )

    for i in range(0, len(m["gambar"]), 2):
        kolom = st.columns(2)
        for k, e in zip(kolom, m["gambar"][i:i + 2]):
            with k:
                gambar = baca_file(os.path.join(folder, e["file"])) if e.get("file") else None
                if gambar:
                    st.image(gambar, caption=f"Adegan {e['nomor']}")
                elif e.get("file"):
                    st.error(f"File adegan {e['nomor']} sudah tidak ada di server.")
                else:
                    st.warning(f"Adegan {e['nomor']} belum ada gambarnya.")
                if st.button(f"🔄 Ulangi adegan {e['nomor']}", key=f"ulang_{ijid}_{e['nomor']}"):
                    api_key = ambil_api_key()
                    if not api_key:
                        st.error("GEMINI_API_KEY belum dipasang di Streamlit Secrets.")
                    else:
                        with st.spinner(f"Membuat ulang adegan {e['nomor']}..."):
                            try:
                                buat_ulang(ijid, e["nomor"], api_key)
                                st.rerun()
                            except Exception as err:
                                st.error(str(err))


if job:
    st.markdown("---")
    if job["status"] == "running":
        st.subheader(f"⏳ Sedang dibuat: {job.get('judul', '')}")
        panel_status(ijid)
    elif job["status"] == "error":
        st.error(job.get("error") or "Terjadi kesalahan pada Visual Engine.")
        if job.get("detail"):
            with st.expander("Detail kesalahan"):
                for d in job["detail"]:
                    st.write(d)
    elif job.get("hasil"):
        tampil_hasil(ijid, job)

# ---------- RIWAYAT ----------
daftar_r = daftar_job(VISUAL_DIR, 5)
if daftar_r:
    st.markdown("---")
    with st.expander("📂 Riwayat ilustrasi"):
        for waktu, rid, rj in daftar_r:
            status = {"running": "⏳", "done": "✅", "error": "⚠️"}.get(rj.get("status"), "")
            label = f"{status} {rj.get('judul', '(tanpa judul)')} • {time.strftime('%d/%m %H:%M', time.localtime(waktu))}"
            if st.button(label, key=f"riwayat_{rid}", use_container_width=True):
                st.query_params["ijid"] = rid
                st.rerun()
