import json
import os
import re
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

import streamlit as st
from google import genai
from google.genai import errors, types

st.set_page_config(page_title="ARMN AI", page_icon="🎬", layout="wide")

# ==========================================
# PENGATURAN
# ==========================================
MODELS_GEMINI = [
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
]
TIMEOUT_MS = 120_000          # batas tunggu 1 panggilan (milidetik)
MAKS_PARALEL = 4              # jumlah adegan yang ditulis bersamaan
DETIK_PER_ADEGAN = 30

SAVE_DIR = os.path.join(tempfile.gettempdir(), "armn_jobs")
os.makedirs(SAVE_DIR, exist_ok=True)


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
    return os.path.join(SAVE_DIR, f"{jid}.json")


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
        # tidak ada di memori = server sempat dimulai ulang
        job["status"] = "error"
        job["error"] = "Proses terputus karena server dimulai ulang. Silakan buat ulang."
    return job


def riwayat(maks=5):
    hasil = []
    try:
        for fn in os.listdir(SAVE_DIR):
            if fn.endswith(".json"):
                fp = os.path.join(SAVE_DIR, fn)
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


# ==========================================
# MESIN GEMINI (fallback model, JSON langsung, tanpa thinking)
# ==========================================
def _str(desc=""):
    return {"type": "string"}


SKEMA_KERANGKA = {
    "type": "object",
    "properties": {
        "judul_youtube": {"type": "string"},
        "deskripsi": {"type": "string"},
        "hook": {"type": "string"},
        "penutup": {"type": "string"},
        "adegan": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"ringkasan": {"type": "string"}},
                "required": ["ringkasan"],
            },
        },
    },
    "required": ["judul_youtube", "deskripsi", "hook", "penutup", "adegan"],
}

SKEMA_ADEGAN = {
    "type": "object",
    "properties": {
        "narasi": {"type": "string"},
        "visual": {"type": "string"},
        "prompt_gambar": {"type": "string"},
        "gerakan_kamera": {"type": "string"},
    },
    "required": ["narasi", "visual", "prompt_gambar", "gerakan_kamera"],
}


def baca_json(teks):
    teks = re.sub(r"^```(?:json)?\s*|\s*```$", "", teks.strip()).strip()
    try:
        return json.loads(teks, strict=False)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", teks, re.S)
        if m:
            return json.loads(m.group(0), strict=False)
        raise


def _sekali(client, model, prompt, pakai_thinking, schema):
    cfg = dict(
        response_mime_type="application/json",
        http_options=types.HttpOptions(timeout=TIMEOUT_MS),
    )
    if pakai_thinking:
        cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    if schema:
        cfg["response_schema"] = schema
    resp = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(**cfg),
    )
    teks = (resp.text or "").strip()
    if not teks:
        alasan = ""
        try:
            alasan = str(resp.candidates[0].finish_reason)
        except Exception:
            pass
        raise ValueError(f"Model tidak menghasilkan teks. {alasan}")
    return baca_json(teks)


def panggil_json(client, prompt, daftar_error, model_buruk, schema=None):
    # urutan percobaan: (thinking dimatikan, pakai schema) -> turun bertahap bila ditolak (400)
    varian = [(True, True), (False, True), (False, False)] if schema else [(True, False), (False, False)]
    for model in MODELS_GEMINI:
        if model in model_buruk:
            continue
        for pakai_thinking, pakai_schema in varian:
            ganti_varian = False
            for percobaan in range(2):
                try:
                    data = _sekali(client, model, prompt, pakai_thinking, schema if pakai_schema else None)
                    return data, model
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
            if not ganti_varian:
                break
    raise RuntimeError("Semua model Gemini gagal digunakan.")


# ==========================================
# PROMPT
# ==========================================
def prompt_kerangka(p, n):
    return f"""
Kamu adalah penulis dokumenter profesional untuk ARMN AI.

Buat KERANGKA video berdasarkan:
JUDUL: {p['judul']}
KATEGORI: {p['kategori']}
DURASI: {p['durasi']}
GAYA: {p['gaya']}
PENONTON: {p['target']}
ARAHAN: {p['catatan']}

ATURAN:
1. Bahasa Indonesia alami.
2. Jangan mengarang fakta sejarah. Pisahkan fakta dan legenda.
3. Alur mengalir: pembukaan menarik sampai kesimpulan kuat.
4. Buat tepat {n} adegan, tiap adegan sekitar {DETIK_PER_ADEGAN} detik.

FORMAT JSON:
{{
  "judul_youtube": "...",
  "deskripsi": "...",
  "hook": "kalimat pembuka yang kuat",
  "penutup": "kalimat penutup yang kuat",
  "adegan": [
    {{"ringkasan": "isi inti adegan 1 dalam 1-2 kalimat"}}
  ]
}}

Keluarkan JSON saja.
"""


def prompt_adegan(p, kerangka, i):
    adegan = kerangka["adegan"]
    total = len(adegan)
    daftar = "\n".join(f"{k + 1}. {a.get('ringkasan', '')}" for k, a in enumerate(adegan))
    tambahan = ""
    if i == 0:
        tambahan += f"Mulai narasi dengan hook ini (boleh diperhalus): {kerangka.get('hook', '')}\n"
    if i == total - 1:
        tambahan += f"Akhiri dengan penutup kuat ini (boleh diperhalus): {kerangka.get('penutup', '')}\n"
    return f"""
Kamu adalah penulis dokumenter profesional untuk ARMN AI.

JUDUL: {p['judul']}
GAYA: {p['gaya']}
PENONTON: {p['target']}
ARAHAN: {p['catatan']}

KERANGKA LENGKAP:
{daftar}

Tulis HANYA adegan {i + 1} dari {total}:
{adegan[i].get('ringkasan', '')}
{tambahan}
ATURAN:
1. Bahasa Indonesia alami, mengalir, nyambung dengan adegan sebelum dan sesudahnya.
2. Jangan mengarang fakta sejarah. Jangan mengulang isi adegan lain.
3. Narasi sekitar 70-80 kata (kira-kira {DETIK_PER_ADEGAN} detik dibaca).
4. Jika mengutip ayat Al-Qur'an atau hadis, kutip hanya yang kamu yakin benar dan sebutkan sumbernya. Jika ragu, ceritakan maknanya saja tanpa mengutip.
5. Hindari tanda kutip ganda di dalam narasi; gunakan tanda kutip tunggal.

FORMAT JSON:
{{
  "narasi": "...",
  "visual": "deskripsi visual adegan",
  "prompt_gambar": "prompt detail untuk generator gambar, bahasa Inggris, gaya sinematik",
  "gerakan_kamera": "..."
}}

Keluarkan JSON saja.
"""


# ==========================================
# PROSES LATAR BELAKANG
# ==========================================
def fmt_waktu(detik):
    return f"{detik // 60:02d}:{detik % 60:02d}"


def jalankan_job(jid, api_key, p):
    daftar_error = []
    model_buruk = set()
    model_dipakai = set()
    try:
        client = genai.Client(api_key=api_key)
        n = max(2, int(p["durasi"].split()[0]) * 2)

        update_job(jid, pesan="Menyusun kerangka cerita...", progress=0.05)
        kerangka, m = panggil_json(client, prompt_kerangka(p, n), daftar_error, model_buruk, SKEMA_KERANGKA)
        model_dipakai.add(m)

        adegan_k = kerangka.get("adegan") or []
        if not adegan_k:
            raise RuntimeError("Kerangka cerita kosong.")
        kerangka["adegan"] = [
            a if isinstance(a, dict) else {"ringkasan": str(a)} for a in adegan_k
        ]
        total = len(kerangka["adegan"])

        hasil_adegan = [None] * total
        gagal = []
        update_job(jid, pesan=f"Menulis {total} adegan secara bersamaan...", progress=0.15)

        def kerja(i):
            return panggil_json(client, prompt_adegan(p, kerangka, i), daftar_error, model_buruk, SKEMA_ADEGAN)

        selesai = 0
        with ThreadPoolExecutor(max_workers=MAKS_PARALEL) as ex:
            futures = {ex.submit(kerja, i): i for i in range(total)}
            for f in as_completed(futures):
                i = futures[f]
                try:
                    data, m = f.result()
                    hasil_adegan[i] = data
                    model_dipakai.add(m)
                except Exception:
                    gagal.append(i + 1)
                selesai += 1
                update_job(
                    jid,
                    pesan=f"Adegan selesai: {selesai} dari {total}",
                    progress=0.15 + 0.8 * selesai / total,
                )

        if gagal:
            update_job(jid, pesan="Mengulang adegan yang gagal...")
            for nomor in list(gagal):
                try:
                    data, m = kerja(nomor - 1)
                    hasil_adegan[nomor - 1] = data
                    model_dipakai.add(m)
                    gagal.remove(nomor)
                except Exception:
                    pass

        if len(gagal) == total:
            raise RuntimeError("Semua adegan gagal dibuat.")

        adegan = []
        for i, a in enumerate(hasil_adegan):
            mulai = i * DETIK_PER_ADEGAN
            akhir = (i + 1) * DETIK_PER_ADEGAN
            a = a if isinstance(a, dict) else {}
            adegan.append({
                "nomor": i + 1,
                "durasi": f"{fmt_waktu(mulai)}-{fmt_waktu(akhir)}",
                "narasi": a.get("narasi", "[Adegan ini gagal dibuat. Silakan buat ulang.]"),
                "visual": a.get("visual", ""),
                "prompt_gambar": a.get("prompt_gambar", ""),
                "gerakan_kamera": a.get("gerakan_kamera", ""),
            })

        hasil = {
            "judul_youtube": kerangka.get("judul_youtube", p["judul"]),
            "deskripsi": kerangka.get("deskripsi", ""),
            "hook": kerangka.get("hook", ""),
            "narasi": "\n\n".join(a["narasi"] for a in adegan),
            "adegan": adegan,
            "penutup": kerangka.get("penutup", ""),
        }
        update_job(
            jid,
            status="done",
            progress=1.0,
            pesan="Selesai",
            hasil=hasil,
            model=", ".join(sorted(model_dipakai)),
            gagal=sorted(gagal),
            detail=daftar_error[-8:],
        )
    except Exception as e:
        update_job(
            jid,
            status="error",
            error=str(e),
            detail=daftar_error[-8:],
        )


def mulai_job(api_key, params):
    jid = uuid.uuid4().hex[:12]
    with STORE["lock"]:
        STORE["jobs"][jid] = {
            "id": jid,
            "status": "running",
            "progress": 0.0,
            "pesan": "Memulai...",
            "judul": params["judul"],
            "dibuat": time.time(),
            "hasil": None,
            "model": "",
            "error": "",
            "detail": [],
            "gagal": [],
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

st.title("🎬 ARMN AI")
st.caption("AI STORYTELLING STUDIO")
st.markdown("---")

jid = bersihkan_id(st.query_params.get("jid", ""))
job = ambil_job(jid)
sedang_jalan = bool(job and job["status"] == "running")

st.subheader("Buat cerita baru")

judul = st.text_input("Judul atau topik cerita", placeholder="Contoh: Kisah Thomas Edison")

kategori = st.selectbox("Kategori konten", [
    "Sejarah dan motivasi", "Dokumenter sejarah", "Kisah inspiratif",
    "Edukasi", "Sejarah Islam", "Sains dan teknologi",
])

durasi = st.select_slider(
    "Durasi video",
    options=["1 menit", "3 menit", "5 menit", "8 menit", "10 menit"],
    value="3 menit",
)

gaya = st.selectbox("Gaya narasi", [
    "Cinematic dan emosional", "Dokumenter profesional", "Misterius dan menegangkan",
    "Hangat dan inspiratif", "Santai dan mudah dipahami",
])

target = st.selectbox("Target penonton", [
    "Penonton umum", "Remaja dan pelajar", "Pecinta sejarah", "Pecinta ilmu pengetahuan",
])

catatan = st.text_area(
    "Arahan tambahan (opsional)",
    placeholder="Contoh: Utamakan fakta sejarah dan berikan pelajaran kehidupan.",
)

if st.button("✨ GENERATE STORY", use_container_width=True, disabled=sedang_jalan):
    api_key = ambil_api_key()
    if not judul.strip():
        st.warning("Masukkan judul cerita terlebih dahulu.")
    elif not api_key:
        st.error("GEMINI_API_KEY belum dipasang di Streamlit Secrets.")
    else:
        baru = mulai_job(api_key, {
            "judul": judul.strip(), "kategori": kategori, "durasi": durasi,
            "gaya": gaya, "target": target, "catatan": catatan,
        })
        st.query_params["jid"] = baru
        st.rerun()


@st.fragment(run_every=3)
def panel_status(jid):
    job = ambil_job(jid)
    if not job:
        return
    if job["status"] != "running":
        st.rerun()  # tampilkan hasil
        return
    st.progress(min(max(job["progress"], 0.0), 1.0), text=job["pesan"])
    lama = int(time.time() - job["dibuat"])
    st.caption(
        f"Sudah berjalan {lama} detik. Kakak boleh keluar dari halaman ini; "
        "proses tetap jalan. Buka lagi link yang sama (jangan hapus ?jid=...) "
        "atau pilih dari Riwayat di bawah."
    )


def tampil_hasil(job):
    data = job["hasil"]
    st.header("📖 Hasil ARMN AI")
    st.caption("AI Engine: " + (job.get("model") or "Tidak diketahui"))

    if job.get("gagal"):
        st.warning(
            "Adegan yang gagal dibuat: "
            + ", ".join(str(x) for x in job["gagal"])
            + ". Buat ulang untuk melengkapinya."
        )
        if job.get("detail"):
            with st.expander("Detail kesalahan"):
                for d in job["detail"]:
                    st.write(d)

    st.subheader(data["judul_youtube"])

    st.markdown("### Hook")
    st.write(data["hook"])

    st.markdown("### Narasi")
    st.write(data["narasi"])

    st.markdown("### Adegan Animasi")
    for a in data["adegan"]:
        with st.expander(f"Adegan {a['nomor']} | {a['durasi']}"):
            st.write("**Narasi:**")
            st.write(a["narasi"])
            st.write("**Visual:**")
            st.write(a["visual"])
            st.write("**Prompt Gambar:**")
            st.code(a["prompt_gambar"], language="text")
            st.write("**Gerakan Kamera:**")
            st.write(a["gerakan_kamera"])

    st.markdown("### Deskripsi YouTube")
    st.write(data["deskripsi"])

    st.markdown("### Penutup")
    st.write(data["penutup"])

    st.download_button(
        "⬇️ Download hasil Story Engine",
        data=json.dumps(data, ensure_ascii=False, indent=2),
        file_name="armn_story.json",
        mime="application/json",
        use_container_width=True,
    )


if job:
    st.markdown("---")
    if job["status"] == "running":
        st.subheader(f"⏳ Sedang dibuat: {job.get('judul', '')}")
        panel_status(jid)
    elif job["status"] == "error":
        st.error(job.get("error") or "Terjadi kesalahan pada ARMN AI.")
        if job.get("detail"):
            with st.expander("Detail kesalahan"):
                for d in job["detail"]:
                    st.write(d)
    elif job.get("hasil"):
        tampil_hasil(job)

# ==========================================
# RIWAYAT
# ==========================================
daftar = riwayat()
if daftar:
    st.markdown("---")
    with st.expander("📂 Riwayat cerita"):
        for waktu, rid, rj in daftar:
            status = {"running": "⏳", "done": "✅", "error": "⚠️"}.get(rj.get("status"), "")
            label = f"{status} {rj.get('judul', '(tanpa judul)')} • {time.strftime('%d/%m %H:%M', time.localtime(waktu))}"
            if st.button(label, key=f"riwayat_{rid}", use_container_width=True):
                st.query_params["jid"] = rid
                st.rerun()
