
import streamlit as st
from google import genai
import json
import re

from google.genai import errors

# ==========================================
# ARMN AI - AUTO GEMINI ENGINE
# MESIN AI PUSAT
# ==========================================

MODELS_GEMINI = [
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite"
]


def auto_gemini_engine(client, prompt):

    daftar_error = []

    # Kode kesalahan yang memungkinkan fallback
    error_fallback = [
        404, 408, 429, 500, 502, 503, 504
    ]

    for model in MODELS_GEMINI:

        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt
            )

            if not response.text:
                raise ValueError(
                    f"{model} tidak menghasilkan teks."
                )

            return {
                "berhasil": True,
                "model": model,
                "response": response,
                "error": daftar_error
            }

        except errors.APIError as e:

            kode = e.code

            daftar_error.append({
                "model": model,
                "kode": kode,
                "pesan": e.message
            })

            # Coba model berikutnya
            if kode in error_fallback:
                continue

            # Kesalahan permanen
            return {
                "berhasil": False,
                "model": model,
                "response": None,
                "error": daftar_error
            }

        except Exception as e:

            daftar_error.append({
                "model": model,
                "kode": "UNKNOWN",
                "pesan": str(e)
            })

            continue

    return {
        "berhasil": False,
        "model": None,
        "response": None,
        "error": daftar_error
    }


# ==================================
# ARMN AI - STORY ENGINE
# TAHAP 1
# ==================================

st.set_page_config(
    page_title="ARMN AI",
    page_icon="🎬",
    layout="wide"
)

# TAMPILAN
st.markdown("""
<style>
.stApp {
    background: #0b1726;
    color: white;
}
.block-container {
    max-width: 1100px;
    padding-top: 2rem;
}
h1, h2, h3, p, label {
    color: white !important;
}
div.stButton > button {
    background: #087a55;
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: bold;
}
div.stButton > button:hover {
    background: #0a9b6b;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# HEADER
st.title("🎬 ARMN AI")
st.caption("AI STORYTELLING STUDIO")

st.markdown("---")

st.subheader("Buat cerita baru")

# INPUT JUDUL
judul = st.text_input(
    "Judul atau topik cerita",
    placeholder="Contoh: Kisah Thomas Edison"
)

# KATEGORI
kategori = st.selectbox(
    "Kategori konten",
    [
        "Sejarah dan motivasi",
        "Dokumenter sejarah",
        "Kisah inspiratif",
        "Edukasi",
        "Sejarah Islam",
        "Sains dan teknologi"
    ]
)

# DURASI
durasi = st.select_slider(
    "Durasi video",
    options=[
        "1 menit",
        "3 menit",
        "5 menit",
        "8 menit",
        "10 menit"
    ],
    value="8 menit"
)

# GAYA CERITA
gaya = st.selectbox(
    "Gaya narasi",
    [
        "Cinematic dan emosional",
        "Dokumenter profesional",
        "Misterius dan menegangkan",
        "Hangat dan inspiratif",
        "Santai dan mudah dipahami"
    ]
)

# TARGET
target = st.selectbox(
    "Target penonton",
    [
        "Penonton umum",
        "Remaja dan pelajar",
        "Pecinta sejarah",
        "Pecinta ilmu pengetahuan"
    ]
)

# CATATAN TAMBAHAN
catatan = st.text_area(
    "Arahan tambahan (opsional)",
    placeholder="Contoh: Utamakan fakta sejarah dan berikan pelajaran kehidupan."
)

# MESIN PEMBUAT CERITA
def buat_prompt():
    return f"""
Kamu adalah penulis dokumenter profesional
untuk ARMN AI.

Buat sebuah naskah video berdasarkan:

JUDUL: {judul}
KATEGORI: {kategori}
DURASI: {durasi}
GAYA: {gaya}
PENONTON: {target}
ARAHAN: {catatan}

ATURAN:
1. Gunakan bahasa Indonesia alami.
2. Buat pembukaan yang menarik.
3. Jangan mengarang fakta sejarah.
4. Pisahkan fakta dan legenda.
5. Buat cerita yang mengalir.
6. Buat adegan visual yang dapat diilustrasikan.
7. Jangan menyalin karya orang lain.
8. Akhiri dengan kesimpulan yang kuat.

HASIL HARUS DALAM FORMAT JSON:

{{
  "judul_youtube": "...",
  "deskripsi": "...",
  "hook": "...",
  "narasi": "...",
  "adegan": [
    {{
      "nomor": 1,
      "durasi": "00:00-00:30",
      "narasi": "...",
      "visual": "...",
      "prompt_gambar": "...",
      "gerakan_kamera": "..."
    }}
  ],
  "penutup": "..."
}}

Pastikan jumlah adegan sesuai durasi.
Narasi harus cukup panjang untuk durasi yang diminta.
Keluarkan JSON saja tanpa markdown.
"""


# ==========================================
# TOMBOL GENERATE STORY
# ==========================================

if st.button("✨ GENERATE STORY", use_container_width=True):

    if not judul.strip():

        st.warning("Masukkan judul cerita terlebih dahulu.")

    else:

        try:

            api_key = st.secrets["GEMINI_API_KEY"]

            client = genai.Client(api_key=api_key)

            with st.spinner(
                "ARMN AI sedang menyusun cerita..."
            ):

                # MEMBUAT PROMPT
                prompt = buat_prompt()

                # MEMANGGIL AUTO GEMINI ENGINE
                hasil_ai = auto_gemini_engine(
                    client,
                    prompt
                )

                # JIKA SEMUA MODEL GAGAL
                if not hasil_ai["berhasil"]:

                    st.error(
                        "Semua model Gemini gagal digunakan."
                    )

                    with st.expander("Detail kesalahan"):

                        for err in hasil_ai["error"]:
                            st.write(err)

                    st.stop()

                # MENGAMBIL HASIL MODEL
                response = hasil_ai["response"]

                hasil = response.text.strip()

                # MEMBERSIHKAN JSON
                hasil = re.sub(
                    r"^```(?:json)?\s*|\s*```$",
                    "",
                    hasil
                ).strip()

                # MEMBACA JSON
                data = json.loads(hasil)

                # MENYIMPAN HASIL
                st.session_state["hasil_story"] = data

                # MENYIMPAN NAMA MODEL
                st.session_state["model_aktif"] = (
                    hasil_ai["model"]
                )

            st.success(
                "Story berhasil dibuat menggunakan "
                + hasil_ai["model"]
            )

        except KeyError:

            st.error(
                "GEMINI_API_KEY belum dipasang "
                "di Streamlit Secrets."
            )

        except json.JSONDecodeError as e:

            st.error(
                "AI menghasilkan format JSON yang tidak valid."
            )

            st.code(str(e))

        except Exception as e:

            st.error(
                "Terjadi kesalahan pada ARMN AI."
            )

            st.code(str(e))

# ==========================================
# MENAMPILKAN HASIL STORY
# ==========================================

if "hasil_story" in st.session_state:

    data = st.session_state["hasil_story"]

    st.markdown("---")

    st.header("📖 Hasil ARMN AI")

    st.caption(
        "AI Engine: "
        + st.session_state.get(
            "model_aktif",
            "Tidak diketahui"
        )
    )

    st.subheader(data["judul_youtube"])

    st.markdown("### Hook")
    st.write(data["hook"])

    st.markdown("### Narasi")
    st.write(data["narasi"])

    st.markdown("### Adegan Animasi")

    for adegan in data["adegan"]:

        with st.expander(
            f"Adegan {adegan['nomor']} | "
            f"{adegan['durasi']}"
        ):

            st.write("**Narasi:**")
            st.write(adegan["narasi"])

            st.write("**Visual:**")
            st.write(adegan["visual"])

            st.write("**Prompt Gambar:**")

            st.code(
                adegan["prompt_gambar"],
                language="text"
            )

            st.write("**Gerakan Kamera:**")
            st.write(adegan["gerakan_kamera"])

    st.markdown("### Deskripsi YouTube")

    st.write(data["deskripsi"])

    st.markdown("### Penutup")

    st.write(data["penutup"])

    # DOWNLOAD JSON
    file_json = json.dumps(
        data,
        ensure_ascii=False,
        indent=2
    )

    st.download_button(
        "⬇️ Download hasil Story Engine",
        data=file_json,
        file_name="armn_story.json",
        mime="application/json",
        use_container_width=True
    )
