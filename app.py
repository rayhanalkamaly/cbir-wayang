"""Demo Streamlit: CBIR Wayang Kulit (M1 HOG, M2 MobileNetV2, M3 Fusi Berbobot)."""
import base64
import html as html_lib
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from utils import CBIRWayangEngine, resolve_mobilenet_weights

st.set_page_config(
    page_title="CBIR Wayang Kulit",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="auto",
)

# ----------------------------------------------------------------- konfigurasi
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
GALLERY_IMG_DIR = ROOT / "gallery_images"  # gallery_images/<kelas>/<filename>
SAMPLE_DIR = ROOT / "samples"              # contoh citra kueri
IMG_EXTS = {".jpg", ".jpeg", ".png"}

AUTHORS = "Tricahyo Diqolbu &middot; M. Rayhan Shaffarukhan Alkamaly"
SUPERVISOR = "Agus Eko Minarno"
AFFILIATION = "Departemen Informatika &middot; Universitas Muhammadiyah Malang"

MODELS = {
    "M1": {
        "name": "M1 · HOG",
        "short": "HOG",
        "dim": "1.764 dimensi",
        "tag": "Baseline klasik",
        "desc": "Fitur bentuk dan tepi dari gradien lokal pada citra grayscale 64×64.",
    },
    "M2": {
        "name": "M2 · MobileNetV2",
        "short": "MobileNetV2",
        "dim": "1.280 dimensi",
        "tag": "Akurasi terbaik",
        "desc": "Embedding deep learning dari MobileNetV2 pralatih ImageNet pada citra RGB 160×160.",
    },
    "M3": {
        "name": "M3 · Fusi HOG + MobileNetV2",
        "short": "Fusi",
        "dim": "3.044 dimensi",
        "tag": "Fusi berbobot",
        "desc": "Penggabungan HOG dan MobileNetV2 dengan bobot α yang dikalibrasi pada data validasi.",
    },
}

# Angka hasil penelitian (Compute Capsule, 1.037 kueri uji, galeri 4.535 citra)
S1_RESULTS = [
    ("M1 · HOG", 0.2521, 0.1985, 0.0096, 0.1362),
    ("M2 · MobileNetV2", 0.7311, 0.5972, 0.0293, 0.5482),
    ("M3 · Fusi (α = 0,25)", 0.6706, 0.5392, 0.0263, 0.4801),
]
ROBUSTNESS = [
    ("M1 · HOG", 0.1362, 0.1362, 0.1281),
    ("M2 · MobileNetV2", 0.5482, 0.5229, 0.5279),
    ("M3 · Fusi (α = 0,25)", 0.4801, 0.4549, 0.4766),
]
ALPHA_CALIB = [
    ("0,00", "M2 (MobileNetV2 saja)", 0.5384, False),
    ("0,25", "Kandidat fusi M3", 0.4613, True),
    ("0,50", "Kandidat fusi M3", 0.3445, False),
    ("0,75", "Kandidat fusi M3", 0.2328, False),
    ("1,00", "M1 (HOG saja)", 0.1415, False),
]

# ---------------------------------------------------------------------- gaya
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
:root{--ink:#2A1D14;--maroon:#8F2A14;--maroon-dark:#4A1509;--gold:#C9962B;--cream:#FBF8F3;--sand:#F3ECE1;--line:#E6DCCB;--muted:#7A6A5B;--good:#2E7D4F;}
html,body,[class*="css"],.stApp{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;}
#MainMenu{visibility:hidden;}
footer{visibility:hidden;}
.stDeployButton,[data-testid="stDeployButton"],[data-testid="stToolbar"]{display:none;}
header[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:1.4rem;padding-bottom:3rem;max-width:1240px;}
section[data-testid="stSidebar"]{border-right:1px solid var(--line);}
section[data-testid="stSidebar"] .block-container{padding-top:1.2rem;}
.hero{position:relative;overflow:hidden;border-radius:20px;padding:38px 44px;margin-bottom:22px;color:#FFF6E8;background:radial-gradient(circle at 92% 10%,rgba(201,150,43,.40),transparent 42%),radial-gradient(circle at 5% 120%,rgba(201,150,43,.22),transparent 40%),linear-gradient(135deg,#4A1509 0%,#8F2A14 62%,#B5481F 100%);box-shadow:0 10px 30px rgba(74,21,9,.25);}
.hero .eyebrow{display:inline-block;font-size:.72rem;font-weight:600;letter-spacing:.18em;text-transform:uppercase;color:#F2D58F;padding-bottom:10px;margin-bottom:12px;border-bottom:2px solid var(--gold);}
.hero h1{font-family:'Playfair Display',Georgia,serif;font-weight:700;font-size:2.55rem;line-height:1.15;margin:0 0 10px 0;color:#FFF6E8;padding:0;}
.hero p{max-width:760px;font-size:1.02rem;line-height:1.6;color:#F6E6D0;margin:0 0 18px 0;}
.chips{display:flex;flex-wrap:wrap;gap:8px;}
.chip{font-size:.8rem;font-weight:500;padding:6px 13px;border-radius:999px;background:rgba(255,246,232,.12);border:1px solid rgba(242,213,143,.45);color:#FFF1D6;}
.card{background:#FFFFFF;border:1px solid var(--line);border-radius:16px;padding:18px 20px;box-shadow:0 1px 3px rgba(60,40,20,.06);margin-bottom:16px;}
.ctitle{font-size:.76rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin-bottom:12px;}
.qimg{width:100%;border-radius:12px;background:var(--sand);display:block;max-height:420px;object-fit:contain;}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:4px 0 18px 0;}
.stat{background:#FFFFFF;border:1px solid var(--line);border-left:4px solid var(--gold);border-radius:14px;padding:14px 18px;box-shadow:0 1px 3px rgba(60,40,20,.06);}
.slabel{font-size:.72rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);}
.svalue{font-family:'Playfair Display',Georgia,serif;font-size:1.65rem;font-weight:700;color:var(--maroon);line-height:1.25;margin-top:2px;}
.ssub{font-size:.82rem;color:var(--muted);margin-top:2px;}
.rgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(138px,1fr));gap:14px;}
.rcard{background:#FFFFFF;border:1px solid var(--line);border-radius:14px;overflow:hidden;box-shadow:0 1px 3px rgba(60,40,20,.06);transition:transform .15s ease,box-shadow .15s ease;}
.rcard:hover{transform:translateY(-3px);box-shadow:0 8px 20px rgba(60,40,20,.14);}
.rcard.match{border:2px solid var(--gold);}
.rimg{position:relative;aspect-ratio:1/1;background:var(--sand);display:flex;align-items:center;justify-content:center;}
.rimg img{width:100%;height:100%;object-fit:contain;display:block;}
.rimg .ph{font-family:'Playfair Display',Georgia,serif;font-size:2.2rem;color:#C9B79B;}
.rank{position:absolute;top:8px;left:8px;min-width:26px;height:26px;padding:0 7px;border-radius:999px;background:var(--maroon-dark);color:#FFF6E8;font-size:.78rem;font-weight:700;display:flex;align-items:center;justify-content:center;box-shadow:0 2px 6px rgba(0,0,0,.25);}
.rbody{padding:10px 12px 12px 12px;}
.rname{font-weight:600;font-size:.92rem;color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.rbar{height:6px;border-radius:999px;background:var(--sand);margin:8px 0 5px 0;overflow:hidden;}
.rfill{height:100%;border-radius:999px;background:linear-gradient(90deg,var(--gold),var(--maroon));}
.rsim{font-size:.78rem;color:var(--muted);}
.rsim b{color:var(--ink);font-weight:600;}
.vrow{display:grid;grid-template-columns:104px 1fr 40px;align-items:center;gap:10px;margin:9px 0;}
.vname{font-size:.88rem;font-weight:500;color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.vtrack{height:10px;border-radius:999px;background:var(--sand);overflow:hidden;}
.vfill{height:100%;border-radius:999px;background:linear-gradient(90deg,var(--gold),var(--maroon));}
.vnum{font-size:.8rem;color:var(--muted);text-align:right;}
.mcard{background:linear-gradient(180deg,#FFFFFF,var(--sand));border:1px solid var(--line);border-radius:14px;padding:14px 16px;margin-top:6px;}
.mtag{display:inline-block;font-size:.68rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;padding:3px 9px;border-radius:999px;background:var(--maroon);color:#FFF6E8;margin-bottom:8px;}
.mname{font-weight:700;color:var(--ink);font-size:.98rem;}
.mdesc{font-size:.84rem;color:var(--muted);line-height:1.5;margin-top:4px;}
.mdim{font-size:.78rem;color:var(--maroon);font-weight:600;margin-top:6px;}
.brand{font-family:'Playfair Display',Georgia,serif;font-size:1.35rem;font-weight:700;color:var(--maroon);margin-bottom:2px;}
.brandsub{font-size:.8rem;color:var(--muted);margin-bottom:14px;}
.sidestat{font-size:.82rem;color:var(--muted);line-height:1.8;}
.sidestat b{color:var(--ink);}
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:6px 0 10px 0;}
.step{background:#FFFFFF;border:1px solid var(--line);border-radius:16px;padding:20px;box-shadow:0 1px 3px rgba(60,40,20,.06);}
.snum{width:34px;height:34px;border-radius:999px;background:var(--maroon);color:#FFF6E8;font-weight:700;display:flex;align-items:center;justify-content:center;margin-bottom:10px;}
.stitle{font-weight:700;color:var(--ink);margin-bottom:4px;}
.sdesc{font-size:.88rem;color:var(--muted);line-height:1.55;}
.callout{background:#FFF8E6;border:1px solid #EBD79C;border-left:5px solid var(--gold);border-radius:12px;padding:14px 18px;color:#5B4510;font-size:.93rem;line-height:1.6;margin:6px 0 18px 0;}
.tbl{width:100%;border-collapse:collapse;font-size:.92rem;background:#FFFFFF;border:1px solid var(--line);border-radius:12px;overflow:hidden;}
.tbl th{background:var(--maroon-dark);color:#FFF6E8;text-align:left;font-weight:600;padding:11px 14px;font-size:.82rem;letter-spacing:.03em;}
.tbl td{padding:10px 14px;border-top:1px solid var(--line);color:var(--ink);}
.tbl tr.best td{background:#FFF8E6;font-weight:700;}
.hbar{display:grid;grid-template-columns:170px 1fr 56px;align-items:center;gap:12px;margin:10px 0;}
.hlabel{font-size:.9rem;font-weight:500;color:var(--ink);}
.htrack{height:16px;border-radius:999px;background:var(--sand);overflow:hidden;}
.hfill{height:100%;border-radius:999px;background:linear-gradient(90deg,var(--gold),var(--maroon));}
.hnum{font-size:.88rem;font-weight:700;color:var(--maroon);text-align:right;}
.footer{margin-top:36px;padding-top:16px;border-top:1px solid var(--line);text-align:center;font-size:.82rem;color:var(--muted);line-height:1.7;}
.stTabs [data-baseweb="tab-list"]{gap:6px;border-bottom:1px solid var(--line);}
.stTabs [data-baseweb="tab"]{font-weight:600;padding:10px 18px;}
h2,h3{font-family:'Playfair Display',Georgia,serif;color:var(--maroon-dark);}
@media (max-width:900px){.stats{grid-template-columns:repeat(2,1fr);}.steps{grid-template-columns:1fr;}.hero{padding:28px 24px;}.hero h1{font-size:1.9rem;}.hbar{grid-template-columns:110px 1fr 52px;}}
"""


def compact(markup: str) -> str:
    """Gabungkan baris HTML agar tidak dianggap blok kode oleh Markdown."""
    return " ".join(line.strip() for line in markup.strip().splitlines())


def render(markup: str) -> None:
    st.markdown(compact(markup), unsafe_allow_html=True)


def esc(value) -> str:
    return html_lib.escape(str(value))


def pretty(class_name: str) -> str:
    return class_name.replace("_", " ").title()


st.markdown("<style>" + compact(CSS) + "</style>", unsafe_allow_html=True)


# --------------------------------------------------------------- data & model
@st.cache_resource(show_spinner="Memuat model dan indeks galeri...")
def load_resources():
    engine = CBIRWayangEngine(weights=resolve_mobilenet_weights(DATA_DIR))
    idx = np.load(DATA_DIR / "gallery_index.npz")
    x_hog = idx["X_hog"].astype(np.float32)
    x_mnet = idx["X_mnet"].astype(np.float32)
    best_alpha = float(idx["best_alpha"][0])
    gal_df = pd.read_csv(DATA_DIR / "manifest_gallery.csv")
    if len(gal_df) != len(x_hog):
        raise ValueError("Jumlah baris manifest_gallery.csv tidak sama dengan indeks galeri.")
    return engine, x_hog, x_mnet, best_alpha, gal_df


@st.cache_resource(max_entries=4)
def get_fused(alpha: float) -> np.ndarray:
    _, x_hog, x_mnet, _, _ = load_resources()
    return CBIRWayangEngine.fuse(x_hog, x_mnet, alpha)


def load_query(file) -> np.ndarray:
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    return np.array(img)


def search(query_rgb: np.ndarray, model: str, alpha: float, k: int):
    engine, x_hog, x_mnet, _, gal_df = load_resources()
    t0 = time.perf_counter()
    if model == "M1":
        sims = x_hog @ engine.extract_hog(query_rgb)
    elif model == "M2":
        sims = x_mnet @ engine.extract_mobilenet_single(query_rgb)
    else:
        q = engine.fuse(engine.extract_hog(query_rgb), engine.extract_mobilenet_single(query_rgb), alpha)
        sims = get_fused(alpha) @ q
    top = np.argsort(-sims)[:k]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    res = gal_df.iloc[top][["filename", "class_name"]].copy().reset_index(drop=True)
    res.insert(0, "Peringkat", np.arange(1, len(res) + 1))
    res["Similarity"] = sims[top].round(4)
    return res, elapsed_ms


def image_to_uri(img: Image.Image, max_side: int, quality: int = 82) -> str:
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@st.cache_data(show_spinner=False, max_entries=1024)
def gallery_uri(path_str: str) -> str:
    return image_to_uri(Image.open(path_str), 240)


# ------------------------------------------------------------------ komponen
def id_number(n: int) -> str:
    """Format angka gaya Indonesia: 4535 -> 4.535."""
    return f"{n:,}".replace(",", ".")


def hero(n_gallery: int, n_classes: int) -> None:
    render(
        f"""
        <div class="hero">
        <div class="eyebrow">Content-Based Image Retrieval</div>
        <h1>Temu Kembali Citra Wayang Kulit</h1>
        <p>Unggah satu citra tokoh wayang kulit, lalu sistem menampilkan citra galeri yang paling mirip.
        Tiga representasi fitur dibandingkan langsung: HOG, MobileNetV2, dan fusi berbobot keduanya
        dengan Cosine Similarity.</p>
        <div class="chips">
        <span class="chip">{n_classes} tokoh wayang</span>
        <span class="chip">{id_number(n_gallery)} citra galeri</span>
        <span class="chip">Cosine Similarity</span>
        <span class="chip">HOG &middot; MobileNetV2 &middot; Fusi</span>
        </div>
        </div>
        """
    )


def stat_tiles(items) -> None:
    tiles = "".join(
        f'<div class="stat"><div class="slabel">{esc(label)}</div>'
        f'<div class="svalue">{esc(value)}</div><div class="ssub">{esc(sub)}</div></div>'
        for label, value, sub in items
    )
    render(f'<div class="stats">{tiles}</div>')


def result_cards(results: pd.DataFrame, dominant: str) -> None:
    cards = []
    for _, row in results.iterrows():
        path = GALLERY_IMG_DIR / row["class_name"] / row["filename"]
        if path.exists():
            media = f'<img src="{gallery_uri(str(path))}" alt="{esc(pretty(row["class_name"]))}"/>'
        else:
            media = f'<span class="ph">{esc(row["class_name"][:1].upper())}</span>'
        sim = float(row["Similarity"])
        width = max(0.0, min(1.0, sim)) * 100
        match = " match" if row["class_name"] == dominant else ""
        cards.append(
            f'<div class="rcard{match}"><div class="rimg">{media}'
            f'<span class="rank">{int(row["Peringkat"])}</span></div>'
            f'<div class="rbody"><div class="rname">{esc(pretty(row["class_name"]))}</div>'
            f'<div class="rbar"><div class="rfill" style="width:{width:.0f}%"></div></div>'
            f'<div class="rsim">Similarity <b>{sim:.3f}</b></div></div></div>'
        )
    render(f'<div class="rgrid">{"".join(cards)}</div>')


def vote_card(agg: pd.DataFrame, k: int) -> None:
    rows = "".join(
        f'<div class="vrow"><div class="vname">{esc(pretty(cls))}</div>'
        f'<div class="vtrack"><div class="vfill" style="width:{100 * row["n"] / k:.0f}%"></div></div>'
        f'<div class="vnum">{int(row["n"])}/{k}</div></div>'
        for cls, row in agg.head(5).iterrows()
    )
    render(f'<div class="card"><div class="ctitle">Distribusi kelas pada Top-{k}</div>{rows}</div>')


def html_table(headers, rows, best_row=None) -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = ""
    for i, row in enumerate(rows):
        cls = ' class="best"' if best_row == i else ""
        body += f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
    return f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def fmt(value: float) -> str:
    return f"{value:.4f}".replace(".", ",")


# --------------------------------------------------------------------- muat
try:
    engine, x_hog, x_mnet, best_alpha, gal_df = load_resources()
except Exception as exc:  # tampilkan pesan yang jelas jika data belum lengkap
    st.error(f"Data belum lengkap: {exc}")
    st.stop()

n_classes = gal_df["class_name"].nunique()
samples = sorted(p for p in SAMPLE_DIR.rglob("*") if p.suffix.lower() in IMG_EXTS) if SAMPLE_DIR.exists() else []

# ------------------------------------------------------------------- sidebar
with st.sidebar:
    render('<div class="brand">🎭 CBIR Wayang</div><div class="brandsub">Pengaturan pencarian</div>')
    model = st.radio(
        "Model fitur",
        list(MODELS),
        index=1,
        format_func=lambda m: MODELS[m]["name"],
        key="model",
    )
    info = MODELS[model]
    render(
        f'<div class="mcard"><span class="mtag">{esc(info["tag"])}</span>'
        f'<div class="mname">{esc(info["name"])}</div>'
        f'<div class="mdesc">{esc(info["desc"])}</div>'
        f'<div class="mdim">{esc(info["dim"])}</div></div>'
    )
    alpha = best_alpha
    if model == "M3":
        alpha = st.slider(
            "Bobot fusi α (porsi HOG)",
            0.05,
            0.95,
            float(round(best_alpha, 2)),
            0.05,
            help=f"Nilai optimal hasil kalibrasi validasi: {best_alpha:.2f}",
            key="alpha",
        )
    k = st.slider("Jumlah hasil (Top-K)", 5, 20, 10, key="topk")
    st.divider()
    render(
        f'<div class="sidestat">Galeri: <b>{id_number(len(gal_df))}</b> citra<br>'
        f'Kelas: <b>{n_classes}</b> tokoh<br>α optimal: <b>{best_alpha:.2f}</b></div>'
    )

# --------------------------------------------------------------------- utama
hero(len(gal_df), n_classes)
tab_search, tab_results, tab_about = st.tabs(["🔍 Pencarian", "📈 Hasil Penelitian", "ℹ️ Tentang Sistem"])

with tab_search:
    sources = ["Contoh gambar", "Unggah gambar"] if samples else ["Unggah gambar"]
    source = st.radio("Sumber citra kueri", sources, horizontal=True, key="source")

    query_rgb = None
    if source == "Contoh gambar":
        choice = st.selectbox(
            "Pilih contoh",
            samples,
            format_func=lambda p: p.stem.replace("_", " ").title(),
            key="sample",
        )
        query_file = choice
    else:
        query_file = st.file_uploader("Unggah citra wayang (JPG atau PNG)", type=["jpg", "jpeg", "png"], key="uploader")

    if query_file is not None:
        try:
            query_rgb = load_query(query_file)
        except Exception as exc:
            st.error(f"Gambar tidak dapat dibaca: {exc}")

    if query_rgb is None:
        render(
            """
            <div class="steps">
            <div class="step"><div class="snum">1</div><div class="stitle">Pilih citra kueri</div>
            <div class="sdesc">Unggah foto tokoh wayang kulit atau pilih salah satu contoh.</div></div>
            <div class="step"><div class="snum">2</div><div class="stitle">Ekstraksi fitur</div>
            <div class="sdesc">Citra diubah menjadi vektor fitur dengan HOG, MobileNetV2, atau fusi keduanya.</div></div>
            <div class="step"><div class="snum">3</div><div class="stitle">Peringkat kemiripan</div>
            <div class="sdesc">Vektor dibandingkan dengan seluruh galeri memakai Cosine Similarity, lalu Top-K ditampilkan.</div></div>
            </div>
            """
        )
    else:
        with st.spinner("Mencari citra paling mirip..."):
            results, elapsed_ms = search(query_rgb, model, alpha, k)

        agg = (
            results.groupby("class_name")
            .agg(n=("Similarity", "size"), s=("Similarity", "sum"))
            .sort_values(["n", "s"], ascending=False)
        )
        dominant = agg.index[0]
        top1 = results.iloc[0]
        model_label = MODELS[model]["short"] + (f" (α = {alpha:.2f})" if model == "M3" else "")

        stat_tiles(
            [
                ("Kelas dominan", pretty(dominant), f"{int(agg.iloc[0]['n'])} dari {len(results)} hasil teratas"),
                ("Kemiripan tertinggi", f"{float(top1['Similarity']):.3f}", f"citra {pretty(top1['class_name'])}"),
                ("Waktu pencarian", f"{elapsed_ms:.0f} ms", "ekstraksi fitur + peringkat"),
                ("Model fitur", MODELS[model]["short"], model_label),
            ]
        )

        col_q, col_r = st.columns([1, 2.3], gap="large")
        with col_q:
            q_uri = image_to_uri(Image.fromarray(query_rgb), 640, quality=88)
            render(f'<div class="card"><div class="ctitle">Citra kueri</div><img class="qimg" src="{q_uri}" alt="Citra kueri"/></div>')
            vote_card(agg, len(results))
        with col_r:
            render(f'<div class="ctitle">Top-{len(results)} citra paling mirip &middot; {esc(MODELS[model]["name"])}</div>')
            if not GALLERY_IMG_DIR.exists():
                st.info("Folder gallery_images/ tidak ditemukan, kartu hasil ditampilkan tanpa gambar.")
            result_cards(results, dominant)
            with st.expander("Lihat tabel hasil dan unduh"):
                table = results.rename(columns={"filename": "File", "class_name": "Kelas"})
                table["Kelas"] = table["Kelas"].map(pretty)
                st.dataframe(table, hide_index=True)
                st.download_button(
                    "Unduh hasil (CSV)",
                    table.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_pencarian.csv",
                    mime="text/csv",
                )

with tab_results:
    render(
        '<div class="callout"><b>Temuan utama.</b> MobileNetV2 (M2) memberi kinerja temu kembali terbaik. '
        "Fusi dengan HOG (M3) jauh mengungguli HOG saja, tetapi tidak melampaui MobileNetV2: "
        "uji Wilcoxon signed-rank pada 1.037 kueri uji menunjukkan M3 lebih tinggi dari M1 "
        "(selisih +0,3438; p &lt; 0,001) namun lebih rendah dari M2 (selisih &minus;0,0681; p &lt; 0,001).</div>"
    )
    st.subheader("Kinerja pada skenario S1 (citra asli)")
    s1_rows = [(n, fmt(a), fmt(b), fmt(c), fmt(d)) for n, a, b, c, d in S1_RESULTS]
    best_idx = max(range(len(S1_RESULTS)), key=lambda i: S1_RESULTS[i][4])
    render(html_table(["Model", "P@5", "P@10", "R@10", "mAP@10"], s1_rows, best_row=best_idx))

    st.subheader("Perbandingan mAP@10")
    bars = "".join(
        f'<div class="hbar"><div class="hlabel">{esc(n)}</div>'
        f'<div class="htrack"><div class="hfill" style="width:{m * 100 / 0.6:.1f}%"></div></div>'
        f'<div class="hnum">{fmt(m)}</div></div>'
        for n, _, _, _, m in S1_RESULTS
    )
    render(f'<div class="card">{bars}</div>')

    st.subheader("Ketahanan terhadap gangguan citra (mAP@10)")
    rob_rows = [(n, fmt(a), fmt(b), fmt(c)) for n, a, b, c in ROBUSTNESS]
    render(html_table(["Model", "S1 · Asli", "S2 · Pencahayaan", "S3 · Rotasi + zoom"], rob_rows))

    st.subheader("Kalibrasi bobot fusi α pada data validasi")
    cal_rows = [(a, ket, fmt(m) + (" &nbsp;✓ terpilih" if sel else "")) for a, ket, m, sel in ALPHA_CALIB]
    sel_idx = next(i for i, r in enumerate(ALPHA_CALIB) if r[3])
    render(html_table(["α", "Konfigurasi", "mAP@10 validasi"], cal_rows, best_row=sel_idx))
    st.caption("Evaluasi pada 1.037 kueri uji dengan galeri 4.535 citra, tanpa kebocoran grup antara galeri dan uji.")

with tab_about:
    st.subheader("Cara kerja sistem")
    render(
        """
        <div class="steps">
        <div class="step"><div class="snum">M1</div><div class="stitle">HOG</div>
        <div class="sdesc">Citra diubah ke grayscale 64×64, lalu histogram gradien berorientasi
        (9 orientasi, sel 8×8, blok 2×2) menghasilkan vektor 1.764 dimensi.</div></div>
        <div class="step"><div class="snum">M2</div><div class="stitle">MobileNetV2</div>
        <div class="sdesc">Backbone MobileNetV2 pralatih ImageNet (beku) pada citra RGB 160×160,
        dengan global average pooling, menghasilkan embedding 1.280 dimensi.</div></div>
        <div class="step"><div class="snum">M3</div><div class="stitle">Fusi berbobot</div>
        <div class="sdesc">Vektor HOG dan MobileNetV2 yang sudah dinormalisasi L2 digabung dengan
        bobot α, menghasilkan vektor 3.044 dimensi.</div></div>
        </div>
        """
    )
    st.latex(r"f_\alpha = \mathrm{L2}\left(\left[\sqrt{\alpha}\,\hat{h}\ ;\ \sqrt{1-\alpha}\,\hat{m}\right]\right)")
    st.markdown(
        "Kemiripan antara citra kueri dan tiap citra galeri dihitung dengan **Cosine Similarity**. "
        "Karena semua vektor sudah dinormalisasi L2, perhitungannya setara dengan perkalian titik, "
        "sehingga pencarian pada 4.535 citra galeri berjalan dalam hitungan milidetik."
    )
    st.subheader("Data")
    st.markdown(
        "Dataset *Indonesian Wayang Traditional Puppet Show* (Kaggle): 6.576 citra, 22 kelas tokoh. "
        "Untuk mencegah kebocoran data dari variasi augmentasi bawaan, dilakukan audit duplikasi global "
        "(MD5 dan pHash) dan pembagian berbasis grup menjadi 4.535 citra galeri, 1.004 validasi, dan 1.037 uji."
    )

render(
    f'<div class="footer"><b>{AUTHORS}</b><br>Dosen pembimbing: {SUPERVISOR}<br>{AFFILIATION}</div>'
)