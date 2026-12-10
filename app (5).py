import base64
from io import BytesIO
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import streamlit as st
import streamlit.components.v1 as components

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

st.set_page_config(
    page_title="UAS Modalitas Citra Medis - Topik A",
    page_icon="🩺",
    layout="wide",
)

st.markdown(
    """
    <style>
        .top-banner {
            padding: 1rem 1.25rem;
            border-radius: 12px;
            background: linear-gradient(90deg, #0f172a 0%, #1d4ed8 60%, #0284c7 100%);
            color: #ffffff;
            margin-bottom: 1rem;
        }
        .top-banner h1 { margin: 0; font-size: 1.5rem; }
        .top-banner p { margin: 0.25rem 0 0 0; font-size: 0.9rem; color: #e0f2fe; }
        .profile-card {
            padding: 1rem 1.2rem;
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.35);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def make_odd(val: int) -> int:
    val = max(3, int(val))
    return val if val % 2 == 1 else val + 1


def to_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=-1)
    if arr.shape[2] == 4:
        return arr[:, :, :3]
    return arr


def img_to_base64(rgb: np.ndarray) -> str:
    pil_img = Image.fromarray(to_uint8_rgb(rgb))
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def render_swipe_slider(orig_rgb: np.ndarray, proc_rgb: np.ndarray, height: int = 430):
    b64_orig = img_to_base64(orig_rgb)
    b64_proc = img_to_base64(proc_rgb)

    html_code = f"""
    <div style="display:flex; justify-content:center; width:100%;">
      <div id="cmp-wrap" style="position:relative; width:100%; max-width:680px; height:{height}px; overflow:hidden; border-radius:12px; border:1px solid #cbd5e1; background:#000; user-select:none;">
        <img src="data:image/png;base64,{b64_proc}" style="position:absolute; top:0; left:0; width:100%; height:100%; object-fit:contain;" />
        <div id="orig-clip" style="position:absolute; top:0; left:0; width:50%; height:100%; overflow:hidden;">
          <img id="orig-img" src="data:image/png;base64,{b64_orig}" style="position:absolute; top:0; left:0; height:100%; object-fit:contain; max-width:none;" />
        </div>
        <span style="position:absolute; top:10px; left:12px; background:rgba(15,23,42,0.75); color:#fff; padding:3px 9px; border-radius:6px; font-size:12px; font-family:sans-serif;">Original</span>
        <span style="position:absolute; top:10px; right:12px; background:rgba(2,132,199,0.85); color:#fff; padding:3px 9px; border-radius:6px; font-size:12px; font-family:sans-serif;">Processed</span>
        <div id="divider" style="position:absolute; top:0; left:50%; width:3px; height:100%; background:#ffffff; box-shadow:0 0 8px rgba(0,0,0,0.6); pointer-events:none;">
          <div style="position:absolute; top:50%; left:50%; transform:translate(-50%,-50%); width:34px; height:34px; border-radius:50%; background:#0284c7; color:#fff; border:2px solid #fff; display:flex; align-items:center; justify-content:center; font-weight:bold; font-family:sans-serif; font-size:14px;">↔</div>
        </div>
        <input id="slider-range" type="range" min="0" max="100" value="50"
               style="position:absolute; top:0; left:0; width:100%; height:100%; opacity:0; cursor:ew-resize; margin:0;" />
      </div>
    </div>

    <script>
      const wrap = document.getElementById("cmp-wrap");
      const clip = document.getElementById("orig-clip");
      const origImg = document.getElementById("orig-img");
      const divider = document.getElementById("divider");
      const range = document.getElementById("slider-range");

      function syncSizes() {{
        origImg.style.width = wrap.clientWidth + "px";
        origImg.style.height = wrap.clientHeight + "px";
      }}

      function updateSlider(val) {{
        clip.style.width = val + "%";
        divider.style.left = val + "%";
      }}

      range.addEventListener("input", (e) => updateSlider(e.target.value));
      window.addEventListener("resize", syncSizes);
      syncSizes();
      updateSlider(50);
    </script>
    """
    components.html(html_code, height=height + 16)


def enhance_and_denoise(
    rgb: np.ndarray,
    brightness: float,
    contrast: float,
    eq_mode: str,
    clip_limit: float,
    grid_size: int,
    use_denoise: bool,
    filter_name: str,
    ksize: int,
    sigma: float,
) -> np.ndarray:
    arr = to_uint8_rgb(rgb)

    pil_img = Image.fromarray(arr)
    pil_img = ImageEnhance.Brightness(pil_img).enhance(brightness)
    pil_img = ImageEnhance.Contrast(pil_img).enhance(contrast)
    arr = np.array(pil_img)

    if eq_mode != "None":
        if HAS_CV2:
            ycrcb = cv2.cvtColor(arr, cv2.COLOR_RGB2YCrCb)
            y = ycrcb[:, :, 0]
            if eq_mode == "Standard Equalization":
                ycrcb[:, :, 0] = cv2.equalizeHist(y)
            else:
                clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
                ycrcb[:, :, 0] = clahe.apply(y)
            arr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
        else:
            gray = np.array(Image.fromarray(arr).convert("L"))
            hist, _ = np.histogram(gray.flatten(), bins=256, range=(0, 256))
            cdf = hist.cumsum()
            cdf_m = np.ma.masked_equal(cdf, 0)
            cdf_s = (cdf_m - cdf_m.min()) * 255 / max(1, (cdf_m.max() - cdf_m.min()))
            eq_gray = np.ma.filled(cdf_s, 0).astype(np.uint8)[gray]
            arr = np.array(Image.fromarray(eq_gray).convert("RGB"))

    if use_denoise:
        k = make_odd(ksize)
        if filter_name == "Gaussian Filter":
            if HAS_CV2:
                arr = cv2.GaussianBlur(arr, (k, k), sigmaX=sigma, sigmaY=sigma)
            else:
                arr = np.array(Image.fromarray(arr).filter(ImageFilter.GaussianBlur(radius=max(1, k // 2))))
        elif filter_name == "Median Filter":
            if HAS_CV2:
                arr = cv2.medianBlur(arr, k)
            else:
                arr = np.array(Image.fromarray(arr).filter(ImageFilter.MedianFilter(size=k)))
        elif filter_name == "Bilateral Filter":
            if HAS_CV2:
                arr = cv2.bilateralFilter(arr, d=k, sigmaColor=sigma, sigmaSpace=sigma)
            else:
                arr = np.array(Image.fromarray(arr).filter(ImageFilter.SMOOTH_MORE))

    return to_uint8_rgb(arr)


st.sidebar.title("🧭 Navigasi & Kontrol")
menu = st.sidebar.radio("Pilih Menu:", ["Dashboard", "Data Diri", "Analisis Citra"])

uploaded_file = st.sidebar.file_uploader("Upload Citra Medis (JPG / JPEG / PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    orig_img = to_uint8_rgb(np.array(Image.open(uploaded_file).convert("RGB")))
    st.sidebar.success(f"File aktif: {uploaded_file.name}")
else:
    yy, xx = np.mgrid[0:256, 0:256]
    dist = np.sqrt((xx - 128) ** 2 + (yy - 128) ** 2)
    sample = np.clip(145 - 0.45 * dist + np.random.normal(0, 14, (256, 256)), 0, 255).astype(np.uint8)
    sample[dist < 28] = 25
    sample[(dist > 82) & (dist < 96)] = 225
    orig_img = to_uint8_rgb(sample)
    st.sidebar.info("Memakai citra contoh. Upload file JPG/JPEG/PNG di sidebar.")

st.sidebar.divider()
st.sidebar.subheader("⚙️ Parameter Topik A")

brightness = st.sidebar.slider("Kecerahan", 0.3, 2.5, 1.0, 0.1)
contrast = st.sidebar.slider("Kontras", 0.3, 2.5, 1.2, 0.1)

eq_mode = st.sidebar.selectbox("Histogram Equalization", ["None", "CLAHE", "Standard Equalization"])
clip_limit = st.sidebar.slider("Clip Limit (CLAHE)", 1.0, 8.0, 2.0, 0.5)
grid_size = st.sidebar.slider("Grid Size (CLAHE)", 2, 16, 8, 2)

use_denoise = st.sidebar.checkbox("Aktifkan Denoising", value=True)
filter_name = st.sidebar.selectbox("Jenis Filter", ["Gaussian Filter", "Median Filter", "Bilateral Filter"])
ksize = st.sidebar.slider("Ukuran Kernel", 3, 15, 5, 2)
sigma = st.sidebar.slider("Sigma / Sigma Color", 5.0, 150.0, 35.0, 5.0)

proc_img = enhance_and_denoise(
    rgb=orig_img,
    brightness=brightness,
    contrast=contrast,
    eq_mode=eq_mode,
    clip_limit=clip_limit,
    grid_size=grid_size,
    use_denoise=use_denoise,
    filter_name=filter_name,
    ksize=ksize,
    sigma=sigma,
)

st.markdown(
    """
    <div class="top-banner">
        <h1>🩺 UAS Modalitas Citra Medis — Topik A</h1>
        <p>Image Enhancement & Denoising • Perbandingan Geser, Data Diri & Analisis Citra</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if menu == "Dashboard":
    st.subheader("Perbandingan Citra: Original vs Processed")
    mode_cmp = st.radio(
        "Pilih Mode Perbandingan:",
        ["Slider Geser (Swipe)", "Berdampingan (Side-by-Side)", "Selisih Piksel (Difference)"],
        horizontal=True,
    )

    if mode_cmp == "Slider Geser (Swipe)":
        st.caption("Geser garis **↔** ke kiri atau ke kanan untuk membandingkan citra asli dan hasil pemrosesan.")
        render_swipe_slider(orig_img, proc_img, height=430)
    elif mode_cmp == "Berdampingan (Side-by-Side)":
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("### Original Image")
            st.image(orig_img, use_container_width=True)
        with c2:
            st.markdown("### Processed Image")
            st.image(proc_img, use_container_width=True)
    else:
        c1, c2, c3 = st.columns(3, gap="medium")
        diff_img = to_uint8_rgb(np.abs(orig_img.astype(np.int16) - proc_img.astype(np.int16)))
        with c1:
            st.markdown("### Original Image")
            st.image(orig_img, use_container_width=True)
        with c2:
            st.markdown("### Processed Image")
            st.image(proc_img, use_container_width=True)
        with c3:
            st.markdown("### Selisih (Difference)")
            st.image(diff_img, use_container_width=True)

    st.divider()
    st.write(
        f"**Parameter Aktif:** Kecerahan `{brightness:.1f}` | Kontras `{contrast:.1f}` | "
        f"Equalization `{eq_mode}` | Denoising `{'Aktif (' + filter_name + ', k=' + str(make_odd(ksize)) + ', sigma=' + str(sigma) + ')' if use_denoise else 'Nonaktif'}`"
    )

elif menu == "Data Diri":
    st.subheader("👤 Dashboard Data Diri")
    col_a, col_b = st.columns([1, 2], gap="large")
    with col_a:
        st.markdown('<div class="profile-card">', unsafe_allow_html=True)
        st.markdown("### Identitas Proyek")
        st.write("**Mata Kuliah:** Modalitas Citra Medis")
        st.write("**Topik:** Topik A — Image Enhancement & Denoising")
        st.write("**Luaran:** Aplikasi Streamlit & Video YouTube")
        st.markdown("</div>", unsafe_allow_html=True)
    with col_b:
        st.markdown('<div class="profile-card">', unsafe_allow_html=True)
        st.markdown("### Biodata Mahasiswa")
        st.write("**Nama Lengkap:** Pavita Early Elita")
        st.write("**NIM:** 24111500002")
        st.write("**Program Studi:** Teknik Biomedis")
        st.write("**Ringkasan Fitur:** Pengaturan kecerahan & kontras, Histogram Equalization (CLAHE & Standard), serta filter penghalus (Gaussian, Median, Bilateral) dengan perbandingan slider geser dan analisis histogram.")
        st.markdown("</div>", unsafe_allow_html=True)

else:
    st.subheader("🔬 Analisis Citra & Histogram")
    orig_g = np.array(Image.fromarray(orig_img).convert("L"))
    proc_g = np.array(Image.fromarray(proc_img).convert("L"))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mean Asli", f"{orig_g.mean():.2f}")
    m2.metric("Mean Hasil", f"{proc_g.mean():.2f}", delta=f"{proc_g.mean() - orig_g.mean():+.2f}")
    m3.metric("Std Dev Asli", f"{orig_g.std():.2f}")
    m4.metric("Std Dev Hasil", f"{proc_g.std():.2f}", delta=f"{proc_g.std() - orig_g.std():+.2f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.2))
    fig.patch.set_alpha(0.0)

    ax1.hist(orig_g.ravel(), bins=64, range=(0, 256), color="#38BDF8", alpha=0.85)
    ax1.set_title("Histogram Citra Asli")
    ax1.set_xlabel("Intensitas Piksel")
    ax1.set_ylabel("Frekuensi")
    ax1.grid(alpha=0.25)

    ax2.hist(proc_g.ravel(), bins=64, range=(0, 256), color="#34D399", alpha=0.85)
    ax2.set_title("Histogram Citra Hasil")
    ax2.set_xlabel("Intensitas Piksel")
    ax2.set_ylabel("Frekuensi")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
