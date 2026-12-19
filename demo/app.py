# ============================================================
# ESRGAN STUDIO - JOSJIS
# ============================================================

import io
import hashlib

import numpy as np
import pandas as pd
import streamlit as st
import torch

from PIL import Image

from inference import (
    METADATA,
    METHODS,
    SCALE,
    MAX_LR_PIXELS,
    MAX_LR_SIDE,
    MAX_HR_PIXELS,
    load_model,
    decode_image,
    image_to_tensor,
    tensor_to_image,
    image_to_png,
    run_super_resolution,
    evaluate_image
)


st.set_page_config(
    page_title="ESRGAN Studio | Josjis",
    page_icon="🖼️",
    layout="wide"
)


# ============================================================
# RESOURCE CACHING
# ============================================================

@st.cache_resource
def get_model(method, device):

    return load_model(
        method,
        device
    )


@st.cache_resource
def get_lpips_model(device):

    import lpips

    model = lpips.LPIPS(
        net="alex",
        version="0.1"
    ).to(device)

    model.eval()

    model.requires_grad_(False)

    return model


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("ESRGAN Studio")

    st.caption("Deep Learning Final Project — Josjis")

    st.divider()

    available_devices = ["CPU"]

    if torch.cuda.is_available():

        available_devices.insert(
            0,
            "GPU (CUDA)"
        )

    device_option = st.selectbox(
        "Perangkat komputasi",
        available_devices
    )

    device = (
        "cuda:0"
        if device_option == "GPU (CUDA)"
        else "cpu"
    )

    if device == "cuda:0":

        st.success(
            torch.cuda.get_device_name(0)
        )

    else:

        st.info("CPU inference mode")

    selected_methods = st.multiselect(
        "Metode super-resolution",
        METHODS,
        default=[
            "Bicubic",
            "RRDBNet-L1",
            "ESRGAN-Best"
        ]
    )

    st.metric(
        "Upscale Factor",
        "×4"
    )

    st.divider()

    st.markdown("**Model architecture**")

    st.write("RRDBNet")

    st.write("8 RRDB blocks")

    st.write("5,906,627 parameters")

    st.caption(
        "Seluruh generator menggunakan bobot "
        "hasil training kelompok Josjis."
    )


# ============================================================
# APPLICATION HEADER
# ============================================================

st.title("ESRGAN Studio")

st.caption(
    "Image Super-Resolution ×4 menggunakan "
    "Enhanced Super-Resolution GAN"
)

demo_tab, benchmark_tab, about_tab = st.tabs([
    "Super-Resolution",
    "Experimental Results",
    "Tentang Proyek"
])


# ============================================================
# SUPER-RESOLUTION TAB
# ============================================================

with demo_tab:

    upload_col, input_col = st.columns([1, 1])

    with upload_col:

        st.subheader("Upload LR Image")

        uploaded_file = st.file_uploader(
            "Pilih gambar",
            type=["png", "jpg", "jpeg"],
            key="lr_upload"
        )

        with st.expander(
            "Evaluasi dengan Ground Truth HR (opsional)"
        ):

            hr_file = st.file_uploader(
                "Upload citra HR referensi",
                type=["png", "jpg", "jpeg"],
                key="hr_upload"
            )

            aligned_reference = st.checkbox(
                "Saya memastikan HR merupakan referensi "
                "asli yang sejajar dengan gambar LR."
            )

        st.caption(
            "Gunakan gambar LR maksimal "
            "512 piksel per sisi dan 262.144 piksel total. "
            "Gambar berukuran besar dapat membutuhkan "
            "waktu pemrosesan lebih lama."
        )


    if uploaded_file is None:

        with input_col:

            st.info(
                "Upload gambar untuk memulai super-resolution."
            )

    else:

        try:

            lr_bytes = uploaded_file.getvalue()

            lr_image = decode_image(lr_bytes)

            hr_image = None

            hr_bytes = b""

            reference_ready = False

            if hr_file is not None:

                hr_bytes = hr_file.getvalue()

                hr_image = decode_image(
                    hr_bytes,
                    max_pixels=MAX_HR_PIXELS,
                    max_side=MAX_LR_SIDE * SCALE
                )

                expected_hr_size = (
                    lr_image.width * SCALE,
                    lr_image.height * SCALE
                )

                if hr_image.size != expected_hr_size:

                    st.warning(
                        f"Ground Truth harus berukuran "
                        f"{expected_hr_size[0]} × "
                        f"{expected_hr_size[1]} piksel."
                    )

                elif min(lr_image.size) < 20:

                    st.warning(
                        "Gambar terlalu kecil untuk "
                        "evaluasi LPIPS."
                    )

                elif aligned_reference:

                    reference_ready = True

            with input_col:

                st.subheader("Input Preview")

                st.image(
                    lr_image,
                    width="stretch"
                )

                dim1, dim2 = st.columns(2)

                dim1.metric(
                    "Input Resolution",
                    f"{lr_image.width} × {lr_image.height}"
                )

                dim2.metric(
                    "Output Resolution",
                    f"{lr_image.width * SCALE} × "
                    f"{lr_image.height * SCALE}"
                )

            # Identify the exact current request
            request_key = (
                hashlib.sha256(lr_bytes).hexdigest(),
                hashlib.sha256(hr_bytes).hexdigest(),
                tuple(selected_methods),
                device,
                reference_ready
            )

            if (
                st.session_state.get("request_key")
                != request_key
            ):

                st.session_state.pop("results", None)

            generate = st.button(
                "Generate Super-Resolution",
                type="primary",
                disabled=not selected_methods,
                use_container_width=True
            )

            if generate:

                # Remove previous results before a new run
                st.session_state.pop("results", None)

                lr_tensor = image_to_tensor(lr_image)

                results = {}

                progress_bar = st.progress(0)

                status = st.empty()

                if reference_ready:

                    hr_tensor = image_to_tensor(hr_image)

                    lpips_model = get_lpips_model(device)

                for index, method in enumerate(
                    selected_methods
                ):

                    status.info(
                        f"Memproses {method}..."
                    )

                    model = None

                    if method != "Bicubic":

                        model = get_model(method, device)

                    sr_tensor, elapsed, mode = (
                        run_super_resolution(
                            lr_tensor,
                            method,
                            device,
                            model
                        )
                    )

                    scores = None

                    if reference_ready:

                        scores = evaluate_image(
                            sr_tensor,
                            hr_tensor,
                            lpips_model,
                            device
                        )

                    sr_image = tensor_to_image(sr_tensor)

                    results[method] = {
                        "png": image_to_png(sr_image),
                        "seconds": elapsed,
                        "mode": mode,
                        "metrics": scores
                    }

                    progress_bar.progress(
                        (index + 1) / len(selected_methods)
                    )

                    del sr_tensor

                st.session_state["results"] = results

                st.session_state["request_key"] = request_key

                status.success(
                    "Super-resolution berhasil."
                )

            results = st.session_state.get("results")

            if results:

                st.divider()

                st.subheader("Super-Resolution Results")

                preview_images = {
                    method: Image.open(
                        io.BytesIO(result["png"])
                    ).copy()
                    for method, result in results.items()
                }

                preview_cols = st.columns(
                    len(results)
                )

                for column, (method, result) in zip(
                    preview_cols,
                    results.items()
                ):

                    with column:

                        st.markdown(
                            f"**{method}**"
                        )

                        st.image(
                            preview_images[method],
                            width="stretch"
                        )

                        st.caption(
                            f"{result['seconds']:.3f} seconds"
                            f" · {result['mode']}"
                        )

                        st.download_button(
                            "Download PNG",
                            data=result["png"],
                            file_name=(
                                method.lower().replace("-", "_")
                                + "_x4.png"
                            ),
                            mime="image/png",
                            key=f"download_{method}"
                        )

                # ============================================
                # ZOOM COMPARISON
                # ============================================

                st.subheader("Detail Comparison")

                x_percent = st.slider(
                    "Posisi horizontal (%)",
                    0, 100, 50
                )

                y_percent = st.slider(
                    "Posisi vertikal (%)",
                    0, 100, 50
                )

                output_size = (
                    lr_image.width * SCALE,
                    lr_image.height * SCALE
                )

                width, height = output_size

                crop_size = min(
                    256,
                    width,
                    height
                )

                left = int(
                    (width - crop_size)
                    * x_percent / 100
                )

                top = int(
                    (height - crop_size)
                    * y_percent / 100
                )

                crop_box = (
                    left,
                    top,
                    left + crop_size,
                    top + crop_size
                )

                comparison_images = {
                    "LR (nearest display)": lr_image.resize(
                        output_size,
                        Image.Resampling.NEAREST
                    ),
                    **preview_images
                }

                if reference_ready:

                    comparison_images["Ground Truth HR"] = (
                        hr_image
                    )

                zoom_columns = st.columns(
                    len(comparison_images)
                )

                for column, (name, image) in zip(
                    zoom_columns,
                    comparison_images.items()
                ):

                    with column:

                        st.markdown(f"**{name}**")

                        st.image(
                            image.crop(crop_box),
                            width="stretch"
                        )

                # ============================================
                # OPTIONAL METRIC TABLE
                # ============================================

                st.subheader("Inference Results")

                inference_records = []

                for method, result in results.items():

                    record = {
                        "Method": method,
                        "Inference (s)": result["seconds"],
                        "Mode": result["mode"]
                    }

                    if result["metrics"] is not None:

                        record.update(
                            result["metrics"]
                        )

                    inference_records.append(record)

                st.dataframe(
                    pd.DataFrame(
                        inference_records
                    ).round(6),
                    hide_index=True,
                    use_container_width=True
                )

                st.caption(
                    "Waktu inference tidak mencakup "
                    "pemuatan awal model, evaluasi metrik, "
                    "atau encoding PNG."
                )

                if not reference_ready:

                    st.info(
                        "PSNR, SSIM dan LPIPS hanya tersedia "
                        "jika Ground Truth HR yang sesuai "
                        "disediakan."
                    )

        except Exception as error:

            st.error(
                f"Pemrosesan gagal: {error}"
            )


# ============================================================
# EXPERIMENTAL RESULTS TAB
# ============================================================

with benchmark_tab:

    st.subheader(
        "DIV2K Held-out Test Results"
    )

    st.caption(
        "Hasil eksperimen aktual pada 80 citra testing, "
        "bukan hasil dari gambar yang baru di-upload."
    )

    benchmark_records = []

    bicubic = METADATA["bicubic_reference"]

    benchmark_records.append({
        "Method": "Bicubic",
        "PSNR": bicubic["psnr"],
        "SSIM": bicubic["ssim"],
        "LPIPS": bicubic["lpips"]
    })

    for method, information in (
        METADATA["models"].items()
    ):

        metrics = information["test_metrics"]

        benchmark_records.append({
            "Method": method,
            "PSNR": metrics["psnr"],
            "SSIM": metrics["ssim"],
            "LPIPS": metrics["lpips"]
        })

    benchmark_df = (
        pd.DataFrame(benchmark_records)
        .set_index("Method")
        .reindex(METHODS)
    )

    best_lpips = benchmark_df.loc[
        "ESRGAN-Best",
        "LPIPS"
    ]

    lpips_reduction = (
        (bicubic["lpips"] - best_lpips)
        / bicubic["lpips"] * 100
    )

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Test Dataset",
        "80 Images"
    )

    m2.metric(
        "Total Evaluations",
        "320"
    )

    m3.metric(
        "LPIPS Reduction vs Bicubic",
        f"{lpips_reduction:.2f}%"
    )

    st.dataframe(
        benchmark_df.style
        .format("{:.6f}")
        .highlight_max(
            subset=["PSNR", "SSIM"],
            color="#b7e4c7"
        )
        .highlight_min(
            subset=["LPIPS"],
            color="#b7e4c7"
        ),
        use_container_width=True
    )

    chart_cols = st.columns(3)

    for column, metric in zip(
        chart_cols,
        ["PSNR", "SSIM", "LPIPS"]
    ):

        with column:

            st.markdown(f"**{metric}**")

            st.bar_chart(
                benchmark_df[[metric]]
            )

    st.info(
        "RRDBNet-L1 memperoleh rata-rata PSNR dan SSIM "
        "tertinggi, sedangkan ESRGAN-Best memperoleh "
        "rata-rata LPIPS terendah pada testing set."
    )


# ============================================================
# PROJECT INFORMATION TAB
# ============================================================

with about_tab:

    st.subheader("Tentang Proyek")

    st.markdown(
        """
        ### ESRGAN — Josjis

        Penerapan Enhanced Super-Resolution Generative
        Adversarial Networks untuk peningkatan resolusi
        citra digital menggunakan Deep Learning.
        """
    )

    data_cols = st.columns(3)

    data_cols[0].metric(
        "Training",
        METADATA["training_images"]
    )

    data_cols[1].metric(
        "Validation",
        METADATA["validation_images"]
    )

    data_cols[2].metric(
        "Testing",
        METADATA["testing_images"]
    )

    st.markdown(
        """
        **Konfigurasi eksperimen**
        - Dataset DIV2K, faktor upscale ×4.
        - Generator RRDBNet dengan 8 RRDB.
        - Generator pretraining: 10.000 steps.
        - Adversarial training: 5.000 steps.
        - ESRGAN-Best: checkpoint step 3.000.
        - Pemilihan checkpoint menggunakan validation LPIPS.

        **Keterbatasan**
        - Model dilatih dengan degradasi bicubic.
        - Hasil pada gambar dunia nyata dapat berbeda.
        - Detail hasil rekonstruksi GAN tidak selalu
          merupakan detail asli dari citra HR.
        - Model merupakan konfigurasi ESRGAN yang
          disesuaikan dengan keterbatasan training,
          bukan reproduksi identik model paper asli.
        """
    )


st.divider()

st.caption(
    "ESRGAN Studio · Josjis · Deep Learning Final Project"
)