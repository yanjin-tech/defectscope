"""Streamlit entry point for the free DefectScope public demo."""
from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SIREN_PATH", str(ROOT / "vendor" / "siren" / "src"))

import streamlit as st  # noqa: E402

from defectscope.contracts import RunRequest  # noqa: E402
from defectscope.pipeline import run_pipeline  # noqa: E402

st.set_page_config(page_title="DefectScope", page_icon="🔬", layout="wide")
st.title("DefectScope")
st.caption("Bulk STEM image → candidate 3D structure → SIREN defect analysis")

with st.sidebar:
    st.header("输入")
    image_file = st.file_uploader(
        "STEM 图像 (PNG/TIFF/JPEG)",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
    )
    candidate_file = st.file_uploader(
        "候选 3D 结构 (CIF/POSCAR/VASP/XYZ)",
        type=["cif", "poscar", "vasp", "xyz", "extxyz"],
    )
    pixel_size = st.number_input(
        "Å / pixel", min_value=0.001, value=0.2, step=0.01, format="%.4f")
    elements = st.text_input("元素（空格分隔）", value="Cu")
    composition = st.text_input("化学式（可选）", value="Cu")
    mode = st.selectbox("成像模式", ["HAADF", "iDPC", "ABF", "other"])
    zones = st.text_input("Zone axes（可选）", value="001")
    run_siren = st.checkbox("运行 SIREN", value=True)
    run_demo = st.button("加载示例并运行", use_container_width=True)
    run_upload = st.button("运行上传的 DefectScope", use_container_width=True)

    st.caption("v0.1 需要候选结构或候选库；单张 STEM 投影存在深度/堆垛歧义。")

if "defectscope_result" not in st.session_state:
    st.session_state["defectscope_result"] = None
if "defectscope_image" not in st.session_state:
    st.session_state["defectscope_image"] = None

error = None

if run_demo:
    demo_image = ROOT / "examples" / "simple_cubic_projection.png"
    demo_candidate = ROOT / "examples" / "simple_cubic.cif"
    try:
        with st.spinner("正在运行示例：图像分析 → 候选排序 → SIREN，请等待……"):
            st.session_state["defectscope_result"] = run_pipeline(
                RunRequest(
                    image_path=str(demo_image),
                    pixel_size_angstrom=0.2,
                    elements=["Cu"],
                    composition="Cu",
                    imaging_mode="HAADF",
                    candidate_cifs=[str(demo_candidate)],
                    zone_axes=["001"],
                    run_siren=True,
                    output_root=str(Path(tempfile.gettempdir()) / "defectscope_runs"),
                )
            )
        st.session_state["defectscope_image"] = str(demo_image)
    except Exception as exc:  # noqa: BLE001
        error = str(exc)

if run_upload:
    if image_file is None:
        error = "请先上传 STEM 图像。"
    else:
        try:
            payload = {
                "image_base64": base64.b64encode(image_file.getvalue()).decode("ascii"),
                "image_filename": image_file.name,
                "pixel_size_angstrom": pixel_size if pixel_size > 0 else None,
                "elements": [x for x in elements.split() if x],
                "composition": composition or None,
                "imaging_mode": mode,
                "zone_axes": [x for x in zones.split() if x],
                "run_siren": run_siren,
                "output_root": str(Path(tempfile.gettempdir()) / "defectscope_runs"),
            }
            if candidate_file is not None:
                payload["candidate_cif_base64"] = base64.b64encode(
                    candidate_file.getvalue()).decode("ascii")
                payload["candidate_filename"] = candidate_file.name
            with st.spinner("正在运行 DefectScope，请等待……"):
                st.session_state["defectscope_result"] = run_pipeline(
                    RunRequest(**payload))
            st.session_state["defectscope_image"] = image_file
        except Exception as exc:  # noqa: BLE001
            error = str(exc)

result = st.session_state.get("defectscope_result")
shown_image = st.session_state.get("defectscope_image")

if error:
    st.error(error)

if result is not None:
    st.subheader("Candidate ranking")
    rows = []
    for c in result.candidates:
        rows.append({
            "candidate": c.id,
            "zone": c.zone_axis or "-",
            "lattice error": None if c.score is None else round(c.score, 5),
            "2D lengths (Å)": " / ".join(f"{v:.3f}" for v in c.lattice_lengths_angstrom),
            "composition": c.composition or "",
            "notes": "; ".join(c.notes),
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)
    st.write(f"selected: **{result.selected_candidate or '-'}**")
    for warning in result.warnings:
        st.warning(warning)

    if shown_image is not None:
        st.image(shown_image, caption="STEM input", width=520)

    if result.siren is not None:
        st.subheader("SIREN")
        if not result.siren.ok:
            st.error(result.siren.error or "SIREN failed")
        else:
            sm = result.siren.summary or {}
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("reference", sm.get("reference_state", "-"))
            c2.metric("quality", sm.get("reference_quality", "-"))
            c3.metric("atoms", sm.get("n_atoms", "-"))
            c4.metric("flag atoms", sm.get("n_atom_flags_all", "-"))
            c5.metric("ghosts", sm.get("n_ghosts", "-"))
            with st.expander("SIREN summary JSON"):
                st.json(sm)
    else:
        st.info("本次没有运行 SIREN。")

    with st.expander("Raw result JSON"):
        st.json(json.loads(result.model_dump_json()))
