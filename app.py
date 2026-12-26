"""Streamlit entry point for the free DefectScope public demo."""
from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SIREN_PATH", str(ROOT / "vendor" / "siren" / "src"))

import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

from defectscope.contracts import RunRequest, RunResult  # noqa: E402
from defectscope.pipeline import run_pipeline  # noqa: E402
from defectscope.viewer import matterviz_html, structure_figure  # noqa: E402

_VERSION_FILE = ROOT / "VERSION"
BUILD_ID = (
    _VERSION_FILE.read_text(encoding="utf-8").strip()
    if _VERSION_FILE.exists() else "dev"
)
_REMOTE_VERSION_URL = (
    "https://raw.githubusercontent.com/yanjin-tech/defectscope/main/VERSION"
)


def pretty(value: object) -> str:
    """Human-readable value for the web UI; keep raw JSON keys technical."""
    if value is None:
        return "-"
    return str(value).replace("_", " ")


_DEFAULT_RESULT_DIR = ROOT / "examples" / "default_result"


def _load_default_result() -> tuple[RunResult | None, str | None]:
    """Load the bundled example result so the page opens with data shown."""
    result_path = _DEFAULT_RESULT_DIR / "result.json"
    if not result_path.exists():
        return None, None
    try:
        data = json.loads(result_path.read_text(encoding="utf-8"))
        artifacts = data.get("artifacts") or {}
        data["artifacts"] = {
            key: str(_DEFAULT_RESULT_DIR / Path(value).name)
            for key, value in artifacts.items() if value
        }
        observed = data.get("observed") or {}
        if isinstance(observed.get("paths"), dict):
            observed["paths"] = {
                key: str(_DEFAULT_RESULT_DIR / Path(value).name)
                for key, value in observed["paths"].items() if value
            }
        data["observed"] = observed
        if isinstance(data.get("siren"), dict):
            for key in ("input_path", "output_path"):
                value = data["siren"].get(key)
                if value:
                    data["siren"][key] = str(
                        _DEFAULT_RESULT_DIR / Path(value).name)
        request = data.get("request") or {}
        if request.get("image_path"):
            request["image_path"] = Path(request["image_path"]).name
        data["request"] = request
        result = RunResult.model_validate(data)
        image_path = result.artifacts.get("input_image")
        return result, image_path
    except Exception:
        return None, None


def _remote_version() -> str | None:
    try:
        request = urllib.request.Request(
            f"{_REMOTE_VERSION_URL}?t={int(time.time() * 1000)}",
            headers={
                "Cache-Control": "no-cache, no-store",
                "Pragma": "no-cache",
                "User-Agent": "DefectScope-version-check",
            },
        )
        with urllib.request.urlopen(request, timeout=2.5) as response:
            text = response.read(120).decode("utf-8", "ignore").strip()
        return text or None
    except Exception:  # network is optional for the app itself
        return None


def _install_auto_refresh() -> None:
    """Reload the browser automatically when GitHub has a newer VERSION."""
    try:
        @st.fragment(run_every="15s")
        def _version_watch() -> None:
            remote = _remote_version()
            if remote and remote != BUILD_ID:
                components.html(
                    """
                    <script>
                    (function() {
                      try {
                        const key = "defectscope_reload_ts";
                        const now = Date.now();
                        const last = Number(
                          window.parent.sessionStorage.getItem(key) || 0
                        );
                        if (now - last > 25000) {
                          window.parent.sessionStorage.setItem(
                            key, String(now)
                          );
                          window.parent.location.reload();
                        }
                      } catch (err) {}
                    })();
                    </script>
                    """,
                    height=0,
                )
        _version_watch()
    except Exception:
        pass


st.set_page_config(page_title="DefectScope", page_icon="🔬", layout="wide")
st.title("DefectScope")
st.caption("STEM 图像 → 整幅图像观测大结构（一个周期超胞）→ SIREN 缺陷识别")

with st.sidebar:
    st.header("输入")
    image_file = st.file_uploader(
        "STEM 图像 (PNG/TIFF/JPEG)",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
    )
    pixel_size = st.number_input(
        "Å / pixel（实验图必填；不知道可先留空）",
        min_value=0.001, value=None, step=0.01, format="%.4f",
        help="把图像像素换算成 Å。如果原始 metadata 是 nm/pixel，需要乘以 10；"
             "留空时只能做相对/定性分析，不能定量比较晶格长度和候选结构。")
    elements = st.text_input("元素（空格分隔）", value="Cr S Br")
    composition = st.text_input("化学式（用于元素匹配）", value="CrSBr")
    space_group = st.number_input(
        "空间群（可选，0 = 自动尝试常见空间群）",
        min_value=0, max_value=230, value=0, step=1)
    mode = st.selectbox("成像模式", ["HAADF", "iDPC", "ABF", "other"])
    zones = st.text_input("Zone axes（可选）", value="001")
    run_siren = st.checkbox("运行 SIREN", value=True)
    run_demo = st.button("载入内置 CrSBr 示例结果", use_container_width=True)
    run_upload = st.button(
        "运行上传的 DefectScope", use_container_width=True)
    if pixel_size is None:
        st.caption("Å/pixel 留空时使用像素相对单位；填真实标尺后输出绝对 Å。")
    st.caption(f"build: {BUILD_ID}")
    st.caption("页面会自动检测新版本并刷新")

_install_auto_refresh()

if "defectscope_result" not in st.session_state:
    _default_result, _default_image = _load_default_result()
    st.session_state["defectscope_result"] = _default_result
    st.session_state["defectscope_image"] = _default_image
    st.session_state["defectscope_is_default"] = _default_result is not None
if "defectscope_is_default" not in st.session_state:
    st.session_state["defectscope_is_default"] = False

error = None

if run_demo:
    default_result, default_image = _load_default_result()
    if default_result is not None:
        st.session_state["defectscope_result"] = default_result
        st.session_state["defectscope_image"] = default_image
        st.session_state["defectscope_is_default"] = True
    else:
        error = "内置示例结果不可用。" 

if run_upload:
    if image_file is None:
        error = "请先上传 STEM 图像。"
    else:
        try:
            payload = {
                "image_base64": base64.b64encode(image_file.getvalue()).decode("ascii"),
                "image_filename": image_file.name,
                "pixel_size_angstrom": pixel_size if pixel_size is not None and pixel_size > 0 else None,
                "elements": [x for x in elements.split() if x],
                "composition": composition or None,
                "space_group": int(space_group) if int(space_group) > 0 else None,
                "imaging_mode": mode,
                "zone_axes": [x for x in zones.split() if x],
                "run_siren": run_siren,
                "output_root": str(Path(tempfile.gettempdir()) / "defectscope_runs"),
            }
            with st.spinner("正在运行 DefectScope，请等待……"):
                st.session_state["defectscope_result"] = run_pipeline(
                    RunRequest(**payload))
            st.session_state["defectscope_image"] = image_file
            st.session_state["defectscope_is_default"] = False
        except Exception as exc:  # noqa: BLE001
            error = str(exc)

result = st.session_state.get("defectscope_result")
shown_image = st.session_state.get("defectscope_image")

if error:
    st.error(error)

if result is not None:
    st.subheader("结果摘要")
    if st.session_state.get("defectscope_is_default"):
        st.caption(
            "当前显示的是页面预载的内置 CrSBr 示例结果，无需上传即可查看；"
            "上传自己的 STEM 图像并运行后会替换为你的结果。")
    req = result.request or {}
    metrics = result.image_metrics or {}
    lattice = result.image_lattice or {}
    shape = metrics.get("shape")
    summary_lines = []
    if shape:
        line = (f"- 输入图像：{shape[0]} × {shape[1]} 像素；"
                f"标尺 {pretty(req.get('pixel_size_angstrom'))} Å/pixel；"
                f"成像模式 {pretty(req.get('imaging_mode'))}")
        px = req.get("pixel_size_angstrom")
        if px:
            line += (f"；视场约 {shape[1] * float(px) / 10:.2f} × "
                     f"{shape[0] * float(px) / 10:.2f} nm")
        summary_lines.append(line)
    summary_lines.append(
        f"- 输入化学式：{pretty(req.get('composition'))}；"
        f"空间群：{pretty(req.get('space_group'))}")
    if lattice:
        lengths = lattice.get("lengths") or []
        if len(lengths) == 2:
            unit = "Å" if lattice.get("unit") == "angstrom" else "相对单位"
            summary_lines.append(
                f"- 图像 2D 晶格：a = {lengths[0]:.3f} {unit}，"
                f"b = {lengths[1]:.3f} {unit}，夹角 {lattice.get('angle_deg', 0):.2f}°")
    obs = result.observed or {}
    if obs.get("ok"):
        unit_label = "Å" if obs.get("unit") == "angstrom" else "相对单位"
        cell_lengths = obs.get("cell_lengths") or [0, 0, 0]
        repeats = obs.get("cell_repeats") or [0, 0]
        species_counts = obs.get("species_counts") or {}
        species_text = ""
        if species_counts:
            species_text = "；元素标注：" + "、".join(
                f"{name} {int(count)}"
                for name, count in sorted(species_counts.items()))
        summary_lines.append(
            f"- 观测大结构（整幅图像周期超胞）："
            f"{obs.get('n_column_sites', obs.get('n_sites', 0))} 个投影列位点，"
            f"观测到 {obs.get('n_columns', 0)} 列，"
            f"缺失列/空位 {obs.get('n_vacancies', 0)} 列"
            f"（{100.0 * float(obs.get('vacancy_fraction', 0.0)):.1f}%）；"
            f"大单胞 {repeats[0]} × {repeats[1]} 个原胞"
            f"（{cell_lengths[0]:.2f} × {cell_lengths[1]:.2f} {unit_label}）；"
            f"结构原子 {obs.get('n_atoms', 0)} 个{species_text}")
    elif obs.get("reason"):
        summary_lines.append(
            f"- 观测大结构：未生成（{pretty(obs.get('reason'))}）")
    selected = next(
        (c for c in result.candidates if c.id == result.selected_candidate),
        None)
    if result.candidates:
        line = (f"- 3D 候选：共 {len(result.candidates)} 个；"
                f"选中 {pretty(result.selected_candidate)}")
        if selected is not None:
            if selected.score is not None:
                line += f"，综合得分 {selected.score:.5f}"
            if selected.pattern_score is not None:
                line += f"，投影相似度 {selected.pattern_score:.3f}"
        summary_lines.append(line)
    elif obs.get("ok"):
        summary_lines.append(
            "- 3D 候选：已跳过，SIREN 直接分析右侧的观测大结构")
    else:
        summary_lines.append("- 3D 候选：未生成")
    if result.siren is None:
        summary_lines.append("- SIREN：本次未运行")
    elif not result.siren.ok:
        summary_lines.append(f"- SIREN：运行失败（{result.siren.error or '未知错误'}）")
    else:
        sm = result.siren.summary or {}
        summary_lines.append(
            f"- SIREN：参考状态 {pretty(sm.get('reference_state'))}，"
            f"参考质量 {pretty(sm.get('reference_quality'))}；"
            f"原子数 {sm.get('n_atoms', '-')}，"
            f"标记原子 {sm.get('n_atom_flags_all', '-')}，"
            f"空位 ghost 行 {sm.get('n_ghosts', '-')}；"
            f"点/线/面/体 = {sm.get('n_flag_point', '-')}/"
            f"{sm.get('n_flag_line', '-')}/{sm.get('n_flag_plane', '-')}/"
            f"{sm.get('n_flag_volume', '-')}")
    st.markdown("\n".join(summary_lines))
    toast_messages = []
    if lattice:
        lengths = lattice.get("lengths") or []
        if len(lengths) == 2 and min(lengths) < 1.0:
            toast_messages.append((
                "检测到小于 1 Å 的 2D 晶格周期；请检查 Å/pixel 或图像是否被缩放。",
                "⚠️"))
    for warning in result.warnings:
        if warning.startswith("no user CIF was supplied"):
            continue
        if warning.startswith("the observed cell is one 2D layer"):
            continue
        if warning.startswith("top two candidates"):
            toast_messages.append((
                "前两个候选得分几乎相同，当前选中的结构存在歧义。", "⚠️"))
            continue
        if warning.startswith("automatic 3D candidate generation produced no structure"):
            toast_messages.append((
                "自动生成 3D 候选失败：请检查 Å/pixel，或尝试把空间群留空。",
                "⚠️"))
            continue
        if warning.startswith("no candidate 3D structure was supplied or generated"):
            continue
        toast_messages.append((str(warning), "⚠️"))
    toast_key = f"defectscope_toast_{result.run_id}"
    if toast_messages and not st.session_state.get(toast_key):
        for message, icon in toast_messages:
            st.toast(message, icon=icon)
        st.session_state[toast_key] = True

    observed_cif = (
        (obs.get("paths") or {}).get("observed_cif")
        if obs.get("ok") else None
    )
    candidate_source = None
    if selected is not None:
        candidate_source = selected.source
    elif result.candidates:
        candidate_source = result.candidates[0].source
    viewer_options = []
    if observed_cif and Path(observed_cif).exists():
        viewer_options.append("观测大结构")
    if candidate_source and Path(candidate_source).exists():
        viewer_options.append("理想候选（参考）")
    viewer_path = None
    viewer_label = ""
    if len(viewer_options) > 1:
        viewer_choice = st.radio(
            "右侧结构", viewer_options, horizontal=True,
            label_visibility="collapsed")
        viewer_label = viewer_choice
        viewer_path = (
            observed_cif if viewer_choice == "观测大结构"
            else candidate_source)
    elif viewer_options:
        viewer_label = viewer_options[0]
        viewer_path = (
            observed_cif if viewer_label == "观测大结构"
            else candidate_source)

    left, right = st.columns([1, 1], gap="large")
    with left:
        if shown_image is not None:
            st.image(shown_image, caption="输入 STEM 图像", use_container_width=True)
        else:
            st.info("没有可显示的输入图像。")
    with right:
        if viewer_path and Path(viewer_path).exists():
            try:
                viewer_mode = st.radio(
                    "显示引擎", ["MatterViz", "Plotly"],
                    horizontal=True, label_visibility="collapsed")
                siren_output_path = None
                if viewer_label == "观测大结构" and result.siren is not None:
                    candidate_path = result.siren.output_path
                    if candidate_path and Path(candidate_path).exists():
                        siren_output_path = candidate_path
                ghost_count = 0
                if siren_output_path:
                    ghost_count = int(
                        ((result.siren.summary or {}).get("n_ghosts", 0))
                        if result.siren else 0) or 0
                if viewer_mode == "MatterViz":
                    components.html(
                        matterviz_html(
                            viewer_path, siren_output=siren_output_path),
                        height=580, scrolling=False)
                else:
                    fig = structure_figure(
                        viewer_path, siren_output=siren_output_path)
                    st.plotly_chart(
                        fig, use_container_width=True,
                        config={"displayModeBar": True, "scrollZoom": True})
                if viewer_label == "观测大结构":
                    ghost_note = (
                        f"；Va 原子/空心圆为 SIREN 标出的空位（{ghost_count} 个 ghost 位点）"
                        if ghost_count else "")
                    st.caption(
                        "观测大结构：整幅图像的最大晶格周期超胞（显示实测原子列"
                        f"{ghost_note}）；拖动旋转，滚轮缩放")
                else:
                    st.caption(
                        "理想候选结构（仅作参考）；拖动旋转，滚轮缩放")
            except Exception as exc:  # noqa: BLE001
                st.error(f"3D 结构显示失败：{exc}")
        elif viewer_options:
            st.info("结构文件不存在。")
        else:
            st.info("没有可显示的 3D 结构。")

    observed_overlay = (
        (obs.get("paths") or {}).get("observed_overlay")
        if obs.get("ok") else None
    )
    if observed_overlay and Path(observed_overlay).exists():
        with st.expander("观测位点叠加图（彩色=按元素标注的观测列，红=缺失列）"):
            st.image(
                observed_overlay,
                caption="绿色轮廓为观测大单胞；整幅图像被当作一个周期超胞处理",
                use_container_width=True)

    if result.candidates:
        st.subheader("候选排序（理想晶体参考）")
        rows = []
        for c in result.candidates:
            rows.append({
                "候选": pretty(c.id),
                "Zone": c.zone_axis or "-",
                "综合得分": None if c.score is None else round(c.score, 5),
                "晶格误差": None if c.lattice_error is None else round(c.lattice_error, 5),
                "投影相似度": None if c.pattern_score is None else round(c.pattern_score, 4),
                "2D 晶格长度 (Å)": " / ".join(f"{v:.3f}" for v in c.lattice_lengths_angstrom),
                "组成": c.composition or "",
                "说明": pretty("; ".join(c.notes)),
            })
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.write(f"选中：**{pretty(result.selected_candidate)}**")

    if result.siren is not None:

        st.subheader("SIREN")
        if obs.get("ok"):
            st.caption("SIREN 输入：右侧的观测大结构（整幅图像周期超胞）")
        if not result.siren.ok:
            st.error(result.siren.error or "SIREN failed")
        else:
            sm = result.siren.summary or {}
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("参考状态", pretty(sm.get("reference_state", "-")))
            c2.metric("参考质量", pretty(sm.get("reference_quality", "-")))
            c3.metric("原子数", sm.get("n_atoms", "-"))
            c4.metric("标记原子", sm.get("n_atom_flags_all", "-"))
            c5.metric("空位 ghost 行", sm.get("n_ghosts", "-"))
            with st.expander("SIREN 摘要 JSON（保留原始字段名）"):
                st.json(sm)
    with st.expander("完整结果 JSON（保留原始字段名）"):
        st.json(json.loads(result.model_dump_json()))
