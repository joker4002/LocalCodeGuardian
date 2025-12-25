from __future__ import annotations

import json
import time

import plotly.express as px
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh


def main() -> None:
    st.set_page_config(page_title="Local-Code-Guardian", layout="wide")

    st.title("Local-Code-Guardian")

    with st.sidebar:
        st.header("Inputs")
        backend_url = st.text_input("Backend URL", value="http://localhost:8000")
        repo_path = st.text_input("Git repo path (optional)")
        top_k = st.number_input("Top-K", min_value=1, max_value=20, value=5)
        prompt = st.text_area("Custom prompt (optional)", height=120)

        st.divider()
        st.header("Runtime")
        refresh_s = st.number_input(
            "Refresh interval (s)", min_value=1, max_value=30, value=2
        )
        enable_refresh = st.checkbox("Auto-refresh", value=True)

    if enable_refresh:
        st_autorefresh(interval=int(refresh_s * 1000), key="runtime-refresh")

    runtime_col, _ = st.columns([1, 3])
    with runtime_col:
        _render_runtime_panel(backend_url)

    col_code, col_report = st.columns([1, 1])

    with col_code:
        st.subheader("Code")
        code = st.text_area("Paste code here", height=400)
        submit = st.button("Audit", type="primary")

    with col_report:
        st.subheader("Report")
        report_placeholder = st.empty()
        timings_placeholder = st.empty()

    st.subheader("Vector Space (PCA 2D)")
    plot_placeholder = st.empty()

    if submit:
        if not code.strip():
            st.warning("Please paste some code.")
            return

        payload = {
            "code": code,
            "prompt": prompt,
            "repo_path": repo_path if repo_path.strip() else None,
            "top_k": int(top_k),
        }

        t0 = time.perf_counter()
        try:
            resp = requests.post(f"{backend_url.rstrip('/')}/audit", json=payload, timeout=600)
        except requests.RequestException as exc:
            report_placeholder.error(f"Backend not reachable: {exc}")
            return
        rtt = float(time.perf_counter() - t0)

        if resp.status_code != 200:
            report_placeholder.error(
                f"Backend error {resp.status_code}:\n{resp.text[:2000]}"
            )
            return

        data = resp.json()
        report_placeholder.markdown(data.get("report", ""))

        timings = data.get("timings") or {}
        timings["http_rtt_s"] = rtt
        timings_placeholder.json(timings)

        points = data.get("points") or []
        if points:
            df = {
                "x": [p["x"] for p in points],
                "y": [p["y"] for p in points],
                "path": [p.get("path") for p in points],
                "is_new": [p.get("is_new") for p in points],
            }
            fig = px.scatter(
                df,
                x="x",
                y="y",
                color="is_new",
                hover_data=["path"],
                title="Embeddings (PCA)",
            )
            plot_placeholder.plotly_chart(fig, use_container_width=True)
        else:
            plot_placeholder.info("No vectors yet. Provide a repo_path to build the index.")

        with st.expander("Raw response"):
            st.code(json.dumps(data, ensure_ascii=False, indent=2), language="json")


def _render_runtime_panel(backend_url: str) -> None:
    st.subheader("CPU/GPU")

    try:
        resp = requests.get(f"{backend_url.rstrip('/')}/health", timeout=3)
    except requests.RequestException as exc:
        st.error(f"/health unreachable: {exc}")
        return

    if resp.status_code != 200:
        st.error(f"/health error {resp.status_code}: {resp.text[:500]}")
        return

    data = resp.json()
    cpu = data.get("cpu") or {}
    ram = data.get("ram") or {}
    proc = data.get("process") or {}
    gpus = data.get("gpu")

    st.metric("CPU %", f"{cpu.get('percent', 0):.1f}")
    st.metric("RAM %", f"{ram.get('percent', 0):.1f}")
    st.metric("Proc RSS (MB)", f"{(proc.get('rss', 0) / (1024**2)):.0f}")

    if isinstance(gpus, list) and gpus:
        gpu0 = gpus[0]
        used_gb = gpu0.get("mem_used", 0) / (1024**3)
        total_gb = gpu0.get("mem_total", 1) / (1024**3)
        st.metric("GPU %", f"{gpu0.get('util_gpu', 0):.0f}")
        st.metric("VRAM (GB)", f"{used_gb:.2f} / {total_gb:.2f}")
    else:
        st.info("GPU metrics unavailable (NVML not accessible).")


if __name__ == "__main__":
    main()
