"""Areas: every area the pipeline has processed or is processing, with its status; open one, or add a new one."""

import json

import streamlit as st

from common import RUNS, list_runs, load_table, mtime, pipeline_steps, run_label
import jobs
from viz import answer, empty_state, fmt_date, note

ready = set(list_runs())
names = sorted((p.name for p in RUNS.iterdir() if p.is_dir() and ((p / "config_used.json").exists()
                                                                   or (p / jobs.JOB).exists())), reverse=True) \
    if RUNS.exists() else []

answer(f"{len(ready)} area{'s' if len(ready) != 1 else ''} ready" if names else "No areas yet",
       [("layers", f"{len(names)} processed or in progress")] if names else None)
if st.button("Add a new area", icon=":material/add_location_alt:", type="primary"):
    st.switch_page("app_pages/new_area.py")

if not names:
    empty_state("No area processed yet", "Draw or pick an area and CropAcre runs every step for you: satellite "
                "images, field boundaries, crop types, the field-check sample.", icon="add_location_alt",
                page="app_pages/new_area.py", label="Add an area")
    st.stop()


def open_area(name: str):
    st.session_state.run = name
    st.session_state.pop("season", None)


for name in names:
    rd = RUNS / name
    job = jobs.refresh(rd) if (rd / jobs.JOB).exists() else None
    state = "ready" if name in ready else ("processing" if job and job.get("state") == "running" else "stopped")
    meta = json.loads((rd / "s2_meta.json").read_text()) if (rd / "s2_meta.json").exists() else {}
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.subheader(run_label(name), anchor=False, width="content")
            st.badge({"ready": "Ready", "processing": "Processing", "stopped": "Stopped before the end"}[state],
                     icon={"ready": ":material/check_circle:", "processing": ":material/progress_activity:",
                           "stopped": ":material/error:"}[state],
                     color={"ready": "green", "processing": "blue", "stopped": "orange"}[state])
            if name == st.session_state.get("run"):
                st.badge("Open now", icon=":material/visibility:", color="gray")
        facts = []
        if meta.get("start"):
            facts.append(f":material/calendar_month: {fmt_date(meta['start'])} to {fmt_date(meta['end'])}")
        if meta.get("dates"):
            facts.append(f":material/satellite_alt: {len(meta['dates'])} images, newest {fmt_date(meta['dates'][-1])}")
        f = load_table(str(rd / "fields.gpkg"), mtime(rd / "fields.gpkg"))
        if f is not None:
            facts.append(f":material/grid_on: {len(f):,} fields, {f.acres.sum():,.0f} acres")
        if facts:
            st.markdown(":small[:gray[" + "\u2003".join(facts) + "]]")
        with st.container(horizontal=True, gap="small"):
            for i, (step, ok) in enumerate(pipeline_steps(rd), 1):
                st.badge(f"{i}. {step}", icon=":material/check:" if ok else ":material/schedule:",
                         color="green" if ok else "gray")
        if state == "ready":
            if st.button("Open", key=f"open_{name}", icon=":material/arrow_forward:", on_click=open_area,
                         args=(name,), type="primary" if name != st.session_state.get("run") else "secondary"):
                st.switch_page("app_pages/overview.py")
        else:
            note("Still running in the pipeline: its pages open when it finishes." if state == "processing" else
                 "The run ended early, often on a slow satellite download. Restart it from New area.")
            st.page_link("app_pages/new_area.py", label="Follow it on New area", icon=":material/arrow_forward:")
