"""Streamlit workbench for inspecting actual predictions, replays and metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from arc_reasoning.arc2.perception import background, grid, objects
from arc_reasoning.arc2.synthesis import solve
from arc_reasoning.arc2.task import parse_task
from arc_reasoning.core.registry import collect
from arc_reasoning.visualization.grids import figure

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="ARC Reasoning Lab", page_icon="◈", layout="wide")

st.markdown(
    """<style>
    div[data-testid="stMetric"] {background:#182534; border:1px solid #2a3b52;
      border-radius:14px; padding:16px 20px}
    div[data-testid="stPlotlyChart"] {border:1px solid #2a3b52; border-radius:14px}
    .hero {padding:2rem 2.4rem; background:linear-gradient(115deg,#1a2c41,#152435);
      border:1px solid #344964; border-radius:18px; margin-bottom:1.4rem}
    .hero h1 {font-size:clamp(2.3rem,5vw,4rem); line-height:1.04; letter-spacing:-.05em; margin:.4rem 0}
    .hero p {color:#b8ccde; font-size:1.12rem; max-width:700px; margin:.6rem 0}
    label[data-testid="stWidgetLabel"] p {font-weight:650}
    </style>""",
    unsafe_allow_html=True,
)


def overview() -> None:
    st.markdown(
        """<div class="hero"><h1>ARC Reasoning Lab</h1>
        <p>Trace how a symbolic solver induces grid transformations and how an agent
        learns the consequences of its actions.</p></div>""",
        unsafe_allow_html=True,
    )
    left, right = st.columns(2)
    with left:
        st.subheader("ARC-AGI-2 · Static reasoning")
        st.write("Infer a grid transformation from demonstrations, then predict unseen outputs.")
    with right:
        st.subheader("ARC-AGI-3 · Interactive reasoning")
        st.write(
            "Explore a game through valid actions, learn state transitions, and plan within a budget."
        )
    st.divider()
    st.subheader("Architecture")
    selected = st.segmented_control(
        "Follow the data flow",
        ["Static synthesis", "Interactive agent"],
        default="Static synthesis",
    )
    paths = {
        "Static synthesis": (
            "Task JSON → Blind task → Typed DSL → Exact-match judge",
            "The judge keeps test labels outside the solver. Candidate traces expose the search.",
        ),
        "Interactive agent": (
            "SDK or toy adapter → State encoder → Episodic memory → Policy",
            "Each observed transition updates the model and the replay records what happened.",
        ),
    }
    if selected:
        title, detail = paths[selected]
        st.code(title, language=None)
        st.write(detail)


def task_explorer() -> None:
    st.title("Task explorer")
    directory = ROOT / "data/ARC-AGI-2/data"
    group = st.selectbox(
        "Task collection", ["Synthetic example", "Public training", "Public evaluation"]
    )
    is_example = group == "Synthetic example"
    paths = (
        [ROOT / "examples/rotate_recolor.json"]
        if is_example
        else sorted(
            (directory / ("training" if group == "Public training" else "evaluation")).glob(
                "*.json"
            )
        )
    )
    if not paths:
        st.info("Download the official public dataset using the README instructions.")
        return
    path = st.selectbox("Task ID", paths, format_func=lambda p: p.stem)
    payload = json.loads(path.read_text(encoding="utf-8"))
    task = parse_task(path.stem, payload)
    outlines = st.toggle("Show object boundaries", value=True)
    st.subheader("Demonstrations")
    for idx, (source, target) in enumerate(task.demos, 1):
        left, right = st.columns(2)
        left.plotly_chart(
            figure(source, f"Input {idx}", outlines=objects(source) if outlines else ())
        )
        right.plotly_chart(figure(target, f"Output {idx}"))
    show_labels = st.checkbox("Show offline evaluation answers", value=False)
    result = solve(task)
    st.subheader("Test predictions")
    for i, (query, candidates) in enumerate(zip(task.queries, result.attempts, strict=False), 1):
        cols = st.columns(2 + len(candidates) if show_labels else 1 + len(candidates))
        cols[0].plotly_chart(figure(query, f"Test input {i}"))
        for idx, value in enumerate(candidates, 1):
            cols[idx].plotly_chart(figure(value, f"Attempt {idx}"))
        if show_labels:
            cols[-1].plotly_chart(figure(grid(payload["test"][i - 1]["output"]), "Offline answer"))
    if not all(result.attempts):
        st.warning("Search ended without a consistent prediction for every test input.")
    a, b, c = st.columns(3)
    a.metric("Candidates examined", result.examined)
    b.metric("Candidates pruned", result.pruned)
    c.metric("Search time", f"{result.seconds:.3f} s")
    with st.expander("Selected programs and search trace", expanded=True):
        st.caption(result.status.replace("_", " "))
        for program in result.selected:
            st.code(program.to_json(), language="json")
        st.dataframe([c.record() for c in result.trace])
    with st.expander("Detected objects"):
        st.write(f"Modal background color {background(task.queries[0])}")
        st.table(
            [
                {"color": o.color, "area": o.area, "box": str(o.box)}
                for o in objects(task.queries[0])
            ]
        )


def replay_explorer() -> None:
    st.title("Environment explorer")
    paths = sorted((ROOT / "results").glob("*/replays.json"))
    paths += sorted((ROOT / "official-smoke").glob("*/replays.json"))
    if not paths:
        st.info("Run an interactive experiment to generate replays.")
        return
    path = st.selectbox("Experiment", paths, format_func=lambda p: p.parent.name)
    run = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
    st.caption(f"Environment source · {run['dataset']['mode']}")
    runs = json.loads(path.read_text(encoding="utf-8"))
    selected = st.selectbox(
        "Episode", runs, format_func=lambda r: f"{r['game']} · seed {r['seed']}"
    )
    if not selected["initial"]:
        st.warning(selected["error"])
        return
    memory = selected["memory"]
    events = memory["events"]
    idx = st.slider("Replay step", 0, len(events), 0) if events else 0
    event = events[idx - 1] if idx else {}
    obs = event.get(
        "observation",
        selected["initial"]
        if not idx
        else events[idx - 2].get("observation", selected["initial"])
        if idx > 1
        else selected["initial"],
    )
    frame = st.selectbox(
        "Frame within step", range(len(obs["frames"])), index=len(obs["frames"]) - 1
    )
    left, right = st.columns([3, 2])
    left.plotly_chart(
        figure(
            obs["frames"][frame],
            f"{obs['state']} · level {obs['levels_completed']}",
            interactive_game=True,
        )
    )
    with right:
        st.subheader("Decision")
        st.write(event.get("hypothesis", "Initial observation").replace("_", " "))
        st.json({k: v for k, v in event.items() if k != "observation"}, expanded=True)
    st.subheader("Action timeline")
    st.dataframe(
        [
            {
                k: e.get(k)
                for k in (
                    "step",
                    "observation_id",
                    "action",
                    "actual_outcome",
                    "decision",
                    "advanced",
                    "remaining_budget",
                )
            }
            for e in events
        ]
    )
    with st.expander("Learned transitions and final episodic memory"):
        st.json({k: v for k, v in memory.items() if k != "events"}, expanded=False)


def comparison() -> None:
    st.title("Experiment comparison")
    runs = collect(ROOT / "results")
    if not runs:
        st.info("Run the experiment suite to populate this view.")
        return
    groups = sorted(
        {(r["benchmark"], r["dataset"].get("split", r["dataset"].get("mode"))) for r in runs}
    )
    benchmark, group = st.selectbox(
        "Benchmark and subset", groups, format_func=lambda g: " · ".join(g)
    )
    runs = [
        r
        for r in runs
        if (r["benchmark"], r["dataset"].get("split", r["dataset"].get("mode")))
        == (benchmark, group)
    ]
    labels = {r["id"]: f"{r['algorithm']} · {r['id'][-5:]}" for r in runs}
    rows = [{"Run": labels[r["id"]], **r["metrics"]} for r in runs]
    metric = "task_exact_match" if benchmark == "arc2" else "levels_completed"
    st.plotly_chart(
        px.bar(rows, x="Run", y=metric, color="Run", title=metric.replace("_", " ").title())
    )
    details = [
        {
            "Run": labels[r["id"]],
            "seconds": d["runtime_seconds"],
            "Outcome": d["failure"] or "success",
        }
        for r in runs
        for d in r["rows"]
    ]
    st.plotly_chart(
        px.box(details, x="Run", y="seconds", points="outliers", title="Runtime distribution")
    )
    counts = [
        {"Run": row["Run"], "Outcome": outcome, "Count": count}
        for row in rows
        for outcome, count in row["failures"].items()
    ]
    if counts:
        st.plotly_chart(
            px.bar(counts, x="Run", y="Count", color="Outcome", title="Failure categories")
        )
    st.dataframe(pd.DataFrame([{**row, "failures": json.dumps(row["failures"])} for row in rows]))


def methodology() -> None:
    st.title("Research methodology")
    for filename in ("RESEARCH_METHODS.md", "EXPERIMENT_REPRODUCTION.md"):
        st.markdown((ROOT / "docs" / filename).read_text(encoding="utf-8"))


view = st.sidebar.radio(
    "Research workspace",
    ["Overview", "Task explorer", "Environment explorer", "Experiments", "Methodology"],
)
{
    "Overview": overview,
    "Task explorer": task_explorer,
    "Environment explorer": replay_explorer,
    "Experiments": comparison,
    "Methodology": methodology,
}[str(view)]()
