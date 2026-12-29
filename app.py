

import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).parent / "data"

# Categorical palette, validated for colour-vision deficiency.
# Slots are assigned in fixed order and never cycled.
INK = "#191919"
INK_SOFT = "#666666"
GOOD = "#006c10"
CRITICAL = "#dc3c3d"
HAIRLINE = "#e7e7e7"



# Page configuration
st.set_page_config(
    page_title="SAPS Crime Workload Dashboard",
    page_icon="chart_with_upwards_trend",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
      .block-container {{ padding-top: 2.2rem; max-width: 1400px; }}

      .kpi-row {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
        gap: 14px;
        margin: 0.5rem 0 1.6rem 0;
      }}
      .kpi {{
        border: 1px solid {HAIRLINE};
        border-radius: 10px;
        padding: 16px 18px;
        background: #ffffff;
      }}
      .kpi-label {{
        font-size: 0.73rem;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: {INK_SOFT};
        margin-bottom: 6px;
      }}
      .kpi-value {{
        font-size: 1.8rem;
        font-weight: 600;
        line-height: 1.1;
        color: {INK};
      }}
      .kpi-sub {{
        font-size: 0.77rem;
        color: {INK_SOFT};
        margin-top: 5px;
      }}
      .kpi-up   {{ color: {CRITICAL}; font-weight: 600; }}
      .kpi-down {{ color: {GOOD};     font-weight: 600; }}

      .caption-note {{
        font-size: 0.8rem;
        color: {INK_SOFT};
        border-left: 3px solid {HAIRLINE};
        padding-left: 12px;
        margin-top: 0.4rem;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)
# Data loading
@st.cache_data
def load_data():
    """Load the artefacts written by prepare_data.py."""
    needed = ("predictions.csv", "station_summary.csv", "model_results.json")
    missing = [n for n in needed if not (DATA_DIR / n).exists()]
    if missing:
        return None, None, missing

    predictions = pd.read_csv(DATA_DIR / "predictions.csv")
    with open(DATA_DIR / "model_results.json") as f:
        results = json.load(f)
    return predictions, results, []


predictions, results, missing = load_data()

if missing:
    st.error(
        "The dashboard cannot start because these files are missing from "
        f"`data/`: {', '.join(missing)}.\n\n"
        "Run `python prepare_data.py` first."
    )
    st.stop()



# Sidebar filters

st.sidebar.markdown("### Filters")

all_provinces = sorted(predictions["Province"].unique())
chosen_provinces = st.sidebar.multiselect(
    "Province",
    options=all_provinces,
    default=all_provinces,
    help="Leave all selected for a national view.",
)
if not chosen_provinces:
    chosen_provinces = all_provinces

# District options depend on the provinces chosen, so a planner never sees
# districts that cannot appear in the current view.
district_pool = sorted(
    predictions.loc[predictions["Province"].isin(chosen_provinces), "District"]
    .unique()
)
chosen_districts = st.sidebar.multiselect(
    "District",
    options=district_pool,
    default=[],
    help="Leave empty to include every district in the chosen provinces.",
)
if not chosen_districts:
    chosen_districts = district_pool

all_offences = sorted(predictions["Crime_Category"].unique())
chosen_offences = st.sidebar.multiselect(
    "Offence type",
    options=all_offences,
    default=[],
    help="Leave empty to include all offence types.",
)
if not chosen_offences:
    chosen_offences = all_offences

st.sidebar.markdown("---")
top_n = st.sidebar.slider(
    "Stations shown in the ranking",
    min_value=10, max_value=100, value=25, step=5,
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Figures are modelled estimates of **reported** crime volume for the "
    "January to March quarter. They support planning; they do not predict "
    "where individual crimes will occur."
)


view = predictions[
    predictions["Province"].isin(chosen_provinces)
    & predictions["District"].isin(chosen_districts)
    & predictions["Crime_Category"].isin(chosen_offences)
].copy()

if view.empty:
    st.warning("No records match the current filters. Widen the selection.")
    st.stop()

# Rebuild the station rollup from the filtered rows, so the ranking always
# reflects the offence types actually selected rather than the full set.
ranked = (
    view.groupby(["Station", "District", "Province"])
        .agg(
            predicted=("predicted", "sum"),
            actual=("actual", "sum"),
            previous=("previous", "sum"),
        )
        .reset_index()
)

# The real year-on-year change: what was recorded against last year.
ranked["actual_change"] = ranked["actual"] - ranked["previous"]
ranked["actual_change_pct"] = (
    ranked["actual_change"] / ranked["previous"].replace(0, pd.NA) * 100
).fillna(0)

# The model's miss, kept strictly separate from the change above.
ranked["model_error"] = ranked["predicted"] - ranked["actual"]
ranked["model_error_pct"] = (
    ranked["model_error"] / ranked["actual"].replace(0, pd.NA) * 100
).fillna(0)

ranked = ranked.sort_values("predicted", ascending=False).reset_index(drop=True)
ranked.insert(0, "Rank", range(1, len(ranked) + 1))


st.title("SAPS Quarterly Crime Workload")
st.markdown(
    f"<p style='color:{INK_SOFT}; font-size:0.95rem; margin-top:-0.6rem;'>"
    "Modelled crime volume per police station for the January to March "
    "quarter, to support personnel and resource allocation."
    "</p>",
    unsafe_allow_html=True,
)
# KPI row
total_predicted = ranked["predicted"].sum()
total_actual = ranked["actual"].sum()
total_previous = ranked["previous"].sum()

yoy = total_actual - total_previous
yoy_pct = (yoy / total_previous * 100) if total_previous else 0
err = total_predicted - total_actual
err_pct = (err / total_actual * 100) if total_actual else 0
busiest = ranked.iloc[0]

yoy_class = "kpi-up" if yoy > 0 else "kpi-down"
yoy_sign = "+" if yoy > 0 else ""
err_sign = "+" if err > 0 else ""

offence_label = (
    "all offence types" if len(chosen_offences) == len(all_offences)
    else f"{len(chosen_offences)} offence type"
      + ("s" if len(chosen_offences) != 1 else "")
)

st.markdown(
    f"""
    <div class="kpi-row">
      <div class="kpi">
        <div class="kpi-label">Predicted</div>
        <div class="kpi-value">{total_predicted:,.0f}</div>
        <div class="kpi-sub">Model estimate, {offence_label}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Recorded</div>
        <div class="kpi-value">{total_actual:,.0f}</div>
        <div class="kpi-sub">Model was {err_sign}{err_pct:.1f}% against this</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Year-on-year change</div>
        <div class="kpi-value {yoy_class}">{yoy_sign}{yoy:,.0f}</div>
        <div class="kpi-sub">{yoy_sign}{yoy_pct:.1f}% on Q4 2025, recorded</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Stations in view</div>
        <div class="kpi-value">{len(ranked):,}</div>
        <div class="kpi-sub">{len(chosen_provinces)} of 9 provinces</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Highest burden</div>
        <div class="kpi-value" style="font-size:1.25rem;">{busiest['Station']}</div>
        <div class="kpi-sub">{busiest['predicted']:,.0f} predicted incidents</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Station ranking table
st.subheader("Station workload ranking")
st.markdown(
    "<div class='caption-note'>Ranked by predicted incident volume for the "
    "selected offence types. <b>Year-on-year change</b> compares what was "
    "recorded against last year, so it is the real movement. "
    "<b>Model error</b> is how far the prediction sat from the recorded "
    "figure, reported separately so the two are never confused.</div>",
    unsafe_allow_html=True,
)
st.write("")

table = ranked.head(top_n).rename(columns={
    "predicted": "Predicted",
    "actual": "Recorded",
    "previous": "Last year",
    "actual_change": "YoY change",
    "actual_change_pct": "YoY %",
    "model_error": "Model error",
    "model_error_pct": "Error %",
})

st.dataframe(
    table[["Rank", "Station", "District", "Province",
           "Predicted", "Recorded", "Last year",
           "YoY change", "YoY %", "Model error", "Error %"]],
    hide_index=True,
    width="stretch",
    height=min(640, 36 * len(table) + 40),
    column_config={
        "Rank": st.column_config.NumberColumn(width="small"),
        "Predicted": st.column_config.NumberColumn(
            format="%.0f",
            help="Model estimate of reported incidents this quarter",
        ),
        "Recorded": st.column_config.NumberColumn(
            format="%.0f", help="What SAPS actually recorded in Q4 2026",
        ),
        "Last year": st.column_config.NumberColumn(
            format="%.0f", help="Recorded in Q4 2025",
        ),
        "YoY change": st.column_config.NumberColumn(
            format="%+.0f", help="Recorded minus last year: the real change",
        ),
        "YoY %": st.column_config.NumberColumn(format="%+.1f%%"),
        "Model error": st.column_config.NumberColumn(
            format="%+.0f",
            help="Predicted minus recorded. Negative means the model "
                 "under-estimated this station.",
        ),
        "Error %": st.column_config.NumberColumn(format="%+.1f%%"),
    },
)

st.download_button(
    "Download this ranking as CSV",
    data=ranked.to_csv(index=False).encode("utf-8"),
    file_name="station_workload_ranking.csv",
    mime="text/csv",
)

# Honesty panel: where the model is weakest

with st.expander("How accurate is this ranking?"):
    acc = pd.DataFrame(results["accuracy_by_station_size"])
    acc = acc.rename(columns={
        "group": "Station group",
        "stations": "Stations",
        "mean_error_pct": "Mean error %",
        "mean_abs_error": "Mean absolute error",
    })
    st.dataframe(
        acc, hide_index=True, width="stretch",
        column_config={
            "Mean error %": st.column_config.NumberColumn(format="%+.1f%%"),
            "Mean absolute error": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    st.markdown(
        "The model tends to **under-estimate the very busiest stations**. "
        "Tree ensembles pull extreme values toward the middle of the range, "
        "and the stations at the top of this ranking are exactly those "
        "extremes. The ordering of stations remains reliable; the absolute "
        "figures at the top of the table should be read as a floor rather "
        "than a precise forecast."
    )