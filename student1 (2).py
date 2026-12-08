import streamlit as st
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


# PAGE CONFIGURATION

st.set_page_config(
    page_title="Student Performance Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)



# DESIGN / CSS

st.markdown(
    """
<style>
.main { background-color: #f5f7fb; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

[data-testid="stSidebar"] { background-color: #111827; }
[data-testid="stSidebar"] * { color: #f9fafb; }

.hero {
    padding: 1.5rem 1.8rem;
    border-radius: 16px;
    background: linear-gradient(115deg, #172554, #1d4ed8, #0f766e);
    color: white;
    margin-bottom: 1.2rem;
}
.hero h1 {
    color: #ffffff !important;
    margin: 0;
    font-size: 2rem;
}
.hero p { color: #dbeafe !important; margin-top: 0.4rem; }

div[data-testid="stMetric"] {
    background-color: #ffffff !important;
    border: 1px solid #e2e8f0;
    padding: 18px;
    border-radius: 14px;
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.06);
}
div[data-testid="stMetric"] label,
div[data-testid="stMetricLabel"] {
    color: #475569 !important;
    font-weight: 600 !important;
}
div[data-testid="stMetricValue"] {
    color: #172554 !important;
    font-weight: 700 !important;
}
div[data-testid="stMetricDelta"] { color: #0f766e !important; }

h1, h2, h3, h4 { color: #172554; }
[data-testid="stDataFrame"] {
    border: 1px solid #e2e8f0;
    border-radius: 10px;
}
.stDownloadButton button {
    background-color: #1d4ed8;
    color: white !important;
    border-radius: 9px;
    border: none;
    padding: 10px 18px;
}
.stDownloadButton button:hover {
    background-color: #1e40af;
    color: white !important;
}
.stTextInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: white;
    color: #172554;
}
.section-note { color: #64748b; font-size: 0.9rem; }
</style>
""",
    unsafe_allow_html=True,
)


# DATASET CONFIGURATION
DATASET_PATH = Path(__file__).resolve().parent / "Simple 100 Student Marks.csv"

SUBJECT_COLUMNS = {
    "maths_marks": "Mathematics",
    "science_marks": "Science",
    "english_marks": "English",
    "social_studies_marks": "Social Studies",
    "language_marks": "Language",
}
REQUIRED_COLUMNS = ["student_name", *SUBJECT_COLUMNS.keys()]



# HELPER FUNCTIONS

def load_and_prepare_data(file_path):
    """Read the fixed CSV file and validate its columns and marks."""
    raw_df = pd.read_csv(file_path)
    raw_df.columns = [str(col).strip() for col in raw_df.columns]

    missing = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing:
        raise ValueError(
            "The dataset is missing these required columns: " + ", ".join(missing)
        )

    # Keep only the fields used by this project.
    wide_df = raw_df[REQUIRED_COLUMNS].copy()

    wide_df["student_name"] = wide_df["student_name"].astype("string").str.strip()

    for col in SUBJECT_COLUMNS:
        wide_df[col] = pd.to_numeric(wide_df[col], errors="coerce")

    # Remove blank names and records with missing or invalid marks.
    wide_df = wide_df.dropna(subset=REQUIRED_COLUMNS)
    wide_df = wide_df[wide_df["student_name"] != ""]

    for col in SUBJECT_COLUMNS:
        wide_df = wide_df[wide_df[col].between(0, 100)]

    if wide_df.empty:
        raise ValueError(
            "No valid student records were found. Marks must be between 0 and 100."
        )

    # Internal long-format data makes subject-wise analysis easier.
    long_df = wide_df.melt(
        id_vars=["student_name"],
        value_vars=list(SUBJECT_COLUMNS.keys()),
        var_name="Subject_Column",
        value_name="Marks",
    )
    long_df["Subject"] = long_df["Subject_Column"].map(SUBJECT_COLUMNS)
    long_df = long_df[["student_name", "Subject", "Marks"]]

    return raw_df, wide_df.reset_index(drop=True), long_df


def make_student_summary(wide_data, pass_mark):
    """Create one performance summary row for each student."""
    summary = wide_data[["student_name"]].copy()
    mark_columns = list(SUBJECT_COLUMNS.keys())

    summary["Total_Marks"] = wide_data[mark_columns].sum(axis=1)
    summary["Average_Marks"] = wide_data[mark_columns].mean(axis=1)
    summary["Subjects_Attempted"] = len(mark_columns)
    summary["Passed_Subjects"] = wide_data[mark_columns].ge(pass_mark).sum(axis=1)
    summary["Failed_Subjects"] = wide_data[mark_columns].lt(pass_mark).sum(axis=1)
    summary["Percentage"] = summary["Average_Marks"]
    summary["Result"] = np.where(
        summary["Failed_Subjects"] == 0, "Pass", "Needs Improvement"
    )
    summary["Grade"] = pd.cut(
        summary["Percentage"],
        bins=[-0.001, 39.999, 49.999, 59.999, 69.999, 79.999, 100],
        labels=["F", "D", "C", "B", "A", "A+"],
    ).astype(str)

    return summary.sort_values(
        ["Average_Marks", "student_name"], ascending=[False, True]
    ).reset_index(drop=True)


def make_subject_summary(long_data, pass_mark):
    """Calculate performance statistics for every subject."""
    result = long_data.groupby("Subject", as_index=False).agg(
        Average_Marks=("Marks", "mean"),
        Highest_Marks=("Marks", "max"),
        Lowest_Marks=("Marks", "min"),
        Students=("student_name", "nunique"),
        Pass_Count=("Marks", lambda values: int((values >= pass_mark).sum())),
        Fail_Count=("Marks", lambda values: int((values < pass_mark).sum())),
    )
    result["Pass_Rate"] = (
        result["Pass_Count"] / (result["Pass_Count"] + result["Fail_Count"]) * 100
    )
    return result


def metric_row(items):
    columns = st.columns(len(items))
    for column, (label, value, help_text) in zip(columns, items):
        column.metric(label, value, help=help_text)



# LOAD DATASET

try:
    raw, data, long_data = load_and_prepare_data(DATASET_PATH)
except FileNotFoundError:
    st.error(
        "Dataset file not found. Keep 'Simple 100 Student Marks.csv' "
        "in the same folder as this Python file."
    )
    st.stop()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()


# SIDEBAR

with st.sidebar:
    st.markdown("## 🎓 Student Analytics")
    st.markdown("---")
    st.markdown("### ⚙️ Analysis settings")
    pass_mark = st.slider("Passing marks", min_value=0, max_value=100, value=40)
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Student Analysis",
            "Subject Analysis",
            "Rankings",
            "Data Explorer",
        ],
        index=0,
    )
    st.markdown("---")
    st.caption("Dataset: 100 student records and 5 subject fields")


# CALCULATIONS

student_summary = make_student_summary(data, pass_mark)
subject_summary = make_subject_summary(long_data, pass_mark)

total_students = data["student_name"].nunique()
total_subjects = len(SUBJECT_COLUMNS)
overall_average = long_data["Marks"].mean()
overall_pass_rate = (long_data["Marks"] >= pass_mark).mean() * 100
top_student = student_summary.iloc[0]


# PAGE HEADER

st.markdown(
    """
<div class="hero">
    <h1>🎓 Student Performance Analysis</h1>
    <p>Understand academic results through interactive data analysis and visualization.</p>
</div>
""",
    unsafe_allow_html=True,
)

# Global student filter
all_students = sorted(data["student_name"].unique().tolist())
selected_students = st.multiselect(
    "Filter by student",
    options=all_students,
    default=all_students[:3],  # Select only the first 3 students by default
)

filtered_wide = data[data["student_name"].isin(selected_students)].copy()

if filtered_wide.empty:
    st.warning("No students match the selected filter. Select at least one student.")
    st.stop()

filtered_long = long_data[long_data["student_name"].isin(selected_students)].copy()

filtered_summary = make_student_summary(filtered_wide, pass_mark)
filtered_subject_summary = make_subject_summary(filtered_long, pass_mark)


# OVERVIEW

if page == "Overview":
    st.subheader("📊 Executive Overview")
    st.caption("Key indicators for the currently selected students.")

    avg_now = filtered_long["Marks"].mean()
    pass_now = (filtered_long["Marks"] >= pass_mark).mean() * 100
    student_count = filtered_wide["student_name"].nunique()

    metric_row(
        [
            ("Students", f"{student_count}", "Unique students in the selected data"),
            ("Subjects", f"{total_subjects}", "Subjects included in the dataset"),
            (
                "Average marks",
                f"{avg_now:.1f}/100",
                "Mean of all selected subject marks",
            ),
            ("Pass rate", f"{pass_now:.1f}%", f"Passing threshold: {pass_mark} marks"),
        ]
    )

    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("#### Subject-wise average marks")
        fig = px.bar(
            filtered_subject_summary,
            x="Subject",
            y="Average_Marks",
            color="Subject",
            text_auto=".1f",
            range_y=[0, 100],
            labels={"Average_Marks": "Average marks"},
        )
        fig.update_layout(
            showlegend=False, height=370, yaxis_title="Average marks (out of 100)"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("#### Pass and fail distribution")
        outcomes = pd.DataFrame(
            {
                "Outcome": ["Pass", "Fail"],
                "Records": [
                    int((filtered_long["Marks"] >= pass_mark).sum()),
                    int((filtered_long["Marks"] < pass_mark).sum()),
                ],
            }
        )
        fig = px.pie(
            outcomes,
            names="Outcome",
            values="Records",
            hole=0.58,
            color="Outcome",
            color_discrete_map={"Pass": "#0f9d78", "Fail": "#ef6b6b"},
        )
        fig.update_layout(height=370, legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.markdown("#### Student average comparison")
        chart_data = filtered_summary.sort_values("Average_Marks")
        fig = px.bar(
            chart_data,
            x="Average_Marks",
            y="student_name",
            orientation="h",
            color="Average_Marks",
            color_continuous_scale="Blues",
            text_auto=".1f",
            range_x=[0, 100],
            labels={"student_name": "Student", "Average_Marks": "Average marks"},
        )
        fig.update_layout(height=480, coloraxis_showscale=False, yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("#### Marks distribution")
        fig = px.histogram(
            filtered_long, x="Marks", nbins=10, color_discrete_sequence=["#2563eb"]
        )
        fig.add_vline(
            x=pass_mark,
            line_dash="dash",
            line_color="#ef4444",
            annotation_text=f"Pass mark: {pass_mark}",
        )
        fig.update_layout(
            height=480, xaxis_title="Marks", yaxis_title="Number of subject marks"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Top-performing students")
    st.dataframe(
        filtered_summary[
            [
                "student_name",
                "Total_Marks",
                "Average_Marks",
                "Percentage",
                "Grade",
                "Result",
            ]
        ]
        .head(5)
        .round(2),
        use_container_width=True,
        hide_index=True,
    )

    top_row = filtered_summary.iloc[0]
    st.success(
        f"Current insight: {top_row['student_name']} has the highest average "
        f"({top_row['Average_Marks']:.1f} marks) among the selected students."
    )


# INDIVIDUAL STUDENT ANALYSIS

elif page == "Student Analysis":
    st.subheader("👤 Individual Student Performance")
    names = sorted(filtered_wide["student_name"].unique().tolist())
    chosen = st.selectbox("Select a student", names)

    one_wide = filtered_wide[filtered_wide["student_name"] == chosen].copy()
    one_long = filtered_long[filtered_long["student_name"] == chosen].copy()
    one_summary = make_student_summary(one_wide, pass_mark).iloc[0]

    metric_row(
        [
            (
                "Total marks",
                f"{one_summary['Total_Marks']:.0f}/500",
                "Total across five subjects",
            ),
            (
                "Average",
                f"{one_summary['Average_Marks']:.1f}",
                "Average across five subjects",
            ),
            (
                "Percentage",
                f"{one_summary['Percentage']:.1f}%",
                "Average assuming each subject is out of 100",
            ),
            ("Grade", one_summary["Grade"], "Grade based on average percentage"),
        ]
    )

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("#### Subject-wise marks")
        fig = px.bar(
            one_long,
            x="Subject",
            y="Marks",
            color="Subject",
            text="Marks",
            range_y=[0, 100],
        )
        fig.update_layout(showlegend=False, height=380, yaxis_title="Marks")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("#### Performance against pass mark")
        colors = [
            "#0f9d78" if mark >= pass_mark else "#ef6b6b" for mark in one_long["Marks"]
        ]
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=one_long["Subject"],
                y=one_long["Marks"],
                name="Marks",
                marker_color=colors,
            )
        )
        fig.add_hline(
            y=pass_mark,
            line_dash="dash",
            line_color="#334155",
            annotation_text=f"Pass mark: {pass_mark}",
        )
        fig.update_layout(height=380, yaxis=dict(range=[0, 100]), yaxis_title="Marks")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Student result details")
    detail = one_long[["student_name", "Subject", "Marks"]].copy()
    detail["Result"] = np.where(detail["Marks"] >= pass_mark, "Pass", "Fail")
    detail = detail.rename(columns={"student_name": "Student"})
    st.dataframe(detail, use_container_width=True, hide_index=True)

    if one_summary["Failed_Subjects"] > 0:
        failed_subjects = one_long.loc[
            one_long["Marks"] < pass_mark, "Subject"
        ].tolist()
        st.warning("Subjects needing attention: " + ", ".join(failed_subjects))
    else:
        st.success("This student has passed all five subjects.")


# SUBJECT ANALYSIS

elif page == "Subject Analysis":
    st.subheader("📚 Subject-wise Performance Analysis")
    st.caption("Compare average scores, score ranges and pass rates across subjects.")

    s = filtered_subject_summary.copy()

    left, right = st.columns(2)
    with left:
        fig = px.bar(
            s.sort_values("Average_Marks"),
            x="Subject",
            y="Average_Marks",
            color="Average_Marks",
            color_continuous_scale="Teal",
            text_auto=".1f",
            range_y=[0, 100],
        )
        fig.update_layout(
            height=380, coloraxis_showscale=False, yaxis_title="Average marks"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.bar(
            s,
            x="Subject",
            y="Pass_Rate",
            color="Pass_Rate",
            color_continuous_scale="Greens",
            text_auto=".1f",
            range_y=[0, 100],
        )
        fig.update_layout(
            height=380, coloraxis_showscale=False, yaxis_title="Pass rate (%)"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Marks spread by subject")
    fig = px.box(filtered_long, x="Subject", y="Marks", color="Subject", points="all")
    fig.update_layout(height=420, showlegend=False, yaxis_title="Marks")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Subject summary")
    display_subjects = s.rename(
        columns={
            "Average_Marks": "Average Marks",
            "Highest_Marks": "Highest Marks",
            "Lowest_Marks": "Lowest Marks",
            "Pass_Count": "Pass Count",
            "Fail_Count": "Fail Count",
            "Pass_Rate": "Pass Rate (%)",
        }
    )
    st.dataframe(display_subjects.round(2), use_container_width=True, hide_index=True)



# STUDENT RANKINGS

elif page == "Rankings":
    st.subheader("🏆 Student Rankings")
    ranking = make_student_summary(filtered_wide, pass_mark)
    ranking.insert(0, "Rank", range(1, len(ranking) + 1))

    st.dataframe(
        ranking[
            [
                "Rank",
                "student_name",
                "Total_Marks",
                "Average_Marks",
                "Percentage",
                "Grade",
                "Passed_Subjects",
                "Failed_Subjects",
                "Result",
            ]
        ].round(2),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Top student comparison")
    top_n = st.slider(
        "Number of students to display",
        min_value=1,
        max_value=max(1, len(ranking)),
        value=min(5, len(ranking)),
    )
    top = ranking.head(top_n).sort_values("Average_Marks")

    fig = px.bar(
        top,
        x="Average_Marks",
        y="student_name",
        orientation="h",
        color="Average_Marks",
        color_continuous_scale="Blues",
        text_auto=".1f",
        range_x=[0, 100],
        labels={"student_name": "Student", "Average_Marks": "Average marks"},
    )
    fig.update_layout(
        height=420,
        coloraxis_showscale=False,
        xaxis_title="Average marks",
        yaxis_title="",
    )
    st.plotly_chart(fig, use_container_width=True)


# DATA EXPLORER
elif page == "Data Explorer":
    st.subheader("🗂️ Dataset Explorer")

    metric_row(
        [
            ("Rows", f"{len(filtered_wide)}", "Selected student records"),
            ("Columns", f"{len(filtered_wide.columns)}", "Fields in the dataset"),
            (
                "Unique students",
                f"{filtered_wide['student_name'].nunique()}",
                "Distinct student names",
            ),
            (
                "Missing values",
                f"{int(filtered_wide.isna().sum().sum())}",
                "Missing values after cleaning",
            ),
        ]
    )

    tab1, tab2, tab3 = st.tabs(["Student records", "Marks heatmap", "Data quality"])

    with tab1:
        st.dataframe(
            filtered_wide.rename(
                columns={"student_name": "Student Name", **SUBJECT_COLUMNS}
            ),
            use_container_width=True,
            hide_index=True,
        )

    with tab2:
        heatmap_data = filtered_wide.set_index("student_name")[
            list(SUBJECT_COLUMNS.keys())
        ].rename(columns=SUBJECT_COLUMNS)

        fig = px.imshow(
            heatmap_data,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Blues",
            labels=dict(x="Subject", y="Student", color="Marks"),
        )
        fig.update_layout(height=650)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        quality = pd.DataFrame(
            {
                "Column": raw.columns.astype(str),
                "Data type": [str(raw[col].dtype) for col in raw.columns],
                "Missing values": [int(raw[col].isna().sum()) for col in raw.columns],
                "Unique values": [int(raw[col].nunique()) for col in raw.columns],
            }
        )
        st.dataframe(quality, use_container_width=True, hide_index=True)
        st.caption(
            "Records with blank student names, missing marks, or marks outside "
            "the 0–100 range are excluded from analysis."
        )

# DOWNLOAD REPORTS
st.markdown("---")
st.markdown("### 📥 Download reports")

download_left, download_right = st.columns(2)

with download_left:
    filtered_csv = filtered_wide.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download filtered student dataset",
        data=filtered_csv,
        file_name="filtered_student_marks.csv",
        mime="text/csv",
        use_container_width=True,
    )

with download_right:
    report = make_student_summary(filtered_wide, pass_mark)
    report_csv = report.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download student performance report",
        data=report_csv,
        file_name="student_performance_report.csv",
        mime="text/csv",
        use_container_width=True,
    )

st.caption(
    "Student Performance Analytics | Built with Python, Pandas, NumPy, "
    "Plotly and Streamlit"
)
