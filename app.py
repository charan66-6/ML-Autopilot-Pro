
import streamlit as st
import pandas as pd


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ML Autopilot Pro",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# SESSION STATE
# ==================================================

defaults = {
    "working_df": None,
    "original_df": None,
    "uploaded_file_id": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# CUSTOM THEME
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background-color: #0B1120;
    color: #F8FAFC;
    font-family: 'Inter', sans-serif;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background-color: #101827;
    border-right: 1px solid #263449;
}

section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a {
    border-radius: 8px;
    margin: 3px 0;
}

section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover {
    background-color: #1B3442;
}

section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] {
    background-color: #173C3B;
    border-left: 3px solid #14B8A6;
}

/* Metric cards */

[data-testid="stMetric"] {
    background-color: #131E31;
    border: 1px solid #263449;
    border-radius: 14px;
    padding: 18px;
}

[data-testid="stMetricLabel"] {
    color: #94A3B8;
}

[data-testid="stMetricValue"] {
    color: #5EEAD4;
}

/* Containers */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #131E31;
    border-color: #263449;
    border-radius: 14px;
}

/* Buttons */

.stButton > button {
    border-radius: 9px;
    border: 1px solid #14B8A6;
    background-color: #0F766E;
    color: white;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #14B8A6;
    color: white;
}

/* Progress bar */

.stProgress > div > div > div {
    background-color: #14B8A6;
}

/* Dataframe */

[data-testid="stDataFrame"] {
    border: 1px solid #263449;
    border-radius: 12px;
}

/* Expanders */

[data-testid="stExpander"] {
    border-color: #263449;
    border-radius: 12px;
}

/* Headings */

h1, h2, h3 {
    letter-spacing: -0.5px;
}

/* Hide default footer */

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# WORKFLOW DATA
# ==================================================

workflow = [
    {
        "number": "01",
        "name": "Data Intelligence",
        "icon": "📂",
        "description": "Upload, inspect and validate datasets."
    },
    {
        "number": "02",
        "name": "EDA Studio",
        "icon": "📊",
        "description": "Explore patterns and relationships in data."
    },
    {
        "number": "03",
        "name": "Data Cleaning",
        "icon": "🧹",
        "description": "Handle missing values, duplicates and outliers."
    },
    {
        "number": "04",
        "name": "Feature Engineering",
        "icon": "⚙️",
        "description": "Create and transform machine learning features."
    },
    {
        "number": "05",
        "name": "Preprocessing Studio",
        "icon": "🔄",
        "description": "Encoding, scaling and data splitting."
    },
    {
        "number": "06",
        "name": "Model Training",
        "icon": "🧠",
        "description": "Train classification and regression models."
    },
    {
        "number": "07",
        "name": "Model Evaluation",
        "icon": "📈",
        "description": "Compare models and analyze performance."
    },
    {
        "number": "08",
        "name": "Hyperparameter Optimization",
        "icon": "🎯",
        "description": "Optimize models using search techniques."
    },
    {
        "number": "09",
        "name": "Feature Selection PCA",
        "icon": "🔍",
        "description": "Select important features and reduce dimensions."
    },
    {
        "number": "10",
        "name": "Model Explainability",
        "icon": "💡",
        "description": "Understand feature importance and predictions."
    },
    {
        "number": "11",
        "name": "Prediction Studio",
        "icon": "🚀",
        "description": "Generate single and batch predictions."
    },
    {
        "number": "12",
        "name": "Deployment Studio",
        "icon": "☁️",
        "description": "Prepare models for API and Docker deployment."
    }
]


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🤖 ML Autopilot Pro")

    st.caption("PRO • MACHINE LEARNING PLATFORM")

    st.divider()

    df = st.session_state.working_df

    st.subheader("📁 Workspace Status")

    if df is not None and not df.empty:

        st.success("Dataset Loaded")

        st.metric("Records", f"{df.shape[0]:,}")
        st.metric("Features", df.shape[1])

    else:

        st.warning("No Dataset Uploaded")

        st.caption(
            "Upload a dataset through Data Intelligence "
            "to begin your workflow."
        )

    st.divider()

    st.subheader("🧭 Project Navigation")

    st.caption(
        "Use the navigation menu above to access "
        "your machine learning modules."
    )

    st.divider()

    st.caption("ML AUTOPILOT PRO")
    st.caption("Version 1.0")
    st.caption("Built with Python and Streamlit")


# ==================================================
# HERO SECTION
# ==================================================

st.title("🤖 ML Autopilot Pro")

st.subheader("Build. Train. Evaluate. Deploy.")

st.write(
    """
    Your end-to-end automated machine learning workspace.

    Transform raw datasets into intelligent machine learning
    models through a unified platform. Explore your data,
    prepare features, train algorithms, evaluate performance,
    generate predictions and prepare models for deployment.
    """
)

st.divider()


# ==================================================
# WORKSPACE OVERVIEW
# ==================================================

st.header("📊 Workspace Overview")

st.caption(
    "Monitor your current dataset and workspace information."
)

df = st.session_state.working_df

if df is not None and not df.empty:

    rows = df.shape[0]
    columns = df.shape[1]
    missing = int(df.isnull().sum().sum())
    duplicates = int(df.duplicated().sum())

else:

    rows = 0
    columns = 0
    missing = 0
    duplicates = 0


col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="📁 Total Records",
        value=f"{rows:,}"
    )

with col2:
    st.metric(
        label="🧩 Total Features",
        value=f"{columns:,}"
    )

with col3:
    st.metric(
        label="⚠️ Missing Values",
        value=f"{missing:,}"
    )

with col4:
    st.metric(
        label="📋 Duplicate Rows",
        value=f"{duplicates:,}"
    )


if df is not None and not df.empty:

    st.success("Your dataset is loaded and ready for analysis.")

    with st.expander("👁️ Preview Dataset"):

        st.dataframe(
            df.head(10),
            use_container_width=True,
            hide_index=True
        )

else:

    st.info(
        "No dataset uploaded yet. Open Data Intelligence "
        "from the sidebar to upload your CSV or Excel file."
    )


# ==================================================
# MACHINE LEARNING WORKFLOW
# ==================================================

st.divider()

st.header("🚀 Machine Learning Workflow")

st.caption(
    "Explore the modules available in your end-to-end "
    "machine learning platform."
)

st.progress(1.0)

st.caption("12 of 12 modules configured in the platform")


# ==================================================
# WORKFLOW CARDS
# ==================================================

for start in range(0, len(workflow), 3):

    columns = st.columns(3)

    for column, item in zip(
        columns,
        workflow[start:start + 3]
    ):

        with column:

            with st.container(border=True):

                st.caption(
                    f"MODULE {item['number']}"
                )

                st.subheader(
                    f"{item['icon']} {item['name']}"
                )

                st.write(item["description"])

                st.success("✓ Available")


# ==================================================
# PLATFORM CAPABILITIES
# ==================================================

st.divider()

st.header("✨ Platform Capabilities")

st.caption(
    "Everything needed throughout the machine learning lifecycle."
)

cap1, cap2, cap3 = st.columns(3)

with cap1:

    with st.container(border=True):

        st.subheader("📊 Data Intelligence")

        st.write(
            """
            Import datasets, inspect their structure,
            understand data quality and discover useful
            patterns before model development.
            """
        )

with cap2:

    with st.container(border=True):

        st.subheader("🧠 Machine Learning")

        st.write(
            """
            Prepare features, train multiple algorithms,
            evaluate model performance and optimize
            hyperparameters.
            """
        )

with cap3:

    with st.container(border=True):

        st.subheader("🚀 Model Deployment")

        st.write(
            """
            Explain predictions, generate model outputs
            and prepare deployment packages for
            production-oriented workflows.
            """
        )


# ==================================================
# TECHNOLOGY STACK
# ==================================================

st.divider()

st.header("🛠️ Technology Stack")

st.caption(
    "Powered by modern Python data science technologies."
)

technologies = [
    ("🐍 Python", "Core Language"),
    ("🐼 Pandas", "Data Processing"),
    ("🔢 NumPy", "Numerical Computing"),
    ("🤖 Scikit-learn", "Machine Learning"),
    ("📈 Plotly", "Visualization"),
    ("⚡ Streamlit", "User Interface")
]

tech_columns = st.columns(3)

for index, technology in enumerate(technologies):

    with tech_columns[index % 3]:

        with st.container(border=True):

            st.markdown(f"**{technology[0]}**")
            st.caption(technology[1])


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    "### 🤖 ML Autopilot Pro"
)

st.caption(
    "End-to-End Automated Machine Learning Platform"
)

st.caption(
    "Transforming data into intelligence."
)
