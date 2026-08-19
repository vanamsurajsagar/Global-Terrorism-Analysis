import os
import pickle

import pandas as pd
import streamlit as st
import plotly.express as px


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Global Terrorism Analysis",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main {
        background-color: #f7f9fc;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    .metric-card {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
        box-shadow: 0px 2px 8px rgba(0,0,0,0.05);
    }

    .metric-title {
        font-size: 14px;
        color: #64748b;
        font-weight: 600;
    }

    .metric-value {
        font-size: 28px;
        color: #0f172a;
        font-weight: 700;
        margin-top: 5px;
    }

    .section-title {
        color: #0f172a;
        font-size: 20px;
        font-weight: 700;
        margin-top: 10px;
        margin-bottom: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# FILE PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_PATH = os.path.join(
    BASE_DIR,
    "data",
    "globalterrorismdb_0718dist.csv"
)

PKL_PATH = os.path.join(
    BASE_DIR,
    "notebook",
    "cleaned_df.pkl"
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_data():

    # --------------------------------------------------------
    # First preference: cleaned dataframe from notebook
    # --------------------------------------------------------

    if os.path.exists(PKL_PATH):

        try:
            df = pd.read_pickle(PKL_PATH)

            # Make sure casualty exists
            if "Casualty" not in df.columns:

                if "Killed" in df.columns and "Wounded" in df.columns:
                    df["Killed"] = pd.to_numeric(
                        df["Killed"], errors="coerce"
                    ).fillna(0)

                    df["Wounded"] = pd.to_numeric(
                        df["Wounded"], errors="coerce"
                    ).fillna(0)

                    df["Casualty"] = df["Killed"] + df["Wounded"]

            return df

        except Exception:
            pass

    # --------------------------------------------------------
    # Fallback: load and clean original CSV
    # --------------------------------------------------------

    if not os.path.exists(CSV_PATH):
        st.error(
            "Dataset not found. Please check:\n"
            "data/globalterrorismdb_0718dist.csv"
        )
        st.stop()

    df = pd.read_csv(
        CSV_PATH,
        encoding="latin1",
        low_memory=False
    )

    required_columns = [
        "iyear",
        "imonth",
        "iday",
        "country_txt",
        "region_txt",
        "provstate",
        "city",
        "latitude",
        "longitude",
        "location",
        "summary",
        "attacktype1_txt",
        "targtype1_txt",
        "gname",
        "motive",
        "weaptype1_txt",
        "nkill",
        "nwound",
        "addnotes"
    ]

    existing_columns = [
        col for col in required_columns
        if col in df.columns
    ]

    df = df[existing_columns].copy()

    rename_map = {
        "iyear": "Year",
        "imonth": "Month",
        "iday": "Day",
        "country_txt": "Country",
        "region_txt": "Region",
        "provstate": "Province/State",
        "city": "City",
        "latitude": "Latitude",
        "longitude": "Longitude",
        "location": "Location",
        "summary": "Summary",
        "attacktype1_txt": "Attack Type",
        "targtype1_txt": "Target Type",
        "gname": "Group Name",
        "motive": "Motive",
        "weaptype1_txt": "Weapon Type",
        "nkill": "Killed",
        "nwound": "Wounded",
        "addnotes": "Add Notes"
    }

    df.rename(
        columns=rename_map,
        inplace=True
    )

    df["Killed"] = pd.to_numeric(
        df["Killed"],
        errors="coerce"
    ).fillna(0)

    df["Wounded"] = pd.to_numeric(
        df["Wounded"],
        errors="coerce"
    ).fillna(0)

    df["Casualty"] = (
        df["Killed"] +
        df["Wounded"]
    )

    return df


df = load_data()


# ============================================================
# BASIC DATA CLEANING FOR DASHBOARD
# ============================================================

df["Year"] = pd.to_numeric(
    df["Year"],
    errors="coerce"
)

df["Killed"] = pd.to_numeric(
    df["Killed"],
    errors="coerce"
).fillna(0)

df["Wounded"] = pd.to_numeric(
    df["Wounded"],
    errors="coerce"
).fillna(0)

df["Casualty"] = pd.to_numeric(
    df["Casualty"],
    errors="coerce"
).fillna(
    df["Killed"] + df["Wounded"]
)

df = df.dropna(
    subset=["Year"]
)

df["Year"] = df["Year"].astype(int)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🌍 Global Terrorism")
st.sidebar.markdown("### Analysis Dashboard")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Overview",
        "📈 Year Analysis",
        "🌎 Region Analysis",
        "🏳️ Country Analysis",
        "💣 Attack Analysis",
        "🔎 Data Explorer",
        "💡 Key Insights"
    ]
)

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")


# Year filter

years = sorted(
    df["Year"].dropna().unique()
)

selected_years = st.sidebar.slider(
    "Year",
    min_value=int(min(years)),
    max_value=int(max(years)),
    value=(
        int(min(years)),
        int(max(years))
    )
)


# Region filter

regions = sorted(
    df["Region"]
    .dropna()
    .astype(str)
    .unique()
)

selected_region = st.sidebar.selectbox(
    "Region",
    ["All"] + regions
)


# Country filter

countries = sorted(
    df["Country"]
    .dropna()
    .astype(str)
    .unique()
)

selected_country = st.sidebar.selectbox(
    "Country",
    ["All"] + countries
)


# Attack type filter

attack_types = sorted(
    df["Attack Type"]
    .dropna()
    .astype(str)
    .unique()
)

selected_attack = st.sidebar.selectbox(
    "Attack Type",
    ["All"] + attack_types
)


# Weapon type filter

weapon_types = sorted(
    df["Weapon Type"]
    .dropna()
    .astype(str)
    .unique()
)

selected_weapon = st.sidebar.selectbox(
    "Weapon Type",
    ["All"] + weapon_types
)


# Target type filter

target_types = sorted(
    df["Target Type"]
    .dropna()
    .astype(str)
    .unique()
)

selected_target = st.sidebar.selectbox(
    "Target Type",
    ["All"] + target_types
)


# ============================================================
# APPLY FILTERS
# ============================================================

filtered_df = df[
    (df["Year"] >= selected_years[0]) &
    (df["Year"] <= selected_years[1])
].copy()


if selected_region != "All":
    filtered_df = filtered_df[
        filtered_df["Region"] == selected_region
    ]


if selected_country != "All":
    filtered_df = filtered_df[
        filtered_df["Country"] == selected_country
    ]


if selected_attack != "All":
    filtered_df = filtered_df[
        filtered_df["Attack Type"] == selected_attack
    ]


if selected_weapon != "All":
    filtered_df = filtered_df[
        filtered_df["Weapon Type"] == selected_weapon
    ]


if selected_target != "All":
    filtered_df = filtered_df[
        filtered_df["Target Type"] == selected_target
    ]


# ============================================================
# HEADER
# ============================================================

st.title(
    "🌍 Global Terrorism Analysis"
)

st.markdown(
    "Interactive analysis of terrorist attacks, casualties, "
    "regions, countries and attack patterns."
)

st.caption(
    f"Analysis period: {selected_years[0]} – {selected_years[1]}"
)


# ============================================================
# KPI CARDS
# ============================================================

total_attacks = len(filtered_df)

total_killed = int(
    filtered_df["Killed"].sum()
)

total_wounded = int(
    filtered_df["Wounded"].sum()
)

total_casualties = int(
    filtered_df["Casualty"].sum()
)

countries_affected = (
    filtered_df["Country"]
    .nunique()
)


col1, col2, col3, col4, col5 = st.columns(5)


with col1:
    st.metric(
        "Total Attacks",
        f"{total_attacks:,}"
    )


with col2:
    st.metric(
        "Total Killed",
        f"{total_killed:,}"
    )


with col3:
    st.metric(
        "Total Wounded",
        f"{total_wounded:,}"
    )


with col4:
    st.metric(
        "Total Casualties",
        f"{total_casualties:,}"
    )


with col5:
    st.metric(
        "Countries Affected",
        f"{countries_affected:,}"
    )


st.markdown("---")


# ============================================================
# OVERVIEW
# ============================================================

if page == "🏠 Overview":

    st.subheader("📈 Attacks Over the Years")

    yearly = (
        filtered_df
        .groupby("Year")
        .size()
        .reset_index(name="Attacks")
    )

    fig_year = px.line(
        yearly,
        x="Year",
        y="Attacks",
        markers=True,
        title="Number of Terrorist Attacks by Year"
    )

    fig_year.update_layout(
        height=450,
        xaxis_title="Year",
        yaxis_title="Number of Attacks"
    )

    st.plotly_chart(
        fig_year,
        use_container_width=True
    )


    col1, col2 = st.columns(2)


    # --------------------------------------------------------
    # REGION
    # --------------------------------------------------------

    with col1:

        region_data = (
            filtered_df
            .groupby("Region")
            .size()
            .reset_index(name="Attacks")
            .sort_values(
                "Attacks",
                ascending=False
            )
            .head(10)
        )

        fig_region = px.bar(
            region_data,
            x="Attacks",
            y="Region",
            orientation="h",
            title="Top Regions by Number of Attacks"
        )

        fig_region.update_layout(
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(
            fig_region,
            use_container_width=True
        )


    # --------------------------------------------------------
    # ATTACK TYPES
    # --------------------------------------------------------

    with col2:

        attack_data = (
            filtered_df["Attack Type"]
            .value_counts()
            .reset_index()
        )

        attack_data.columns = [
            "Attack Type",
            "Count"
        ]

        fig_attack = px.pie(
            attack_data,
            names="Attack Type",
            values="Count",
            hole=0.45,
            title="Attack Type Distribution"
        )

        st.plotly_chart(
            fig_attack,
            use_container_width=True
        )


    # --------------------------------------------------------
    # WORLD MAP
    # --------------------------------------------------------

    st.subheader(
        "🌍 Global Distribution of Attacks"
    )

    country_map = (
        filtered_df
        .groupby("Country")
        .agg(
            Attacks=("Country", "size"),
            Killed=("Killed", "sum"),
            Wounded=("Wounded", "sum"),
            Casualties=("Casualty", "sum")
        )
        .reset_index()
    )

    fig_map = px.choropleth(
        country_map,
        locations="Country",
        locationmode="country names",
        color="Casualties",
        hover_name="Country",
        hover_data=[
            "Attacks",
            "Killed",
            "Wounded",
            "Casualties"
        ],
        title="Terrorism Casualties by Country"
    )

    fig_map.update_layout(
        height=600,
        geo=dict(
            showframe=False,
            showcoastlines=True
        )
    )

    st.plotly_chart(
        fig_map,
        use_container_width=True
    )


# ============================================================
# YEAR ANALYSIS
# ============================================================

elif page == "📈 Year Analysis":

    st.header("📈 Year-wise Analysis")

    yearly = (
        filtered_df
        .groupby("Year")
        .agg(
            Attacks=("Year", "size"),
            Killed=("Killed", "sum"),
            Wounded=("Wounded", "sum"),
            Casualties=("Casualty", "sum")
        )
        .reset_index()
    )


    col1, col2 = st.columns(2)


    with col1:

        fig = px.line(
            yearly,
            x="Year",
            y="Attacks",
            markers=True,
            title="Attacks Over the Years"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    with col2:

        fig = px.line(
            yearly,
            x="Year",
            y=["Killed", "Wounded"],
            markers=True,
            title="Killed vs Wounded Over Time"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    fig = px.area(
        yearly,
        x="Year",
        y="Casualties",
        title="Total Casualties Over Time"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    st.subheader(
        "Attack Types Over Time"
    )

    attack_year = (
        filtered_df
        .groupby(
            ["Year", "Attack Type"]
        )
        .size()
        .reset_index(name="Attacks")
    )

    fig = px.bar(
        attack_year,
        x="Year",
        y="Attacks",
        color="Attack Type",
        title="Attack Type Trends"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# REGION ANALYSIS
# ============================================================

elif page == "🌎 Region Analysis":

    st.header("🌎 Regional Analysis")


    region_data = (
        filtered_df
        .groupby("Region")
        .agg(
            Attacks=("Region", "size"),
            Killed=("Killed", "sum"),
            Wounded=("Wounded", "sum"),
            Casualties=("Casualty", "sum")
        )
        .reset_index()
        .sort_values(
            "Attacks",
            ascending=False
        )
    )


    col1, col2 = st.columns(2)


    with col1:

        fig = px.bar(
            region_data.head(10),
            x="Attacks",
            y="Region",
            orientation="h",
            title="Top Regions by Attacks"
        )

        fig.update_layout(
            yaxis={
                "categoryorder": "total ascending"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    with col2:

        fig = px.bar(
            region_data.sort_values(
                "Casualties",
                ascending=False
            ).head(10),
            x="Casualties",
            y="Region",
            orientation="h",
            title="Top Regions by Casualties"
        )

        fig.update_layout(
            yaxis={
                "categoryorder": "total ascending"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    fig = px.bar(
        region_data,
        x="Region",
        y=["Killed", "Wounded"],
        barmode="group",
        title="Killed vs Wounded by Region"
    )

    fig.update_layout(
        xaxis_tickangle=-45
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# COUNTRY ANALYSIS
# ============================================================

elif page == "🏳️ Country Analysis":

    st.header("🏳️ Country Analysis")


    country_data = (
        filtered_df
        .groupby("Country")
        .agg(
            Attacks=("Country", "size"),
            Killed=("Killed", "sum"),
            Wounded=("Wounded", "sum"),
            Casualties=("Casualty", "sum")
        )
        .reset_index()
    )


    # --------------------------------------------------------
    # TOP 10 ATTACKS
    # --------------------------------------------------------

    col1, col2 = st.columns(2)


    with col1:

        top_attacks = (
            country_data
            .sort_values(
                "Attacks",
                ascending=False
            )
            .head(10)
        )

        fig = px.bar(
            top_attacks,
            x="Attacks",
            y="Country",
            orientation="h",
            title="Top 10 Countries by Attacks"
        )

        fig.update_layout(
            yaxis={
                "categoryorder": "total ascending"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    # --------------------------------------------------------
    # TOP 10 CASUALTIES
    # --------------------------------------------------------

    with col2:

        top_casualties = (
            country_data
            .sort_values(
                "Casualties",
                ascending=False
            )
            .head(10)
        )

        fig = px.bar(
            top_casualties,
            x="Casualties",
            y="Country",
            orientation="h",
            title="Top 10 Countries by Casualties"
        )

        fig.update_layout(
            yaxis={
                "categoryorder": "total ascending"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    # --------------------------------------------------------
    # TOP 10 DEATHS
    # --------------------------------------------------------

    top_deaths = (
        country_data
        .sort_values(
            "Killed",
            ascending=False
        )
        .head(10)
    )

    fig = px.bar(
        top_deaths,
        x="Killed",
        y="Country",
        orientation="h",
        title="Top 10 Countries by Deaths"
    )

    fig.update_layout(
        yaxis={
            "categoryorder": "total ascending"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    st.subheader(
        "Country Statistics"
    )

    st.dataframe(
        country_data
        .sort_values(
            "Attacks",
            ascending=False
        )
        .reset_index(drop=True),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# ATTACK ANALYSIS
# ============================================================

elif page == "💣 Attack Analysis":

    st.header("💣 Attack, Weapon & Target Analysis")


    col1, col2 = st.columns(2)


    # --------------------------------------------------------
    # ATTACK TYPE
    # --------------------------------------------------------

    with col1:

        attack_data = (
            filtered_df["Attack Type"]
            .value_counts()
            .reset_index()
        )

        attack_data.columns = [
            "Attack Type",
            "Count"
        ]

        fig = px.pie(
            attack_data,
            names="Attack Type",
            values="Count",
            hole=0.45,
            title="Attack Type Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    # --------------------------------------------------------
    # WEAPON TYPE
    # --------------------------------------------------------

    with col2:

        weapon_data = (
            filtered_df["Weapon Type"]
            .value_counts()
            .reset_index()
        )

        weapon_data.columns = [
            "Weapon Type",
            "Count"
        ]

        fig = px.bar(
            weapon_data,
            x="Count",
            y="Weapon Type",
            orientation="h",
            title="Weapon Type Distribution"
        )

        fig.update_layout(
            yaxis={
                "categoryorder": "total ascending"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    # --------------------------------------------------------
    # TARGET TYPE
    # --------------------------------------------------------

    target_data = (
        filtered_df["Target Type"]
        .value_counts()
        .reset_index()
    )

    target_data.columns = [
        "Target Type",
        "Count"
    ]


    fig = px.bar(
        target_data.head(15),
        x="Count",
        y="Target Type",
        orientation="h",
        title="Top Target Types"
    )

    fig.update_layout(
        yaxis={
            "categoryorder": "total ascending"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# DATA EXPLORER
# ============================================================

elif page == "🔎 Data Explorer":

    st.header("🔎 Explore Terrorism Data")

    st.write(
        f"Showing **{len(filtered_df):,} records** "
        "after applying the selected filters."
    )


    display_columns = [
        "Year",
        "Country",
        "Region",
        "City",
        "Attack Type",
        "Target Type",
        "Weapon Type",
        "Killed",
        "Wounded",
        "Casualty"
    ]


    display_columns = [
        col
        for col in display_columns
        if col in filtered_df.columns
    ]


    display_df = filtered_df[
        display_columns
    ].copy()


    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        height=600
    )


    # --------------------------------------------------------
    # DOWNLOAD
    # --------------------------------------------------------

    csv = display_df.to_csv(
        index=False
    ).encode("utf-8")


    st.download_button(
        label="⬇️ Download Filtered Data CSV",
        data=csv,
        file_name="filtered_terrorism_data.csv",
        mime="text/csv"
    )


# ============================================================
# KEY INSIGHTS
# ============================================================

elif page == "💡 Key Insights":

    st.header("💡 Key Insights")


    if len(filtered_df) == 0:

        st.warning(
            "No records match the selected filters."
        )
        st.stop()


    # Highest attack year

    yearly_attacks = (
        filtered_df
        .groupby("Year")
        .size()
    )

    highest_attack_year = (
        yearly_attacks.idxmax()
    )

    highest_attack_count = (
        yearly_attacks.max()
    )


    # Lowest attack year

    lowest_attack_year = (
        yearly_attacks.idxmin()
    )

    lowest_attack_count = (
        yearly_attacks.min()
    )


    # Highest attack country

    country_attacks = (
        filtered_df["Country"]
        .value_counts()
    )

    top_country = (
        country_attacks.idxmax()
    )

    top_country_count = (
        country_attacks.max()
    )


    # Highest region

    region_attacks = (
        filtered_df["Region"]
        .value_counts()
    )

    top_region = (
        region_attacks.idxmax()
    )

    top_region_count = (
        region_attacks.max()
    )


    # Most common attack

    attack_counts = (
        filtered_df["Attack Type"]
        .value_counts()
    )

    most_common_attack = (
        attack_counts.idxmax()
    )

    most_common_attack_count = (
        attack_counts.max()
    )


    # Highest casualties country

    country_casualties = (
        filtered_df
        .groupby("Country")["Casualty"]
        .sum()
        .sort_values(
            ascending=False
        )
    )

    highest_casualty_country = (
        country_casualties.idxmax()
    )

    highest_casualty_value = (
        country_casualties.max()
    )


    # --------------------------------------------------------
    # INSIGHT CARDS
    # --------------------------------------------------------

    st.success(
        f"📈 **Highest attack year:** "
        f"{highest_attack_year} "
        f"with {highest_attack_count:,} attacks."
    )


    st.info(
        f"📉 **Lowest attack year:** "
        f"{lowest_attack_year} "
        f"with {lowest_attack_count:,} attacks."
    )


    st.warning(
        f"🌍 **Region with most attacks:** "
        f"{top_region} "
        f"with {top_region_count:,} attacks."
    )


    st.error(
        f"🏳️ **Country with most attacks:** "
        f"{top_country} "
        f"with {top_country_count:,} attacks."
    )


    st.markdown(
        f"### 💣 Most Common Attack Type"
    )

    st.write(
        f"**{most_common_attack}** "
        f"appears {most_common_attack_count:,} times."
    )


    st.markdown(
        f"### ⚠️ Highest Casualties"
    )

    st.write(
        f"**{highest_casualty_country}** "
        f"has the highest total casualties in "
        f"the current filtered dataset: "
        f"**{highest_casualty_value:,.0f}**."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Global Terrorism Analysis Dashboard | "
    "Built with Python, Pandas, Plotly and Streamlit"
)