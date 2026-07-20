"""
Main Streamlit web application for the Tech Stack Recommender.
Provides an interactive dashboard for skill matching, onboarding surveys,
visual alignment graphs, and mathematical concepts.
"""

import streamlit as st
import pandas as pd
from src.dataset import load_dataset
from src.recommender import CareerRecommender
from src.visualizations import plot_recommendation_scores, plot_skill_alignment
from src.utils import ALL_SKILLS, CATEGORY_SKILLS_MAP

# 1. Page Configuration
st.set_page_config(
    page_title="AI Matchmaker | Career Tech-Stack Recommender",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Inject Custom Premium Dark CSS (Charcoal/Emerald/Amber - ZERO PURPLE)
st.markdown(
    """
    <style>
    /* Global Styles */
    .stApp {
        background-color: #0b0f19;
        color: #f1f5f9;
    }
    
    /* Headers styling */
    h1, h2, h3 {
        color: #ffffff !important;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid #1e293b;
    }
    
    /* Multi-select and Slider customization colors */
    div[data-baseweb="select"] {
        background-color: #1e293b !important;
        color: #ffffff !important;
    }
    
    /* Metric/Card Layouts */
    .recommendation-card {
        background-color: #1e293b;
        border-left: 5px solid #10b981;
        padding: 20px;
        border-radius: 8px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
    }
    .recommendation-card.fallback {
        border-left: 5px solid #f59e0b;
    }
    .card-title {
        font-size: 1.4rem;
        font-weight: bold;
        color: #ffffff;
        margin-bottom: 5px;
    }
    .card-category {
        font-size: 0.9rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 15px;
    }
    
    /* Skill Tag styling */
    .skill-tag {
        display: inline-block;
        padding: 4px 10px;
        margin: 4px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .skill-tag.match {
        background-color: #064e3b;
        color: #34d399;
        border: 1px solid #047857;
    }
    .skill-tag.missing {
        background-color: #334155;
        color: #cbd5e1;
        border: 1px solid #475569;
    }
    
    /* Onboarding section styling */
    .onboarding-container {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border: 1px solid #334155;
        padding: 25px;
        border-radius: 12px;
        margin-bottom: 30px;
    }
    
    /* Info box styling */
    .info-container {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        padding: 15px;
        border-radius: 8px;
        color: #94a3b8;
        font-size: 0.9rem;
        line-height: 1.5;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# 3. Load Data & Instantiate Recommender
@st.cache_data
def get_cached_recommender():
    df = load_dataset()
    return CareerRecommender(df)

recommender = get_cached_recommender()

# 4. Header Section
st.title("🎯 AI Recommendation Logic")
st.subheader("Project 3: Tech-Stack Recommender & Digital Matchmaker")
st.markdown("---")

# 5. Sidebar Inputs for Skill Mapping
st.sidebar.header("🛠️ Core Skill Mapping")
st.sidebar.write("Input your skills and rate your proficiency (1 to 5) to generate matched recommendations.")

# Multi-select input for user skills
selected_user_skills = st.sidebar.multiselect(
    "Select Your Skills / Tools",
    options=ALL_SKILLS,
    placeholder="Search and add tools (e.g., Python, Docker)"
)

# Rate selected skills
user_skills_dict = {}
if selected_user_skills:
    st.sidebar.write("---")
    st.sidebar.subheader("Rate Proficiency Levels")
    for skill in selected_user_skills:
        rating = st.sidebar.slider(
            f"Proficiency in: **{skill}**",
            min_value=1,
            max_value=5,
            value=3,
            key=f"slider_{skill}"
        )
        user_skills_dict[skill] = rating

# 6. Main Panel Layout
col_main, col_math = st.columns([2, 1])

with col_main:
    # Trigger Recommendation Pipeline
    num_skills_selected = len(selected_user_skills)
    
    # CASE A: Manually Entered Skills (Checking threshold of 3 skills)
    if num_skills_selected > 0:
        if num_skills_selected < 3:
            st.warning(f"⚠️ **Incomplete Profile**: Select at least **3 skills** in the sidebar to run the matching logic. You have currently selected **{num_skills_selected}/3**.")
            
            # Show interactive survey helper to guide them
            st.info("💡 **Tip**: If you do not have 3 skills, participate in the onboarding survey below to bootstrap your profile.")
            
            # Category Onboarding Survey inside main panel as backup
            st.markdown("<div class='onboarding-container'>", unsafe_allow_html=True)
            st.markdown("### 📋 Category Onboarding Survey")
            st.write("Bootstrap an initial profile based on your general areas of interest.")
            survey_cats = st.multiselect(
                "Choose interest fields:",
                options=list(CATEGORY_SKILLS_MAP.keys()),
                key="survey_incomplete_helper"
            )
            if st.button("Bootstrap Skills", key="btn_survey_helper"):
                # Load bootstrapped skills to session state
                st.session_state["bootstrapped_survey"] = survey_cats
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
            
        else:
            # Run recommender matching logic
            st.success("⚙️ **Vector Matching Pipeline Active**: Ingested your profile. Run similarity scoring.")
            recs, is_fallback = recommender.recommend(user_skills=user_skills_dict)
            
            # Plot match percentages
            st.plotly_chart(plot_recommendation_scores(recs), use_container_width=True)
            
            # Present top recommendations
            st.write("### 🏆 Top Career Recommendations")
            for idx, rec in enumerate(recs):
                st.markdown(
                    f"""
                    <div class='recommendation-card'>
                        <div class='card-title'>#{idx+1} {rec['Role']} ({rec['MatchScore']}% Match)</div>
                        <div class='card-category'>{rec['Category']} &nbsp;|&nbsp; Industry Demand Score: {rec['DemandScore']}/100</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
                # Render skill tags
                col_tags, col_chart = st.columns([1, 1.2])
                with col_tags:
                    st.write("**Skill Breakdown:**")
                    
                    # Matching Skills
                    st.write("*Matching Skills in your profile:*")
                    if rec["MatchingSkills"]:
                        for s in rec["MatchingSkills"]:
                            st.markdown(f"<span class='skill-tag match'>✓ {s}</span>", unsafe_allow_html=True)
                    else:
                        st.write("None")
                    
                    # Missing Skills (Qualitative career guidance)
                    st.write("*Missing skills to acquire:*")
                    if rec["MissingSkills"]:
                        for s in rec["MissingSkills"]:
                            st.markdown(f"<span class='skill-tag missing'>+ {s}</span>", unsafe_allow_html=True)
                    else:
                        st.write("🎉 You have matched all required skills!")
                        
                with col_chart:
                    # Alignment visualization
                    fig = plot_skill_alignment(rec, user_skills_dict)
                    st.plotly_chart(fig, use_container_width=True)
                    
                st.markdown("<hr style='border-top: 1px dashed #334155; margin: 20px 0;'>", unsafe_allow_html=True)

    # CASE B: Cold-Start Onboarding Survey
    else:
        # Check if onboarding session state exists
        onboard_cats = st.session_state.get("bootstrapped_survey", [])
        
        if onboard_cats:
            st.success(f"⚙️ **Cold-Start Bypassed**: Bootstrapping user vector profile from survey interests: {', '.join(onboard_cats)}")
            recs, is_fallback = recommender.recommend(selected_categories=onboard_cats)
            
            # Clear survey button
            if st.button("↩ Reset & Clear Onboarding"):
                st.session_state["bootstrapped_survey"] = []
                st.rerun()

            # Plot recommendations
            st.plotly_chart(plot_recommendation_scores(recs), use_container_width=True)
            
            # Present recommendations
            st.write("### 🏆 Onboarding Career Matches")
            for idx, rec in enumerate(recs):
                st.markdown(
                    f"""
                    <div class='recommendation-card'>
                        <div class='card-title'>#{idx+1} {rec['Role']} ({rec['MatchScore']}% Similarity)</div>
                        <div class='card-category'>{rec['Category']} &nbsp;|&nbsp; Industry Demand: {rec['DemandScore']}/100</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
                # Gather bootstrapped skills for tags
                bootstrapped_user_skills = {}
                for cat in onboard_cats:
                    for s in CATEGORY_SKILLS_MAP[cat]:
                        bootstrapped_user_skills[s] = 3.0
                        
                col_tags, col_chart = st.columns([1, 1.2])
                with col_tags:
                    st.write("**Bootstrapped Skill Breakdown:**")
                    st.write("*Matching Skills:*")
                    for s in rec["MatchingSkills"]:
                        st.markdown(f"<span class='skill-tag match'>✓ {s}</span>", unsafe_allow_html=True)
                    
                    st.write("*Missing Skills to target:*")
                    if rec["MissingSkills"]:
                        for s in rec["MissingSkills"]:
                            st.markdown(f"<span class='skill-tag missing'>+ {s}</span>", unsafe_allow_html=True)
                    else:
                        st.write("None")
                        
                with col_chart:
                    fig = plot_skill_alignment(rec, bootstrapped_user_skills)
                    st.plotly_chart(fig, use_container_width=True)
                st.markdown("<hr style='border-top: 1px dashed #334155; margin: 20px 0;'>", unsafe_allow_html=True)

        else:
            # CASE C: Skipped/Empty state - Trending Fallback recommendations
            st.warning("🚨 **User Cold-Start Detected**: You have no active skills listed in your profile. Similarity vectors are currently zero.")
            st.info("The matchmaker is bypassing the cold start using the **Trending Fallbacks** strategy, sorting by industry demand scores.")
            
            # Get fallback recommendations
            recs, is_fallback = recommender.recommend()
            
            # Plot fallback matches
            st.plotly_chart(plot_recommendation_scores(recs), use_container_width=True)
            
            # Present fallback cards
            st.write("### 🔥 In-Demand Career Fallbacks")
            for idx, rec in enumerate(recs):
                st.markdown(
                    f"""
                    <div class='recommendation-card fallback'>
                        <div class='card-title'>#{idx+1} {rec['Role']} (Trending Fallback)</div>
                        <div class='card-category'>{rec['Category']} &nbsp;|&nbsp; Global Popularity Score: {rec['DemandScore']}/100</div>
                        <p style='margin-top: 10px; color:#cbd5e1;'>Required Skill Set: <em style='color:#e2e8f0;'>{rec['Skills']}</em></p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
            # Interactive Onboarding Survey Card to bypass cold-start
            st.markdown("<div class='onboarding-container'>", unsafe_allow_html=True)
            st.markdown("### 📋 Bypass Cold Start: Onboarding Survey")
            st.write("Check your interest categories below to automatically bootstrap a profile and activate cosine similarity matching.")
            
            survey_cats_main = st.multiselect(
                "Select Fields of Interest:",
                options=list(CATEGORY_SKILLS_MAP.keys()),
                key="survey_main_cold"
            )
            
            if st.button("Start Matching Engine", key="btn_survey_main"):
                st.session_state["bootstrapped_survey"] = survey_cats_main
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)


with col_math:
    # 7. Mathematical and Mentorship Panels
    st.markdown("### 🧠 AI Mentorship & Logic")
    
    with st.expander("📝 1. The IPO Architecture Model", expanded=True):
        st.write("""
        Every recommendation engine transforms raw interactions to suggestions via an **Input-Process-Output** flow:
        - **Input (User State)**: We ingest selected skills. We turn presence/absence and rating weightings into a numeric representation.
        - **Process (Similarity Logic)**: We map strings into a shared high-dimensional vector space, calculate TF-IDF weights, and calculate angular alignment.
        - **Output (Top-N List)**: We rank the scores descending and filter the list, outputting the Top 3 matches to prevent choice overload.
        """)

    with st.expander("🧮 2. Custom TF-IDF Mechanics", expanded=False):
        st.write("Machines do not understand text; they understand numbers. We calculate custom TF-IDF vectors using:")
        
        st.write("**Term Frequency (TF)**:")
        st.latex(r"TF_{role}(t) = \frac{\text{Count}(t \text{ in } d)}{\text{Total terms in } d}")
        st.write("For the user, rating scales (1-5) are normalized:")
        st.latex(r"TF_{user}(t) = \frac{r(t)}{\sum_{i} r(i)}")
        
        st.write("**Inverse Document Frequency (IDF)**:")
        st.latex(r"IDF(t) = \log\left( \frac{\text{Total Documents}}{\text{Documents with term } t} \right)")
        st.write("This penalizes generic, high-frequency terms (e.g., 'Git', 'SQL') and boosts specific ones (e.g., 'TensorFlow', 'Kubernetes').")

    with st.expander("📐 3. Cosine Similarity Formula", expanded=False):
        st.write("We use Cosine Similarity to calculate the angular alignment between user and role vectors, rendering the score independent of vector magnitude:")
        st.latex(r"\cos(\theta) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|}")
        st.write("Where:")
        st.latex(r"\mathbf{A} \cdot \mathbf{B} = \sum_{i} A_i B_i")
        st.latex(r"\|\mathbf{A}\| = \sqrt{\sum_{i} A_i^2}")
        st.write("As vectors are strictly non-negative, the similarity is bounded in $[0, 1]$, translating cleanly into a percentage match.")

    with st.expander("❄️ 4. Handling Cold Starts", expanded=False):
        st.write("""
        Recommendation engines suffer when no user historical profile is available (**Cold Start**):
        - **User Cold Start**: New user with zero skills. Vector defaults to zeros, making similarity dot-products output 0.
        - **Bypass 1 (Onboarding Survey)**: User checks interest fields (e.g., Data Science). We bootstrap baseline vectors at level 3.
        - **Bypass 2 (Trending Fallbacks)**: Default to global popularity rankings based on industry demand.
        """)
        
    # Custom Mentorship Tip of the Day
    st.markdown(
        """
        <div class='info-container'>
            <strong>💡 Mentor's Guidance:</strong><br>
            Content-based filtering is excellent at matching specific profiles to items using raw features. 
            However, it only recommends items similar to what the user already knows (leads to a filter bubble). 
            As an extension, try incorporating a collaborative step (hybrid systems) to suggest career paths 
            discovered by other professionals with similar background configurations!
        </div>
        """,
        unsafe_allow_html=True
    )
