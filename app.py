
# ============================================
# AI Job Salary Predictor - Streamlit App
# ============================================
# This app loads a trained ML model and predicts a salary based on
# a user's job profile, then shows extra career info: salary range,
# market demand, and top required skills for that role.

import streamlit as st
import pandas as pd
import joblib


# --------------------------------------------
# 1. PAGE SETUP
# --------------------------------------------
st.set_page_config(page_title="AI Job Salary Predictor", page_icon="💼", layout="centered")


# --------------------------------------------
# 2. LOAD SAVED MODEL AND SUPPORTING FILES
# --------------------------------------------
model = joblib.load("salary_model.pkl")
label_encoders = joblib.load("label_encoders.pkl")
dropdown_options = joblib.load("dropdown_options.pkl")
demand_lookup = joblib.load("demand_lookup.pkl")
skills_lookup = joblib.load("skills_lookup.pkl")
model_mae = joblib.load("model_mae.pkl")
city_to_country = joblib.load("city_to_country.pkl")
country_to_cities = joblib.load("country_to_cities.pkl")

# Column order must match exactly what the model was trained on
INPUT_FEATURES = [
    "job_title", "job_category", "years_of_experience", "education_required",
    "city", "country", "company_size", "industry", "remote_work", "experience_level"
]

CATEGORICAL_COLUMNS = [
    "job_title", "job_category", "education_required",
    "city", "country", "company_size", "industry",
    "remote_work", "experience_level"
]


# --------------------------------------------
# 3. HELPER FUNCTIONS
# --------------------------------------------
def get_experience_level(years):
    """Turn years of experience into the label the model was trained on."""
    if years <= 2:
        return "Entry (0-2 yrs)"
    elif years <= 5:
        return "Mid (3-5 yrs)"
    elif years <= 9:
        return "Senior (6-9 yrs)"
    else:
        return "Lead (10+ yrs)"


def get_demand_stars(score):
    """Turn a 0-100 demand score into a 1-5 star rating."""
    stars = round(score / 20)
    stars = max(1, min(stars, 5))
    return "★" * stars + "☆" * (5 - stars)


def get_demand_label(score):
    """Turn a 0-100 demand score into a simple word."""
    if score >= 90:
        return "Very High"
    elif score >= 75:
        return "High"
    elif score >= 60:
        return "Moderate"
    else:
        return "Low"


def sync_city_from_country():
    """Runs when the user changes the Country dropdown."""
    st.session_state.city = country_to_cities[st.session_state.country][0]


def sync_country_from_city():
    """Runs when the user changes the City dropdown."""
    st.session_state.country = city_to_country[st.session_state.city]


# --------------------------------------------
# 4. PAGE HEADER
# --------------------------------------------
st.title("💼 AI Job Salary Predictor")
st.markdown("### Predict your expected salary and get career insights, powered by Machine Learning")
st.markdown("---")


# --------------------------------------------
# 5. USER INPUT FORM
# --------------------------------------------
st.subheader("📝 Enter Your Profile")
col1, col2 = st.columns(2)

with col1:
    job_title = st.selectbox("Job Title", dropdown_options["job_title"])
    job_category = st.selectbox("Job Category", dropdown_options["job_category"])
    years_of_experience = st.slider("Years of Experience", min_value=0, max_value=20, value=3)
    education_required = st.selectbox("Education Required", dropdown_options["education_required"])

with col2:
    # Set starting values the first time the app loads
    if "country" not in st.session_state:
        st.session_state.country = dropdown_options["country"][0]
    if "city" not in st.session_state:
        st.session_state.city = country_to_cities[st.session_state.country][0]

    st.selectbox("Country", dropdown_options["country"], key="country", on_change=sync_city_from_country)
    st.selectbox("City", country_to_cities[st.session_state.country], key="city", on_change=sync_country_from_city)

    country = st.session_state.country
    city = st.session_state.city

    company_size = st.selectbox("Company Size", dropdown_options["company_size"])
    industry = st.selectbox("Industry", dropdown_options["industry"])
    remote_work = st.selectbox("Remote Work", dropdown_options["remote_work"])

st.markdown("---")


# --------------------------------------------
# 6. PREDICTION LOGIC
# --------------------------------------------
if st.button("🔮 Predict Salary", use_container_width=True):

    experience_level = get_experience_level(years_of_experience)

    input_dict = {
        "job_title": job_title,
        "job_category": job_category,
        "years_of_experience": years_of_experience,
        "education_required": education_required,
        "city": city,
        "country": country,
        "company_size": company_size,
        "industry": industry,
        "remote_work": remote_work,
        "experience_level": experience_level
    }

    input_df = pd.DataFrame([input_dict])

    for column in CATEGORICAL_COLUMNS:
        input_df[column] = label_encoders[column].transform(input_df[column])

    input_df = input_df[INPUT_FEATURES]

    predicted_salary = model.predict(input_df)[0]
    lower_range = predicted_salary - model_mae
    upper_range = predicted_salary + model_mae

    demand_score = demand_lookup.get(job_title, 50)
    top_skills = skills_lookup.get(job_title, [])


    # --------------------------------------------
    # 7. DISPLAY RESULTS
    # --------------------------------------------
    st.markdown("## 📊 Your Results")
    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(label="💰 Predicted Annual Salary", value=f"${predicted_salary:,.0f}")
    with result_col2:
        st.metric(label="📊 Estimated Salary Range", value=f"${lower_range:,.0f} - ${upper_range:,.0f}")

    st.markdown("### 📈 Market Demand")
    st.markdown(f"**{demand_score:.0f} / 100**  &nbsp;  {get_demand_stars(demand_score)}  &nbsp;  **{get_demand_label(demand_score)}**")
    st.caption("Based on the average market demand score for this job title in the dataset.")

    st.markdown("### 🛠 Top Required Skills for This Role")
    if top_skills:
        for skill in top_skills:
            st.markdown(f"- {skill}")
    else:
        st.write("No skill data available for this job title.")

    st.markdown("---")
    st.caption("⚠️ Note: This prediction is based on historical job market data and is meant "
               "to serve as a general estimate, not a guaranteed offer.")
