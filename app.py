# -----------------------------------------
# IMPORT LIBRARIES
# -----------------------------------------

import streamlit as st
import pandas as pd
import joblib

# -----------------------------------------
# LOAD TRAINED MODEL
# -----------------------------------------

model = joblib.load('models/bike_rental_model.pkl')

feature_names = joblib.load('models/bike_rental_features.pkl')

print("Model loaded successfully!")

# -----------------------------------------
# APP TITLE AND DESCRIPTION
# -----------------------------------------

st.set_page_config(
    page_title="Bike Rental Demand Prediction",
    page_icon="🚲",
    layout="centered"
)

st.title("🚲 Bike Rental Demand Prediction")

st.write(
    "Predict the number of bikes rented per hour "
    "based on weather and time-related conditions."
)

st.divider()

# -----------------------------------------
# USER INPUT SECTION
# -----------------------------------------

st.subheader("Enter Rental Conditions")

# Time-related features
st.markdown("### 🕒 Time Information")

col1, col2 = st.columns(2)

with col1:
    season = st.selectbox(
        "Season",
        [1, 2, 3, 4],
        format_func=lambda x: {
            1: "Spring",
            2: "Summer",
            3: "Fall",
            4: "Winter"
        }[x]
    )

    month = st.selectbox("Month", list(range(1, 13)))

    hour = st.selectbox("Hour of the Day", list(range(24)))

    day = st.number_input(
        "Day of Month",
        min_value=1,
        max_value=31,
        value=15
    )

with col2:
    year = st.selectbox(
        "Year",
        [0, 1],
        format_func=lambda x: "2011" if x == 0 else "2012"
    )

    weekday = st.selectbox(
        "Weekday",
        list(range(7)),
        format_func=lambda x: [
            "Sunday", "Monday", "Tuesday",
            "Wednesday", "Thursday", "Friday", "Saturday"
        ][x]
    )

    holiday = st.selectbox(
        "Holiday",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    workingday = st.selectbox(
        "Working Day",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

st.divider()

# Weather-related features
st.markdown("### 🌤️ Weather Information")

col3, col4 = st.columns(2)

with col3:
    weather = st.selectbox(
        "Weather Condition",
        [1, 2, 3, 4],
        format_func=lambda x: {
            1: "Clear / Partly Cloudy",
            2: "Mist / Cloudy",
            3: "Light Rain / Snow",
            4: "Heavy Rain / Snow"
        }[x]
    )

    temp = st.slider(
        "Temperature (Normalized)",
        0.0, 1.0, 0.5, 0.01
    )

    atemp = st.slider(
        "Feels-like Temperature (Normalized)",
        0.0, 1.0, 0.5, 0.01
    )

with col4:
    humidity = st.slider(
        "Humidity (Normalized)",
        0.0, 1.0, 0.5, 0.01
    )

    windspeed = st.slider(
        "Windspeed (Normalized)",
        0.0, 1.0, 0.2, 0.01
    )

# -----------------------------------------
# PREDICTION
# -----------------------------------------

st.divider()

st.caption(
    "Note: Weather measurements use normalized values "
    "between 0 and 1, as required by the trained model."
)

if st.button("Predict Bike Rentals", type="primary"):

    input_data = {
        'season': season,
        'yr': year,
        'mnth': month,
        'hr': hour,
        'holiday': holiday,
        'weekday': weekday,
        'workingday': workingday,
        'weathersit': weather,
        'temp': temp,
        'atemp': atemp,
        'hum': humidity,
        'windspeed': windspeed,
        'day': day
    }

    # Convert input into DataFrame
    input_df = pd.DataFrame([input_data], columns=feature_names)

    # Predict bike rentals
    prediction = model.predict(input_df)[0]

    st.subheader("Prediction Result")

    st.metric(
        label="Estimated Bike Rentals per Hour",
        value=f"{prediction:,.0f} bikes"
    )

# -----------------------------------------
# MODEL COMPARISON
# -----------------------------------------

st.divider()

st.header("🔥 MODEL COMPARISON TEST")

comparison_data = {
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest",
        "Tuned Random Forest"
    ],
    "MAE": [138.31, 57.41, 45.81, 45.84],
    "RMSE": [183.28, 91.43, 71.11, 70.99],
    "R2 Score": [0.3090, 0.8280, 0.8960, 0.8963]
}

comparison_df = pd.DataFrame(comparison_data)

st.dataframe(
    comparison_df,
    use_container_width=True,
    hide_index=True
)

# -----------------------------------------
# ABOUT THE PROJECT
# -----------------------------------------

st.divider()

st.subheader("About This Project")

st.write(
    """
    This project uses Machine Learning to predict hourly bike rental demand
    based on historical rental patterns, time information, and weather conditions.

    The final model is a tuned Random Forest Regressor trained on the
    Bike Sharing dataset.
    """
)

st.caption("Built with Python, Pandas, Scikit-learn and Streamlit.")

