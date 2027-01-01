import streamlit as st
import pickle
import numpy as np
import pandas as pd
import requests
import nltk
import re
import PyPDF2
import docx
import io
import time
from pptx import Presentation
import datetime as dt

# --- IMPORTS FOR STOCK PREDICTION ---
import matplotlib.pyplot as plt
import yfinance as yf
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# --- IMPORTS FOR HOUSE PRICE PREDICTION ---
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn import metrics

# Set page config at the very top
st.set_page_config(page_title="AI Model Hub", layout="wide")

# NLTK Downloads for Resume Screening
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

# ==========================================
# --- Theme (Dark / Light) ---
# ==========================================
THEMES = {
    "dark": {"bg": "#0A0912", "side": "#13111F", "card": "#13111F", "text": "#F5F6FA",
             "muted": "#A9AFBF", "border": "#2E3342", "input": "#222633"},
    "light": {"bg": "#F1EFF7", "side": "#E6E2F2", "card": "#FAF9FD", "text": "#151823",
              "muted": "#545B6D", "border": "#D5D9E4", "input": "#FFFFFF"},
}
ACCENT = "#5B21B6"

st.session_state.setdefault("theme", "dark")


def set_theme(name):
    st.session_state.theme = name


t = THEMES[st.session_state.theme]

# Charts follow the selected theme
plt.rcParams.update({
    "figure.facecolor": t["card"], "axes.facecolor": t["card"],
    "text.color": t["text"], "axes.labelcolor": t["text"],
    "xtick.color": t["muted"], "ytick.color": t["muted"],
    "axes.edgecolor": t["border"], "legend.facecolor": t["card"],
    "legend.edgecolor": t["border"], "axes.grid": True,
    "grid.color": t["border"], "grid.linewidth": 0.6,
})

# ==========================================
# --- Custom CSS ---
# ==========================================
css_vars = "".join(f"--{k}:{v};" for k, v in t.items()) + f"--accent:{ACCENT};"

st.markdown(f"<style>:root{{{css_vars}color-scheme:{st.session_state.theme};}}</style>",
            unsafe_allow_html=True)

st.markdown("""
    <style>
    /* PAGE */
    .stApp, [data-testid="stHeader"] { background-color: var(--bg); color: var(--text); }
    [data-testid="stSidebar"] { background-color: var(--side); border-right: 1px solid var(--border); }
    .stApp p, .stApp li, .stApp label, .stApp summary,
    [data-testid="stHeader"] button, [data-testid="stHeader"] span,
    [data-testid="stSidebar"] button[kind="header"],
    [data-testid="stSidebarCollapseButton"] span { color: var(--text); }
    [data-testid="stCaptionContainer"] p { color: var(--muted); }
    hr { border-color: var(--border) !important; }
    .block-container { max-width: 1200px; }

    /* HEADINGS */
    h1, h2, h3, h4, h5, h6 {
        color: var(--text) !important;
        text-transform: uppercase !important;
        font-family: "Century Gothic", "Questrial", sans-serif !important;
        text-align: center !important;
    }

    /* INPUTS & DROPDOWNS */
    [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"],
    .stApp input, [data-testid="stNumberInput"] button,
    [data-testid="stSelectbox"] [role="group"],
    [data-testid="stFileUploaderDropzone"] {
        background-color: var(--input) !important;
        color: var(--text) !important;
        border-color: var(--border) !important;
    }
    [data-baseweb="select"] *, [data-testid="stFileUploader"] *,
    [data-testid="stSelectbox"] svg { color: var(--text); }
    [data-baseweb="popover"] > div, [data-baseweb="menu"], [role="listbox"],
    [data-testid="stSelectboxVirtualDropdown"] { background-color: var(--input) !important; }
    [role="option"], [role="option"] * { color: var(--text) !important; }
    [role="option"]:hover, [role="option"][aria-selected="true"] { background-color: var(--side) !important; }

    /* CARDS & EXPANDERS */
    [data-testid="stExpander"] details, [class*="st-key-card_"] {
        background-color: var(--card);
        border: 1px solid var(--border);
        border-radius: 12px;
    }
    [class*="st-key-card_"] { padding: 1rem; transition: border-color 0.2s; }
    [class*="st-key-card_"]:hover { border-color: var(--accent); }
    [data-testid="stImage"] img { border-radius: 12px; }

    /* TABLES */
    [data-testid="stTable"] table, [data-testid="stTable"] th, [data-testid="stTable"] td {
        color: var(--text) !important;
        border-color: var(--border) !important;
    }

    /* BUTTONS */
    .stApp .stButton > button {
        background-color: var(--accent);
        border: 1px solid var(--accent);
        border-radius: 8px;
        font-weight: bold;
    }
    .stApp .stButton > button p, .stApp .stButton > button span { color: #FFFFFF; }
    .stApp .stButton > button:hover { background-color: #4C1D95; border-color: #4C1D95; }
    .stApp .stButton > button:focus-visible { outline: 3px solid var(--text); outline-offset: 2px; }

    /* THEME SWITCH: inactive option is outlined */
    .stApp .st-key-theme_switch button[data-testid="stBaseButton-secondary"] {
        background-color: transparent;
        border-color: var(--border);
    }
    .stApp .st-key-theme_switch button[data-testid="stBaseButton-secondary"] p { color: var(--text); }

    /* REPLACE DEFAULT RED HIGHLIGHTS */
    [data-baseweb="select"] > div:focus-within, [data-baseweb="input"]:focus-within,
    [data-testid="stSelectbox"] [role="group"]:focus-within { border-color: var(--accent) !important; }
    [data-testid="stSpinner"] i { border-top-color: var(--accent) !important; }

    /* SIDEBAR BRAND */
    [data-testid="stSidebar"] {
        background-image: linear-gradient(180deg, rgba(91,33,182,0.22), rgba(196,181,253,0.10) 45%, transparent);
    }
    .brand {
        text-align: center;
        padding: 20px 12px;
        border-radius: 16px;
        background: linear-gradient(135deg, #2E1065, #5B21B6);
        box-shadow: 0 8px 24px rgba(46,16,101,0.45);
    }
    .stApp .brand div { color: #FFFFFF; }
    .brand-icon { font-size: 42px; line-height: 1.2; }
    .brand-name { font: bold 22px "Century Gothic", "Questrial", sans-serif; letter-spacing: 1px; }
    .brand-sub { font-size: 13px; }

    /* SIDEBAR MENU */
    .st-key-project, .st-key-project [role="radiogroup"],
    .st-key-project [data-testid="stRadio"] { width: 100%; }
    .st-key-project [role="radiogroup"] { gap: 8px; }
    .st-key-project [role="radiogroup"] label {
        width: 100%;
        margin: 0;
        padding: 11px 14px;
        border: 1px solid var(--border);
        border-radius: 12px;
        background: var(--card);
        cursor: pointer;
        transition: transform 0.2s, border-color 0.2s;
    }
    .st-key-project [role="radiogroup"] label:hover { transform: translateX(5px); border-color: var(--accent); }
    .st-key-project [role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(90deg, #2E1065, #5B21B6);
        border-color: transparent;
        box-shadow: 0 4px 14px rgba(46,16,101,0.45);
    }
    .st-key-project [role="radiogroup"] label:has(input:checked) p { color: #FFFFFF; font-weight: bold; }
    .st-key-project [role="radiogroup"] label:focus-within { outline: 2px solid var(--text); }
    /* hide the radio dot */
    .st-key-project [role="radiogroup"] label > div:first-of-type:not(:has(p)) { display: none; }

    /* MIDDLE AREA */
    .stApp {
        background-image: radial-gradient(ellipse at top, rgba(91,33,182,0.18), transparent 60%);
    }
    .hero, .stApp [data-testid="stMain"] [data-testid="stHeading"] h1 {
        background: linear-gradient(120deg, #170B33, #3B1780);
        border: 1px solid rgba(196,181,253,0.25);
        border-radius: 18px;
        padding: 26px 20px;
    }
    .stApp .hero h1, .stApp [data-testid="stMain"] [data-testid="stHeading"] h1 { color: #F5F3FF !important; }
    .hero h1 { padding: 0; }
    .stApp .hero p { color: #C4B5FD; text-align: center; margin: 8px 0 0; }
    .st-key-hub_image img {
        width: 100%;
        height: 360px;
        object-fit: cover;
        border: 1px solid var(--border);
    }
    .stApp [class*="st-key-card_"] {
        border-top: 4px solid var(--accent);
        background-image: linear-gradient(180deg, rgba(91,33,182,0.20), transparent 70%);
    }

    /* PROJECT CARD EFFECT: mouse hover, finger touch and keyboard focus */
    .stApp [class*="st-key-card_"] {
        position: relative;
        overflow: hidden;
        transition: transform 0.3s ease, box-shadow 0.3s ease, border-color 0.3s ease;
        -webkit-tap-highlight-color: transparent;
    }
    .stApp [class*="st-key-card_"]:hover,
    .stApp [class*="st-key-card_"]:active,
    .stApp [class*="st-key-card_"]:focus-within {
        transform: translateY(-10px) scale(1.03);
        border-color: #A78BFA;
        box-shadow: 0 16px 34px rgba(91,33,182,0.55);
    }
    /* light sweep across the card */
    .stApp [class*="st-key-card_"]::after {
        content: "";
        position: absolute;
        top: 0;
        left: -80%;
        width: 50%;
        height: 100%;
        background: linear-gradient(100deg, transparent, rgba(196,181,253,0.28), transparent);
        transform: skewX(-20deg);
        pointer-events: none;
    }
    .stApp [class*="st-key-card_"]:hover::after,
    .stApp [class*="st-key-card_"]:active::after { left: 130%; transition: left 0.7s ease; }
    @media (prefers-reduced-motion: reduce) {
        .stApp [class*="st-key-card_"], .stApp [class*="st-key-card_"]::after { transition: none !important; }
        .stApp [class*="st-key-card_"]:hover, .stApp [class*="st-key-card_"]:active,
        .stApp [class*="st-key-card_"]:focus-within { transform: none; }
        .stApp [class*="st-key-card_"]::after { display: none; }
    }

    /* SCROLL EFFECT: cards flip up one after another as the page scrolls */
    @keyframes card-rise {
        from { opacity: 0; translate: 0 90px; rotate: x 55deg; scale: 0.8; filter: blur(6px); }
        to   { opacity: 1; translate: 0 0; rotate: x 0deg; scale: 1; filter: blur(0); }
    }
    @supports (animation-timeline: view()) {
        @media (prefers-reduced-motion: no-preference) {
            .stApp [class*="st-key-card_"] {
                animation: card-rise linear both;
                animation-timeline: view();
                animation-range: entry 0% entry 80%;
                transform-origin: bottom center;
            }
            .stApp :is(.st-key-card_1, .st-key-card_4) { animation-range: entry 10% entry 95%; }
            .stApp .st-key-card_2 { animation-range: entry 20% entry 110%; }
        }
    }

    /* MOVIE CARDS */
    .movie-container { text-align: center; margin-bottom: 20px; }
    .movie-img {
        width: 100%;
        border-radius: 10px;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .movie-img:hover { transform: scale(1.05); box-shadow: 0 10px 20px rgba(0,0,0,0.35); }
    .movie-title {
        font-size: 14px;
        font-weight: 600;
        height: 42px;
        margin-bottom: 5px;
        overflow: hidden;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
    }
    @media (prefers-reduced-motion: reduce) {
        .movie-img, [class*="st-key-card_"], .st-key-project label { transition: none; }
        .movie-img:hover { transform: none; }
    }
    </style>
    """, unsafe_allow_html=True)


# ==========================================
# --- Cached Functions (Data & Models) ---
# ==========================================
@st.cache_resource
def load_crop_models():
    dtr = pickle.load(open('Crop Yield Prediction/dtr.pkl', 'rb'))
    preprocessor = pickle.load(open('Crop Yield Prediction/preprocessor.pkl', 'rb'))
    return dtr, preprocessor


@st.cache_resource
def load_movie_data():
    with open('Movie_recommendor_system/movie_dict.pkl', 'rb') as f:
        movies_dict = pickle.load(f)
        movies = pd.DataFrame(movies_dict)
    with open('Movie_recommendor_system/similarity.pkl', 'rb') as f:
        similarity = pickle.load(f)
    return movies, similarity


@st.cache_resource
def load_resume_models():
    clf = pickle.load(open('Resume Screening Model/model.pkl', 'rb'))
    tfidf = pickle.load(open('Resume Screening Model/tfidf.pkl', 'rb'))
    le = pickle.load(open('Resume Screening Model/encoder.pkl', 'rb'))
    return clf, tfidf, le


@st.cache_resource
def load_and_train_house_model():
    house_price_dataset = fetch_california_housing()
    house_price_dataframe = pd.DataFrame(house_price_dataset.data, columns=house_price_dataset.feature_names)
    house_price_dataframe['price'] = house_price_dataset.target

    X = house_price_dataframe.drop(['price'], axis=1)
    Y = house_price_dataframe['price']
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)

    model = XGBRegressor()
    model.fit(X_train, Y_train)

    test_predictions = model.predict(X_test)
    r2 = metrics.r2_score(Y_test, test_predictions)
    mae = metrics.mean_absolute_error(Y_test, test_predictions)

    return model, r2, mae


@st.cache_resource
def load_stock_model():
    return load_model('Stock Price Prediction/keras_model.keras')


@st.cache_data
def load_stock_data(ticker, start, end):
    return yf.download(ticker, start=start, end=end)


# ==========================================
# --- Core Logic Functions ---
# ==========================================
def fetch_poster(movie_id):
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key=429d8ef2a929d522ee1b9cb1043e6961&language=en-US"
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        data = response.json()
        poster_path = data.get('poster_path')

        if poster_path:
            return "https://image.tmdb.org/t/p/w500" + poster_path
        else:
            return "https://via.placeholder.com/500x750?text=No+Image"
    except requests.exceptions.RequestException:
        return "https://via.placeholder.com/500x750?text=Error"


def recommend_movies(movie_title, movies_df, similarity_matrix):
    try:
        movie_index = movies_df[movies_df['title'] == movie_title].index[0]
        distances = similarity_matrix[movie_index]
        movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]

        recommended_movie_titles = []
        recommended_movie_posters = []

        for i in movies_list:
            movie_id = movies_df.iloc[i[0]].movie_id
            recommended_movie_titles.append(movies_df.iloc[i[0]].title)
            recommended_movie_posters.append(fetch_poster(movie_id))

        return recommended_movie_titles, recommended_movie_posters
    except Exception as e:
        st.error(f"An error occurred in recommendation logic: {e}")
        return [], []


def cleanResume(txt):
    cleanText = re.sub('http\\S+\\s', ' ', txt)
    cleanText = re.sub('RT|cc', ' ', cleanText)
    cleanText = re.sub('#\\S+\\s', ' ', cleanText)
    cleanText = re.sub('@\\S+', ' ', cleanText)
    cleanText = re.sub('[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"""), ' ', cleanText)
    cleanText = re.sub(r'[^\\x00-\\x7f]', ' ', cleanText)
    cleanText = re.sub('\\s+', ' ', cleanText)
    return cleanText


def extract_text_from_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ''
    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    return text


def extract_text_from_docx(file):
    doc = docx.Document(file)
    text = ''
    for para in doc.paragraphs:
        text += para.text + '\n'
    return text


def extract_text_from_txt(file):
    try:
        text = file.read().decode('utf-8')
    except UnicodeDecodeError:
        text = file.read().decode('latin-1')
    return text


def extract_text_from_pptx(file):
    ppt = Presentation(file)
    text = ""
    for slide in ppt.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                text += shape.text + "\n"
    return text


def handle_file_upload(uploaded_file):
    file_extension = uploaded_file.name.split('.')[-1].lower()

    if file_extension == 'pdf':
        text = extract_text_from_pdf(uploaded_file)
    elif file_extension == 'docx':
        text = extract_text_from_docx(uploaded_file)
    elif file_extension == 'txt':
        text = extract_text_from_txt(uploaded_file)
    elif file_extension == 'pptx':
        text = extract_text_from_pptx(uploaded_file)
    else:
        raise ValueError("Unsupported file type. Please upload a PDF, DOCX, TXT, or PPTX file.")
    return text


def predict_resume_category(resume_text, clf, tfidf):
    cleaned_text = cleanResume(resume_text)
    vectorized_text = tfidf.transform([cleaned_text])
    prediction = clf.predict(vectorized_text)[0]
    return prediction


# ==========================================
# --- Sidebar Navigation ---
# ==========================================
st.sidebar.markdown(
    "<div class='brand'><div class='brand-icon'>🧠</div>"
    "<div class='brand-name'>AI MODEL HUB</div>"
    "<div class='brand-sub'>5 projects ready to try</div></div>",
    unsafe_allow_html=True)

project_options = [
    "🏠 Home",
    "🌾 Crop Yield Prediction",
    "🏘️ House Price Prediction",
    "🎬 Movie Recommendation System",
    "📈 Stock Price Prediction",
    "📄 Resume Screening Model",
]



def open_project(name):
    st.session_state.project = name


selected_project = st.sidebar.radio("Choose a project", project_options, key="project")

with st.sidebar.container(key="theme_switch"):
    dark_col, light_col = st.columns(2)
    dark_col.button("🌙 Dark", on_click=set_theme, args=("dark",), width="stretch",
                    type="primary" if st.session_state.theme == "dark" else "secondary")
    light_col.button("☀️ Light", on_click=set_theme, args=("light",), width="stretch",
                     type="primary" if st.session_state.theme == "light" else "secondary")

# ==========================================
# --- App Routing & Pages ---
# ==========================================

if selected_project == "🏠 Home":
    st.markdown(
        "<div class='hero'><h1>Welcome to My AI Model Hub: Multi-Model Intelligence Engine</h1>"
        "<p>Five machine learning projects you can try right here</p></div>",
        unsafe_allow_html=True)

    try:
        with st.container(key="hub_image"):
            st.image("Images/AI Model Hub Hero Banner.png", width="stretch")
    except Exception:
        st.warning("⚠️ AI Hub image not found. Make sure 'AI Model hub.png' is inside the 'Images' folder.")

    st.subheader("Explore the projects")
    st.write(
        "Welcome to the digital nervous system of my model hub. Pick a project below or from the sidebar to try it.")
    st.divider()

    descriptions = [
        "Forecasts farm output from rainfall, temperature and pesticide use.",
        "Estimates California house prices from location, size and income data.",
        "Suggests five films similar to one you already like.",
        "Charts stock trends and predicts prices with deep learning.",
        "Predicts a job category from an uploaded resume.",
    ]
    projects = list(zip(project_options[1:], descriptions))

    for row_start in range(0, len(projects), 3):
        cols = st.columns(3)
        for offset, (col, (name, about)) in enumerate(zip(cols, projects[row_start:row_start + 3])):
            with col.container(key=f"card_{row_start + offset}", border=False, height=250):
                st.subheader(name)
                st.write(about)
                st.button("Open project", key=f"open_{row_start + offset}",
                          on_click=open_project, args=(name,), width="stretch")

# ==========================================
# 🌾 CROP YIELD PREDICTION SECTION
# ==========================================
elif selected_project == "🌾 Crop Yield Prediction":
    st.title("🌾 Crop Yield Prediction")

    try:
        st.image("Images/crop.png", width="stretch")
    except Exception:
        pass

    st.divider()
    st.markdown(
        "<p style='text-align: center;'>Enter the details of your farm and environment to predict the expected crop yield.</p>",
        unsafe_allow_html=True)
    st.divider()

    try:
        dtr, preprocessor = load_crop_models()

        col1, col2 = st.columns(2)

        with col1:
            year = st.number_input("Year", value=1990)
            rainfall = st.number_input("Average Rainfall (mm/year)", min_value=0.0, value=1485.0)
            pesticides = st.number_input("Pesticides Used (tonnes)", min_value=0.0, value=121.0)

        with col2:
            temp = st.number_input("Average Temperature (°C)", min_value=-10.0, max_value=60.0, value=16.37)
            area_list = ["Algeria", "Angola", "Argentina", "Armenia", "Australia", "Austria", "Azerbaijan", "Bahamas",
                         "Bahrain", "Bangladesh", "Belarus", "Belgium", "Botswana", "Brazil", "Bulgaria",
                         "Burkina Faso",
                         "Burundi", "Cameroon", "Canada", "Central African Republic", "Chile", "Colombia", "Croatia",
                         "Denmark", "Dominican Republic", "Ecuador", "Egypt", "El Salvador", "Eritrea", "Estonia",
                         "Finland", "France", "Germany", "Ghana", "Greece", "Guatemala", "Guinea", "Guyana", "Haiti",
                         "Honduras", "Hungary", "India", "Indonesia", "Iraq", "Ireland", "Italy", "Jamaica", "Japan",
                         "Kazakhstan", "Kenya", "Latvia", "Lebanon", "Lesotho", "Libya", "Lithuania", "Madagascar",
                         "Malawi", "Malaysia", "Mali", "Mauritania", "Mauritius", "Mexico", "Zambia", "Zimbabwe"]
            area = st.selectbox("Area", area_list)
            crop_list = ["Maize", "Plantains and others", "Potatoes", "Rice, paddy", "Sorghum", "Soybeans",
                         "Sweet potatoes", "Wheat", "Yams"]
            item = st.selectbox("Crop Type", crop_list)

        st.divider()

        if st.button("Predict Crop Yield 🚀", width="stretch"):
            with st.spinner("Calculating predictions..."):
                try:
                    input_data = pd.DataFrame([[year, rainfall, pesticides, temp, area, item]],
                                              columns=['Year', 'average_rain_fall_mm_per_year', 'pesticides_tonnes',
                                                       'avg_temp', 'Area', 'Item'])
                    transformed_features = preprocessor.transform(input_data)
                    prediction = dtr.predict(transformed_features)
                    st.success(f"### 🎉 Predicted Yield: {prediction[0]:.2f} hg/ha")
                except Exception as e:
                    st.error(f"❌ An error occurred during prediction: {e}")

    except FileNotFoundError as e:
        st.error(
            f"❌ Error loading models. Please ensure files are inside the 'Crop Yield Prediction' folder. Details: {e}")

# ==========================================
# 🎬 MOVIE RECOMMENDATION SECTION
# ==========================================
elif selected_project == "🎬 Movie Recommendation System":
    st.title("🎬 Movie Recommendation System")

    try:
        st.image("Images/movie.png", width="stretch")
    except Exception:
        pass

    st.divider()
    st.markdown(
        "<p style='text-align: center;'>Our AI analyzes content similarity to recommend 5 movies you will love based on your selection.</p>",
        unsafe_allow_html=True)
    st.divider()

    try:
        with st.spinner("Loading Movie Database and Similarity Matrix..."):
            movies_df, similarity_matrix = load_movie_data()
        st.success("✅ Movie Recommendation Matrix Loaded Successfully!")

        movie_title_list = movies_df['title'].values

        selected_movie = st.selectbox(
            "🎥 Choose a movie you like from the dropdown:",
            movie_title_list,
            index=None,
            placeholder="Search or Select a Movie..."
        )

        if st.button("Recommend", width="stretch"):
            if selected_movie:
                with st.spinner(f"Fetching recommendations for **{selected_movie}**..."):
                    names, posters = recommend_movies(selected_movie, movies_df, similarity_matrix)

                if names and posters:
                    st.subheader(f"If you liked **{selected_movie}**, you might enjoy these:")
                    cols = st.columns(5)
                    for col, name, poster in zip(cols, names, posters):
                        with col:
                            st.markdown(f"""
                                <div class="movie-container">
                                    <div class="movie-title">{name}</div>
                                    <img src="{poster}" class="movie-img">
                                </div>
                            """, unsafe_allow_html=True)
            else:
                st.warning("Please select a movie first.")

    except FileNotFoundError as e:
        st.error(f"❌ Error loading movie models. Detailed Error: {e}")
    except Exception as e:
        st.error(f"❌ An unexpected error occurred: {e}")

# ==========================================
# 📄 RESUME SCREENING SECTION
# ==========================================
elif selected_project == "📄 Resume Screening Model":
    st.title("📄 Resume Screening Model")

    try:
        st.image("Images/resumee.png", width="stretch")
    except Exception:
        pass

    st.divider()
    st.markdown(
        "<p style='text-align: center;'>Upload a resume in PDF, TXT, DOCX, or PPTX format to predict the job category.</p>",
        unsafe_allow_html=True)
    st.divider()

    try:
        clf, tfidf, le = load_resume_models()

        uploaded_file = st.file_uploader("Upload Resume", type=["pdf", "docx", "txt", "pptx"])

        if uploaded_file is not None:
            try:
                resume_text = handle_file_upload(uploaded_file)
                st.success("File uploaded and read successfully!")

                with st.expander("View Extracted Text"):
                    st.write(resume_text)

                if st.button("Predict Category", width="stretch"):
                    if resume_text.strip():
                        st.subheader("Prediction Results")
                        with st.spinner("Analyzing Resume..."):
                            prediction_number = predict_resume_category(resume_text, clf, tfidf)

                            if isinstance(prediction_number, (np.ndarray, list)):
                                category_name = le.inverse_transform(prediction_number)[0]
                            else:
                                category_name = le.inverse_transform([prediction_number])[0]

                        st.success(f"### Predicted Job Category: **{category_name}**")
                    else:
                        st.warning("No readable text found in the document.")

            except Exception as e:
                st.error(f"An error occurred while reading or processing the file: {e}")

    except FileNotFoundError as e:
        st.error(
            f"❌ Error loading resume models. Make sure files are in the 'Resume Screening Model' folder. Details: {e}")

# ==========================================
# 📈 STOCK PRICE PREDICTION SECTION
# ==========================================
elif selected_project == "📈 Stock Price Prediction":
    st.title("📈 Stock Price Prediction App")

    try:
        st.image("Images/stock.png", width="stretch")
    except Exception:
        pass

    st.divider()
    popular_stocks = [
        'POWERGRID.NS', 'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS',
        'INFY.NS', 'ICICIBANK.NS', 'TATAMOTORS.NS', 'SBIN.NS',
        'BHARTIARTL.NS', 'ITC.NS', 'BAJFINANCE.NS', 'ASIANPAINT.NS',
        'AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN'
    ]

    selected_stock = st.selectbox('Search or Select Stock Ticker', popular_stocks + ['Other'])

    if selected_stock == 'Other':
        user_input = st.text_input('Enter Custom Stock Ticker (e.g., WIPRO.NS)', 'WIPRO.NS')
    else:
        user_input = selected_stock

    # Download the data (Dynamic up to today)
    start = dt.datetime(2000, 1, 1)
    end = dt.date.today()  # Changed to always grab the latest market data

    st.subheader(f"Fetching Data for {user_input}...")
    try:
        df = load_stock_data(user_input, start, end)
        if df.empty:
            st.error("No data found for the given ticker. Please try a valid symbol.")
            st.stop()
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        st.stop()

    st.subheader(f'Data from 2000 - {end.year}')
    st.table(df.describe())

    # Plotting functions (Using plt.close() to prevent memory leaks)
    st.subheader('Closing Price vs Time chart')
    fig = plt.figure(figsize=(12, 6))
    plt.plot(df['Close'], label='Closing Price', linewidth=1)
    plt.legend()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader('Closing Price vs Time chart with 100MA')
    ma100 = df['Close'].rolling(100).mean()
    fig = plt.figure(figsize=(12, 6))
    plt.plot(df['Close'], label='Closing Price', linewidth=1)
    plt.plot(ma100, label='100 Days MA', linewidth=1.5)
    plt.legend()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader('Closing Price vs Time chart with 100MA & 200MA')
    ma200 = df['Close'].rolling(200).mean()
    fig = plt.figure(figsize=(12, 6))
    plt.plot(df['Close'], label='Closing Price', linewidth=1)
    plt.plot(ma100, label='100 Days MA', linewidth=1.5)
    plt.plot(ma200, label='200 Days MA', linewidth=1.5)
    plt.legend()
    st.pyplot(fig)
    plt.close(fig)

    data_training = pd.DataFrame(df['Close'][0:int(len(df) * 0.70)])
    data_testing = pd.DataFrame(df['Close'][int(len(df) * 0.70): int(len(df))])

    st.subheader('Model Predictions')
    try:
        model = load_stock_model()
    except Exception as e:
        st.error(
            f"Model file 'Stock Price Prediction/keras_model.keras' not found! Please ensure it is saved in the same directory.")
        st.stop()

    past_100_days = data_training.tail(100)
    final_df = pd.concat([past_100_days, data_testing], ignore_index=True)

    scaler = MinMaxScaler(feature_range=(0, 1))
    input_data = scaler.fit_transform(final_df)

    x_test = []
    y_test = []

    for i in range(100, input_data.shape[0]):
        x_test.append(input_data[i - 100:i])
        y_test.append(input_data[i, 0])

    x_test, y_test = np.array(x_test), np.array(y_test)
    y_predicted = model.predict(x_test)

    scale_factor = 1 / scaler.scale_[0]
    y_predicted = y_predicted * scale_factor
    y_test = y_test * scale_factor

    st.subheader('Predictions vs Original')
    fig2 = plt.figure(figsize=(12, 6))
    plt.plot(y_test, label='Original Price', color='#14B8A6', linewidth=1.5)
    plt.plot(y_predicted, label='Predicted Price', color=ACCENT, linewidth=1.5)
    plt.xlabel('Time')
    plt.ylabel('Price')
    plt.legend()
    st.pyplot(fig2)
    plt.close(fig2)

# ==========================================
# 🏘️ HOUSE PRICE PREDICTION SECTION
# ==========================================
elif selected_project == "🏘️ House Price Prediction":
    st.title("🏡 California House Price Predictor")

    try:
        st.image("Images/house.png", width="stretch")
    except Exception:
        pass

    st.divider()
    st.markdown(
        "<p style='text-align: center;'>Enter the features of the house below to get an estimated price based on the California Housing Dataset.</p>",
        unsafe_allow_html=True)
    st.divider()

    with st.spinner("Loading dataset and training XGBoost model..."):
        model, r2, mae = load_and_train_house_model()

    st.sidebar.divider()
    st.sidebar.header("Model Performance")
    st.sidebar.write("Evaluation metrics on test data:")
    st.sidebar.write(f"**R² Score:** {r2:.4f}")
    st.sidebar.write(f"**Mean Absolute Error:** {mae:.4f}")

    st.subheader("Input House Features")

    col1, col2 = st.columns(2)

    with col1:
        MedInc = st.number_input("Median Income (in $10k)", min_value=0.0, max_value=20.0, value=3.87)
        HouseAge = st.number_input("House Age (Years)", min_value=1, max_value=100, value=28)
        AveRooms = st.number_input("Average Rooms", min_value=1, max_value=20, value=5)
        AveBedrms = st.number_input("Average Bedrooms", min_value=0, max_value=10, value=1)

    with col2:
        Population = st.number_input("Population", min_value=10.0, max_value=50000.0, value=1425.0)
        AveOccup = st.number_input("Average Occupancy", min_value=1.0, max_value=20.0, value=3.0)
        Latitude = st.number_input("Latitude", min_value=32.0, max_value=42.0, value=35.6)
        Longitude = st.number_input("Longitude", min_value=-125.0, max_value=-114.0, value=-119.5)

    st.divider()

    if st.button("Predict Price 🚀", width="stretch"):
        input_data = np.array([[MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude]])

        with st.spinner("Predicting Price..."):
            prediction = model.predict(input_data)

        estimated_price = prediction[0] * 100000
        st.success(f"### 🏡 Estimated House Price: ${estimated_price:,.2f}")