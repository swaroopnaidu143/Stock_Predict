import streamlit as st
import pandas as pd
import nltk
import unicodedata
import yfinance as yf
import matplotlib.pyplot as plt

from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ============================================
# NLTK Resources
# ============================================
nltk.download("vader_lexicon")
sid = SentimentIntensityAnalyzer()

# ============================================
# Load dataset
# ============================================
df_stocks = pd.read_pickle("./Data/Pickled ten year filtered data (Articles + DJIA).pkl")

# ============================================
# Sentiment Assignment
# ============================================
df_stocks["compound"] = 0.0
df_stocks["neg"] = 0.0
df_stocks["neu"] = 0.0
df_stocks["pos"] = 0.0

for idx, row in df_stocks.iterrows():
    try:
        text = unicodedata.normalize("NFKD", str(row["articles"]))
        scores = sid.polarity_scores(text)

        df_stocks.at[idx, "compound"] = scores["compound"]
        df_stocks.at[idx, "neg"] = scores["neg"]
        df_stocks.at[idx, "neu"] = scores["neu"]
        df_stocks.at[idx, "pos"] = scores["pos"]
    except:
        pass

# ============================================
# Create target label (UP/DOWN)
# ============================================
df_stocks["price_movement"] = df_stocks["close"].diff().shift(-1)
df_stocks["target"] = df_stocks["price_movement"].apply(lambda x: 1 if x > 0 else 0)
df_stocks.dropna(inplace=True)

# ============================================
# Train ML Model
# ============================================
X = df_stocks[["compound", "neg", "neu", "pos"]]
y = df_stocks["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# ============================================
# Streamlit Navigation
# ============================================
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio("Go to", ["📈 Prediction", "📊 Analytics Dashboard"])

# ============================================
# PAGE 1 — PREDICTION PAGE
# ============================================
if page == "📈 Prediction":
    st.title("📈 Stock Movement Prediction (Sentiment + ML)")

    ticker = st.text_input("Enter Stock Ticker (Example: AAPL, TSLA, AMZN):")
    user_text = st.text_area("Enter a news article or sentence:")

    if st.button("Predict Movement"):
        if ticker.strip() == "":
            st.error("Enter a valid stock ticker!")
        elif user_text.strip() == "":
            st.error("Enter some text for analysis!")
        else:
            text = unicodedata.normalize("NFKD", user_text)
            scores = sid.polarity_scores(text)

            features = pd.DataFrame([[
                scores["compound"],
                scores["neg"],
                scores["neu"],
                scores["pos"]
            ]], columns=["compound", "neg", "neu", "pos"])

            pred = model.predict(features)[0]

            # Show prediction
            if pred == 1:
                st.success("📈 The model predicts the stock will **GO UP** tomorrow.")
            else:
                st.error("📉 The model predicts the stock will **GO DOWN** tomorrow.")

            # Fetch live stock price
            try:
                data = yf.Ticker(ticker).history(period="1d")
                price = data["Close"].iloc[-1]
                st.info(f"💵 **Current Stock Price of {ticker}:** ${price:.2f}")
            except:
                st.warning("Unable to fetch stock price. Check ticker symbol.")

# ============================================
# PAGE 2 — DASHBOARD PAGE
# ============================================
elif page == "📊 Analytics Dashboard":
    st.title("📊 Analytics Dashboard")

    st.subheader("📌 Model Accuracy")
    st.write(f"**Accuracy: {accuracy * 100:.2f}%**")

    st.subheader("📌 Confusion Matrix")
    st.write(confusion_matrix(y_test, y_pred))

    st.subheader("📌 Classification Report")
    st.text(classification_report(y_test, y_pred))

    st.subheader("📌 Actual vs Predicted Graph")

    plt.figure(figsize=(12, 5))
    plt.plot(df_stocks.index[-len(y_test):], y_test.values, label="Actual")
    plt.plot(df_stocks.index[-len(y_test):], y_pred, label="Predicted")
    plt.legend()
    st.pyplot(plt)
