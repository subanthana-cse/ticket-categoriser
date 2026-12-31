import pandas as pd
import streamlit as st
from model import HUMAN, categorise, train_model

st.set_page_config(page_title="HelpDesk AI | Ticket Categoriser", page_icon="🎫", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1100px; padding-top: 3.5rem;}
.hero {background: linear-gradient(120deg, #0B2A6F, #1D4ED8); color: white;
       padding: 2.5rem; border-radius: 18px; margin-bottom: 1.5rem;}
.hero h1 {color: white; margin: 0; font-size: 2.2rem;}
.hero p {margin: .6rem 0 0; font-size: 1.1rem;}
.card {background: white; border: 1px solid #DBE4F3; border-radius: 14px;
       padding: 1.2rem; min-height: 150px; margin-bottom: 1rem; color: #0F172A;}
.card h4 {margin: 0 0 .4rem; color: #0B2A6F;}
.footer {text-align: center; color: #64748B; margin-top: 2.5rem; font-size: .9rem;}
</style>
<div class="hero"><h1>🎫 HelpDesk AI</h1>
<p>Customer Support Ticket Categoriser. Send every ticket to the right team.</p></div>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return train_model()


model = get_model()
train = pd.read_csv("data/tickets.csv")


def cards(items):
    for col, (title, body) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="card"><h4>{title}</h4>{body}</div>', unsafe_allow_html=True)


def predict_table(texts):
    results = [categorise(model, t) for t in texts]
    return pd.DataFrame({"text": list(texts),
                         "predicted": [r[0] for r in results],
                         "reason": [r[1] for r in results]})


home, single, bulk, results_tab, about = st.tabs(
    ["🏠 Home", "✉️ Categorise", "📂 Bulk Upload", "📊 Results & Data", "👥 About"])

with home:
    cards([("💳 Billing", "Payments, refunds, invoices and charges."),
           ("🛠️ Technical", "Crashes, errors, bugs and slow loading."),
           ("🔐 Account", "Login, password, OTP and profile issues.")])
    st.subheader("How it works")
    cards([("1. Type", "Enter the customer's message."),
           ("2. Analyse", "TF-IDF turns the words into numbers."),
           ("3. Predict", "Naive Bayes scores each team."),
           ("4. Route", "Unclear or mixed tickets go to a person.")])

with single:
    text = st.text_area("Customer ticket", placeholder="My payment was deducted twice", height=130)
    if st.button("Categorise", type="primary"):
        if not text.strip():
            st.warning("Please type a ticket first.")
        else:
            team, reason, scores = categorise(model, text)
            left, right = st.columns([1, 1])
            with left:
                if team == HUMAN:
                    st.warning(f"**{team}**: {reason}")
                else:
                    st.success(f"Send to **{team} team**. {reason}")
            with right:
                for name, score in sorted(scores.items(), key=lambda s: -s[1]):
                    st.progress(float(score), text=f"{name}: {score:.0%}")

with bulk:
    st.write("Upload a CSV file with a column named **text**.")
    file = st.file_uploader("Tickets CSV", type="csv")
    if file:
        try:
            tickets = pd.read_csv(file)["text"].dropna().astype(str)
        except (KeyError, ValueError):
            st.error("Could not read the file. Check that it is a CSV with a 'text' column.")
        else:
            if tickets.empty:
                st.warning("The file has no tickets.")
            else:
                out = predict_table(tickets)
                st.bar_chart(out["predicted"].value_counts())
                st.dataframe(out, hide_index=True)
                st.download_button("Download results", out.to_csv(index=False),
                                   "categorised_tickets.csv", "text/csv")

with results_tab:
    test = pd.read_csv("data/test_tickets.csv")
    test["predicted"] = [categorise(model, t)[0] for t in test["text"]]
    test["correct"] = test["expected"] == test["predicted"]
    a, b, c = st.columns(3)
    a.metric("Training tickets", len(train))
    b.metric("Teams", train["team"].nunique())
    c.metric("Test tickets correct", f"{test['correct'].sum()} / {len(test)}")
    st.subheader("Five new test tickets")
    st.dataframe(test, hide_index=True)
    st.subheader("Training tickets per team")
    st.bar_chart(train["team"].value_counts())
    with st.expander("Labelled training data"):
        st.dataframe(train, hide_index=True)

with about:
    st.subheader("Team 06")
    cards([("Subanthana", "Project Lead & Model Developer"),
           ("Anusreeya", "Data Collection & Cleaning"),
           ("Shreka", "Data Analysis & Visualisation")])
    cards([("Nikhil Antony", "Researcher"), ("Mohith", "Researcher"),
           ("Noor Mohammed", "Researcher")])
    st.info("Human review rule: a ticket goes to a person if it mentions two or more teams' "
            "keywords, has no known words, or the top probability is below 50%.")

st.markdown('<div class="footer">HelpDesk AI · Team 06 · Built with Python, scikit-learn '
            'and Streamlit</div>', unsafe_allow_html=True)
