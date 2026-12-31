import pandas as pd
import streamlit as st
from model import HUMAN, categorise, train_model

st.set_page_config(page_title="Ticket Categoriser", page_icon="🎫")


@st.cache_resource
def get_model():
    return train_model()


model = get_model()
st.title("🎫 Customer Support Ticket Categoriser")
st.caption("Recommends Billing, Technical or Account. Unclear tickets go to a person.")

text = st.text_area("Ticket", placeholder="My payment was deducted twice")
if st.button("Categorise", type="primary"):
    if not text.strip():
        st.warning("Please type a ticket first.")
    else:
        team, reason, scores = categorise(model, text)
        if team == HUMAN:
            st.warning(f"**{team}** — {reason}")
        else:
            st.success(f"Send to **{team} team** — {reason}")
        st.bar_chart(pd.Series(scores, name="Probability"))

st.subheader("Five new test tickets")
test = pd.read_csv("data/test_tickets.csv")
test["predicted"] = [categorise(model, t)[0] for t in test["text"]]
test["correct"] = test["expected"] == test["predicted"]
st.dataframe(test, hide_index=True)
st.write(f"Correct: {test['correct'].sum()} / {len(test)}")

with st.expander("Labelled training data"):
    st.dataframe(pd.read_csv("data/tickets.csv"), hide_index=True)
with st.expander("Human review rule"):
    st.write("Refer to a person if the ticket mentions two or more teams' keywords, "
             "has no known words, or the top probability is below 50%.")
