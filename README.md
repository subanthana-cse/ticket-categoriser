# Customer Support Ticket Categoriser (Team 06)
TF-IDF + Multinomial Naive Bayes + Streamlit.

**Live app:** https://ticket-categoriser-2hqwds6dbrzrvsvcegrurn.streamlit.app/

## Run in VS Code (Windows terminal)
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py
Mac/Linux activate: source venv/bin/activate

## Push to GitHub
Create an empty repo named ticket-categoriser on github.com, then:
    git init
    git add .
    git commit -m "Ticket categoriser"
    git branch -M main
    git remote add origin https://github.com/subanthana-cse/ticket-categoriser.git
    git push -u origin main

## Deploy
share.streamlit.io > sign in with GitHub > Create app > pick repo, branch main, file app.py > Deploy.

## Human review rule
Mixed keywords (2+ teams), no known words, or top probability below 50%.
The training data is a small made-up sample.
