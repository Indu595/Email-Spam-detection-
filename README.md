# Message Guard

A Streamlit app for classifying SMS messages as spam or ham.

## Setup

Place the SMS dataset at `data/spam.csv`. It must contain the original columns `v1` (label: `spam` or `ham`) and `v2` (message text).

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit opens the app in your browser. Paste a message and select **Check message**.

The app trains and caches the TF-IDF and Linear SVC model from `data/spam.csv`. The CSV must contain the original columns `v1` (label: `spam` or `ham`) and `v2` (message text).

## Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository, including `data/spam.csv`.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub and select **Create app**.
3. Choose the repository and branch, set the app file path to `app.py`, then deploy.

Keep the dataset in the repository so the app can train its model during startup. Do not commit private or sensitive message data.
