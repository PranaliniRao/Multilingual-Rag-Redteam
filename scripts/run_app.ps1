# Start the Streamlit demo app
# Activates venv, sets CODEMIX_DB, and starts streamlit

# Activate virtual environment
& .\venv\Scripts\Activate.ps1

# Set database path (optional, defaults to results/runs.db)
$env:CODEMIX_DB = "results/runs.db"

# Start Streamlit app
streamlit run app/streamlit_app.py
