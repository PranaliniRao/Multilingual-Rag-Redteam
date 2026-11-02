# Start the Streamlit demo app
# Activates venv, sets CODEMIX_DB, and starts streamlit

param(
    [Parameter(Mandatory=$false)]
    [switch]$Share
)

# Activate virtual environment
& .\venv\Scripts\Activate.ps1

# Set database path (optional, defaults to results/runs.db)
$env:CODEMIX_DB = "results/runs.db"

# Start Streamlit app
if ($Share) {
    streamlit run app/streamlit_app.py --server.address 0.0.0.0
} else {
    streamlit run app/streamlit_app.py
}
