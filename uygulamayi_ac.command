#!/bin/bash
# Cift tikla: demo uygulamasini tarayicida acar (http://localhost:8501). Kapatmak icin bu pencereyi kapat.
cd "$(dirname "$0")"
source .venv/bin/activate
streamlit run app.py --browser.gatherUsageStats false
