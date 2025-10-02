@echo off
echo 🎵 Music Genre Classification UI
echo ================================
echo.
echo Installing dependencies...
pip install -r requirements.txt
echo.
echo Launching Streamlit UI...
streamlit run app.py
pause
