@echo off
REM Launcher for X-CAD Threat Colorization Streamlit Demo
cd /d "%~dp0colorization_Final"
echo Starting Streamlit demo...
echo.
echo Open http://localhost:8501 in your browser
echo.
streamlit run streamlit_app.py --server.headless true --server.port 8501
pause