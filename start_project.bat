@echo off

:: 1. Tworzenie środowiska
python -m venv venv
call venv\Scripts\activate

:: 2. Instalacja zależności
pip install -r requirements.txt
python -m spacy download pt_core_news_lg

:: 4. Uruchomienie Flask
python run.py
