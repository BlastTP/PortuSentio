#!/bin/bash

# 1. Tworzenie środowiska
python3 -m venv venv
source venv/bin/activate

# 2. Instalacja zależności
pip install -r requirements.txt
python -m spacy download pt_core_news_lg

# 4. Uruchomienie Flask
python run.py
