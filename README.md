### 1. Wymagania

Do uruchomienia projektu należy użyć Pythona 3.9, 3.10 lub 3.11.

### 2. Tworzenie środowiska

Linux/macOS:

    python3 -m venv venv  
    source venv/bin/activate

Windows:

    python -m venv venv  
    venv\Scripts\activate

### 3. Instalacja zależności

    pip install -r requirements.txt  
    python -m spacy download pt_core_news_lg

### 4. (Opcjonalnie) Trenowanie modelu

    python sentiment.py

### 5. Uruchomienie aplikacji

    python run.py

Aplikacja uruchomi się na http://127.0.0.1:5000

### 6. (Opcjonalnie) Automatyczne uruchomienie całego projektu

Możesz uruchomić skrypt komendą:

    ./start_project.sh      # dla Linux/macOS
    .\start_project.bat     # dla Windows

Skrypt:

- aktywuje środowisko,

- instaluje zależności,

- uruchamia aplikację Flask.

### 7. Testowanie
Testy znajdują się w folderze tests/. Użyj: 

    pytest -v

do wygenerowania raportu: 

    pytest -v -p no:warnings > ./tests/report_tests.txt