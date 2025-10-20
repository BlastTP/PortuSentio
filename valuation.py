import spacy
from collections import defaultdict
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import statistics
from flask import Flask
from models import db, MyComment
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///database.db"
db.init_app(app)

pd.set_option("display.max_rows", None)
pd.set_option("display.max_colwidth", None)

# Ładowanie spacy dla języka portugalskiego
nlp = spacy.load("pt_core_news_lg")

# Pomocnicze dicty
ner_counts = defaultdict(int)
ner_counts_exact_2 = defaultdict(int)
total_counts = defaultdict(int)

# Średnie występowanie poszczególnych części mowy w dowolnym zdaniu
pos_percentage = {
    "NOUN": 0.1883,
    "PUNCT": 0.1378,
    "VERB": 0.1366,
    "ADP": 0.0964,
    "DET": 0.0890,
    "ADV": 0.0827,
    "ADJ": 0.0717,
    "CCONJ": 0.0388,
    "PRON": 0.0377,
    "PROPN": 0.0354,
    "AUX": 0.0344,
    "SCONJ": 0.0266,
    "NUM": 0.0118,
    "SPACE": 0.0096,
    "INTJ": 0.0007,
    "SYM": 0.0004,
    "X": 0.0003,
    "PART": 0.000005
}


# Funkcja gaussowska o wartości 1 dla argumentu 27 - średniej długości opinii ze zbioru uczącego
def gaussian(x, sigma):
    return np.exp(-((x - 27) ** 2) / (2 * sigma ** 2))


# Funkcja rysująca funkcję gaussowską
def plot_gaussian(x_min, x_max, sigma, num_points=400):
    x_values = np.linspace(x_min, x_max, num_points)
    y_values = gaussian(x_values, sigma)

    plt.plot(x_values, y_values, label=f'σ={sigma}')
    plt.axvline(27, color='r', linestyle='--', label='x=27')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.title('Funkcja Gaussowska')
    plt.legend()
    plt.grid()
    plt.show()


# Funkcja logistyczna dla długości opinii (dla x = 27 mamy y = 0.5)
def logistic_function(x):
    k = 0.068
    x0 = 27
    return 1 / (1 + np.exp(-k * (x - x0)))


# Funkcja rysująca funkcję logistyczną
def plot_logistic():
    x_values = np.linspace(0, 120, 500)
    y_values = logistic_function(x_values)

    plt.plot(x_values, y_values)
    plt.axvline(27, color='gray', linestyle='--', label='x=27')
    plt.axhline(0.5, color='gray', linestyle='--', label='y=0.5')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Funkcja logistyczna dla długości opinii')
    plt.legend()
    plt.show()


# Funkcja wyliczająca podobieństwo cosinusowe
def cosine_similarity2(vec1, vec2):
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0

    return np.dot(vec1, vec2) / (norm1 * norm2)


# Funkcja analizująca strukturę tekstu
def structure(text, nlp):
    pos_total = defaultdict(int)
    tokens_total = 0
    punctuation = 0
    if bool(re.search(r"[!?:]", text)):
        punctuation = 1

    doc = nlp(text)

    oov_tokens = sum(1 for token in doc if token.is_oov)

    if len(doc) > 0 and oov_tokens / len(doc) > 0.8:
        return 0.0, len(doc), doc, {}, punctuation

    for token in doc:
        tokens_total += 1
        pos_total[token.pos_] += 1

    pos_percentage_opinion = {}

    for pos, count in pos_total.items():
        percentage = round(count / tokens_total, 4)
        pos_percentage_opinion[pos] = percentage

    differences = {key: round(pos_percentage_opinion[key] - pos_percentage[key], 4)
                   for key in pos_percentage_opinion if key in pos_percentage}

    total_difference = sum(differences.values())

    score = round(1 - total_difference, 4)

    if len(doc) == 0:
        score = 0.0

    return score, tokens_total, doc, pos_total, punctuation


# Funkcja analizująca występowanie istotnych części mowy
def important_pos(pos_total, punctuation):
    categories_20 = ["ADJ", "ADV"]
    categories_10 = ["VERB", "NUM"]
    categories_7_5 = ["CCONJ", "SCONJ"]
    categories_5 = ["AUX", "PROPN"]
    score = 0
    for category in categories_20:
        count = pos_total.get(category, 0)
        if count > 0:
            score += 0.2

    if punctuation == 1:
        score += 0.15

    for category in categories_10:
        count = pos_total.get(category, 0)
        if count > 0:
            score += 0.1

    for category in categories_7_5:
        count = pos_total.get(category, 0)
        if count > 0:
            score += 0.075

    for category in categories_5:
        count = pos_total.get(category, 0)
        if count > 0:
            score += 0.05

    score = score * 5 / 4

    if score >= 1:
        return 1.0
    else:
        return round(score, 4)


# Funkcja porównująca tekst z obecnymi opiniami w bazie danych
def full_opinion_comparison(doc):
    with app.app_context():
        comments = MyComment.query.all()
        embeddings = [np.array(comment.embedding) for comment in comments]

        opinion_vector = nlp(doc).vector

        similarities = cosine_similarity([opinion_vector], embeddings)[0]

        score = float(np.mean(similarities)) * 6 / 4

        if score >= 1:
            return 1.0
        else:
            return round(score, 4)


# Funkcja analizująca temat tekstu
def topic(doc, nouns):
    sentence_nouns = {token.text for token in doc if token.pos_ == "NOUN"}

    if not sentence_nouns:
        return 0

    noun_similarities = {}

    for noun in sentence_nouns:
        noun_vector = nlp(noun).vector
        similarities = {word: cosine_similarity2(noun_vector, nlp(word).vector) for word in nouns}

        sorted_similarities = sorted(similarities.items(), key=lambda x: x[1], reverse=True)

        noun_similarities[noun] = sorted_similarities

    data_dict = dict(noun_similarities.items())
    max_values = {key: max(sublist, key=lambda x: x[1])[1] for key, sublist in data_dict.items()}

    if len(max_values) <= 3:
        score = round(statistics.mean(max_values.values()), 4)
    else:
        top_3_values = sorted(max_values.values(), reverse=True)[:3]
        score = round(statistics.mean(top_3_values), 4)

    if np.isnan(score):
        return 0.0

    return round(score, 4)


# Funkcja analizująca długość tekstu
def opinion_length(tokens_total, score_3):
    if tokens_total <= 8:
        score = 0.0
    elif tokens_total >= 100:
        score = 1.0
    else:
        score = round(logistic_function(tokens_total), 4)

    if score == 0 and score_3 > 0.7:
        return 0.7

    return round(score, 4)


# Funkcja dostosowująca wynik dla specyficznych przypadków. Parametry zostały dopasowane poprzez testy manualne.
def total_score_adjustment(score_1, score_2, score_3, score_4, score_5):
    total_score = round(score_1 + score_2 + score_3 + score_4 + score_5, 4)

    # sprawdzenie stosunku tematyki do struktury
    if score_4 < score_1:
        ratio = score_4 / score_1

        # opinia nie na temat i nie jest opinią
        if ratio < 0.45 and score_3 <= 0.6:
            return 0.0

        elif ratio < 0.45 and score_3 <= 0.6:
            return 0.5

        # opinia kompletnie nie na temat, ale jest bardzo krótką opinią
        elif ratio == 0 and score_3 > 0.6 and score_5 < 0.20:
            return 1.0

        # opinia kompletnie nie na temat, ale jest opinią
        elif ratio == 0 and score_3 > 0.6:
            return 1.5

        # opinia, która zdecydowanie jest opinią
        elif score_3 > 0.8:
            total_score = round(total_score - 0.5, 4)

        # opinia jest mniej więcej na temat i jest dłuższą opinią
        elif 0.45 <= ratio <= 0.6 and score_3 > 0.6 and score_5 > 0.4:
            total_score = round(total_score * (ratio * 1.5), 4)

        # opinia jest mniej więcej na temat i jest krótszą opinią
        elif 0.45 <= ratio <= 0.6 and score_3 <= 0.6:
            total_score = round(total_score * (ratio * 1.35), 4)

        # pozostałe przypadki
        else:
            total_score = round(total_score * ratio - 0.002, 4)

    # ogólne warunki
    # opinia jest za krótka przy dobrych pozostałych parametrach
    if score_4 > score_1 and score_5 <= 0.4:
        total_score = round(total_score / 2, 4)

    if score_1 < 0.4 and score_5 <= 0.4:
        total_score = round(total_score / 2, 4)

    elif score_2 <= 0.1:
        return 0.0

    return total_score


# Funkcja wartościująca opinię
def valuate_opinion(text, nlp, nouns):
    score_1, tokens_total, doc, pos_total, punctuation = structure(text, nlp)
    score_2 = important_pos(pos_total, punctuation)
    score_3 = full_opinion_comparison(doc)
    score_4 = topic(doc, nouns)
    score_5 = opinion_length(tokens_total, score_3)
    total_score = total_score_adjustment(score_1, score_2, score_3, score_4, score_5)

    return round(total_score)


def valuate_opinion_for_custom_product(text, nlp):
    score_1, tokens_total, doc, pos_total, punctuation = structure(text, nlp)
    score_2 = important_pos(pos_total, punctuation)
    score_3 = full_opinion_comparison(doc)
    score_4 = opinion_length(tokens_total, score_3)

    total_score = round((score_1 + score_2 + score_3 + score_4), 4)
    # Liniowa transformacja z zakresu 0-4 do 0-5
    total_score = total_score * 5 / 4

    return round(total_score)


# Funkcja wartościująca opinię dla testów
def valuate_opinion_testing(text, nlp, nouns):
    score_1, tokens_total, doc, pos_total, punctuation = structure(text, nlp)
    score_2 = important_pos(pos_total, punctuation)
    score_3 = full_opinion_comparison(doc)
    score_4 = topic(doc, nouns)
    score_5 = opinion_length(tokens_total, score_3)
    total_score = total_score_adjustment(score_1, score_2, score_3, score_4, score_5)

    if total_score <= 0.25:
        return 0
    elif total_score >= 4.75:
        return 5
    else:
        value = round(total_score * 2) / 2
        return value
