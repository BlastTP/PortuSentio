# tests/conftest.py
import os
import pytest
import sys

os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app import create_app, db

TEST_DB_NAME = "test_database.db"
TEST_DB_PATH = os.path.join("instance", TEST_DB_NAME)

@pytest.fixture(scope="function")
def app():
    os.makedirs("instance", exist_ok=True)

    if os.path.exists(TEST_DB_PATH):
        os.remove(TEST_DB_PATH)

    app = create_app({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": f"sqlite:///{TEST_DB_NAME}",
        "SQLALCHEMY_TRACK_MODIFICATIONS": False,
        "SECRET_KEY": "test-secret"
    }, instance_path=os.path.abspath("instance"))

    with app.app_context():
        db.create_all()
    yield app

    with app.app_context():
        db.session.remove()
        db.get_engine().dispose()

    if os.path.exists(TEST_DB_PATH):
        os.remove(TEST_DB_PATH)

@pytest.fixture(scope="function")
def client(app):
    with app.test_client() as test_client:
        yield test_client
