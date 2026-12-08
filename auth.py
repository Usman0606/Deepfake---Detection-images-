import hashlib
import secrets
import sqlite3
from pathlib import Path

import requests
from streamlit.errors import StreamlitSecretNotFoundError

DB_PATH = Path("data/auth.db")


def _get_secret(name):
    import streamlit as st

    try:
        return st.secrets.get(name)
    except StreamlitSecretNotFoundError:
        return None


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE,
            phone TEXT UNIQUE,
            password_hash TEXT,
            provider TEXT,
            display_name TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    return connection


def _hash(password):
    return hashlib.sha256((password + secrets.SystemRandom().getrandbits(128).__str__()).encode()).hexdigest()


def _pbkdf2(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000).hex()


def create_password_hash(password):
    salt = secrets.token_hex(16)
    return f"pbkdf2_sha256$100000${salt}${_pbkdf2(password, salt)}"


def verify_password(password, stored):
    try:
        algorithm, rounds, salt, digest = stored.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), int(rounds)).hex()
        return secrets.compare_digest(candidate, digest)
    except (AttributeError, ValueError):
        return False


def signup(email, phone, password, display_name=""):
    email = email.strip().lower()
    phone = phone.strip()
    if not email and not phone:
        return False, "Enter an email or phone number."
    if len(password) < 8:
        return False, "Password must be at least 8 characters."
    with _connect() as connection:
        try:
            connection.execute(
                "INSERT INTO users(email, phone, password_hash, provider, display_name) VALUES (?, ?, ?, 'local', ?)",
                (email or None, phone or None, create_password_hash(password), display_name or email or phone),
            )
            return True, "Account created. You can now sign in."
        except sqlite3.IntegrityError:
            return False, "That email or phone number is already registered."


def login(identifier, password):
    identifier = identifier.strip().lower()
    with _connect() as connection:
        row = connection.execute(
            "SELECT id, email, phone, password_hash, display_name FROM users WHERE lower(email)=? OR phone=?",
            (identifier, identifier),
        ).fetchone()
    if not row or not verify_password(password, row[3]):
        return None
    return {"id": row[0], "email": row[1], "phone": row[2], "display_name": row[4]}


def oauth_authorize_url(provider, redirect_uri):
    import streamlit as st

    state = secrets.token_urlsafe(24)
    st.session_state["oauth_state"] = state
    if provider == "google":
        client_id = _get_secret("GOOGLE_CLIENT_ID")
        if not client_id:
            return None
        return ("https://accounts.google.com/o/oauth2/v2/auth?" + requests.compat.urlencode({
            "client_id": client_id, "redirect_uri": redirect_uri,
            "response_type": "code", "scope": "openid email profile", "state": state,
            "prompt": "select_account"
        }))
    if provider == "github":
        client_id = _get_secret("GITHUB_CLIENT_ID")
        if not client_id:
            return None
        return ("https://github.com/login/oauth/authorize?" + requests.compat.urlencode({
            "client_id": client_id, "redirect_uri": redirect_uri,
            "scope": "read:user user:email", "state": state
        }))
    if provider == "facebook":
        client_id = _get_secret("FACEBOOK_CLIENT_ID")
        if not client_id:
            return None
        return ("https://www.facebook.com/v20.0/dialog/oauth?" + requests.compat.urlencode({
            "client_id": client_id, "redirect_uri": redirect_uri,
            "scope": "email", "response_type": "code", "state": state
        }))
    return None


def exchange_oauth_code(provider, code, redirect_uri):
    if provider == "google":
        client_id = _get_secret("GOOGLE_CLIENT_ID")
        client_secret = _get_secret("GOOGLE_CLIENT_SECRET")
        if not client_id or not client_secret:
            return None
        response = requests.post("https://oauth2.googleapis.com/token", data={
            "code": code, "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri, "grant_type": "authorization_code"
        }, timeout=15)
        token = response.json().get("access_token")
        if not token:
            return None
        profile = requests.get("https://openidconnect.googleapis.com/v1/userinfo", headers={"Authorization": f"Bearer {token}"}, timeout=15).json()
        return {"email": profile.get("email"), "display_name": profile.get("name") or profile.get("email")}
    if provider == "github":
        client_id = _get_secret("GITHUB_CLIENT_ID")
        client_secret = _get_secret("GITHUB_CLIENT_SECRET")
        if not client_id or not client_secret:
            return None
        response = requests.post("https://github.com/login/oauth/access_token", data={
            "code": code, "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri
        }, headers={"Accept": "application/json"}, timeout=15)
        token = response.json().get("access_token")
        if not token:
            return None
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
        profile = requests.get("https://api.github.com/user", headers=headers, timeout=15).json()
        emails = requests.get("https://api.github.com/user/emails", headers=headers, timeout=15).json()
        email = next((item["email"] for item in emails if item.get("primary") and item.get("verified")), None)
        return {"email": email, "display_name": profile.get("name") or profile.get("login")}
    if provider == "facebook":
        client_id = _get_secret("FACEBOOK_CLIENT_ID")
        client_secret = _get_secret("FACEBOOK_CLIENT_SECRET")
        if not client_id or not client_secret:
            return None
        response = requests.get("https://graph.facebook.com/v20.0/oauth/access_token", params={
            "code": code, "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri
        }, timeout=15)
        token = response.json().get("access_token")
        if not token:
            return None
        profile = requests.get("https://graph.facebook.com/me", params={
            "fields": "name,email", "access_token": token
        }, timeout=15).json()
        return {"email": profile.get("email"), "display_name": profile.get("name")}
    return None
