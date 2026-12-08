import pytest
from src.validate import validate_input
from flask import Flask

app = Flask(__name__)

@app.route('/secure-endpoint')
def secure_endpoint():
    """Test endpoint with security headers."""
    return "Secure endpoint", 200

@pytest.mark.parametrize("header,expected_value", [
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("X-XSS-Protection", "1; mode=block"),
    ("Content-Security-Policy", "default-src 'none'"),
    ("Strict-Transport-Security", "max-age=63072000; includeSubDomains"),
])
def test_security_headers(header, expected_value):
    response = app.test_client().get('/secure-endpoint')
    assert response.headers.get(header) == expected_value