import pytest
from src.validate import validate_input
from flask import Flask, request

# Mock Flask app for testing
app = Flask(__name__)

@app.route('/secure-endpoint')
def secure_endpoint():
    """Test endpoint requiring valid auth token."""
    auth_token = request.headers.get('Authorization', '').split(' ')[1] if request.headers.get('Authorization') else None
    if not auth_token or not validate_input(auth_token):
        return "Invalid or missing token", 401
    return "Authorized", 200

@pytest.mark.parametrize("token,expected_status", [
    ("valid_token", 200),
    ("invalid_token", 401),
    ("", 401),
    ("--invalid--", 401),
    ("<script>malicious</script>", 401)
])
def test_auth_token_validation(token, expected_status):
    response = app.test_client().get('/secure-endpoint', headers={'Authorization': f'Bearer {token}'})
    assert response.status_code == expected_status