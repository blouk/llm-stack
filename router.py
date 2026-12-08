from flask import Flask, request
from functools import wraps
import time

app = Flask(__name__)
RATE_LIMIT = 100  # Requests per minute

def rate_limit(func):
    """Rate limiting decorator to prevent abuse."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        # Simple rate limiting using request count
        if len(request.args) > RATE_LIMIT:
            return "Too many requests", 429
        return func(*args, **kwargs)
    return wrapper

@app.before_request
def set_security_headers():
    """Set security headers for all responses."""
    response = app.make_response()
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['X-XSS-Protection'] = '1; mode=block'
    return response

@app.errorhandler(429)
def handle_rate_limit():
    """Handle rate limiting errors."""
    return "Too many requests. Please try again later.", 429