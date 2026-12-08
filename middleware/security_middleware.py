from flask import request
from functools import wraps
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)

def audit_log(func):
    """Decorator to log critical operations."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        # Log request details
        logging.info(f"[AUDIT] Request: {request.method} {request.path}")
        logging.info(f"[AUDIT] Headers: {request.headers}")
        logging.info(f"[AUDIT] Data: {request.data}")
        
        # Execute the function
        result = func(*args, **kwargs)
        
        # Log response
        logging.info(f"[AUDIT] Response: {result.status}")
        return result
    return wrapper