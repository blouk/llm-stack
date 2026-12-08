def validate_input(data):
    """Validate user input to prevent injection attacks."""
    if not data:
        raise ValueError("Input cannot be empty")
    if "--" in data or ";" in data:
        raise ValueError("Potential SQL injection attempt")
    if "<script>" in data or "</script>" in data:
        raise ValueError("Potential XSS attempt")
    return data

def sanitize_input(data):
    """Sanitize input data to remove malicious patterns."""
    return data.replace("--", "").replace(";", "").replace("<script>", "").replace("</script>", "")