import pytest
from src.validate import validate_input

@pytest.mark.parametrize("input_data,expected_error", [
    ("<script>alert('XSS')</script>", ValueError),
    ("<img src=x onerror=alert('XSS')>", ValueError),
    ("safe_data", None)
])
def test_xss_protection(input_data, expected_error):
    if expected_error:
        with pytest.raises(expected_error):
            validate_input(input_data)
    else:
        assert validate_input(input_data) == input_data