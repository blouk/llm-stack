import pytest
from src.validate import validate_input

@pytest.mark.parametrize("input_data,expected_error", [
    ("user' --", ValueError),
    ("user""admin", ValueError),
    ("user; DROP TABLE users;", ValueError),
    ("safe_data", None)
])
def test_sql_injection_protection(input_data, expected_error):
    if expected_error:
        with pytest.raises(expected_error):
            validate_input(input_data)
    else:
        assert validate_input(input_data) == input_data