"""Static code checks to catch undefined names and other genuine issues."""
import subprocess
import pytest


def test_pyflakes_no_undefined_names():
    """Run pyflakes on app/ to catch undefined names (F821)."""
    result = subprocess.run(
        ["./venv/Scripts/python.exe", "-m", "pyflakes", "app"],
        capture_output=True,
        text=True,
        cwd="."
    )
    
    # Filter for undefined name errors (F821) only
    undefined_errors = [line for line in result.stdout.split('\n') if 'undefined name' in line]
    
    if undefined_errors:
        print("Undefined name errors found:")
        for line in undefined_errors:
            print(f"  {line}")
    
    assert not undefined_errors, f"Undefined name errors found: {undefined_errors}"
