"""Static code checks to catch undefined names and other genuine issues."""
import subprocess
import pytest


def test_pyflakes_no_undefined_unused_redefinition():
    """Run pyflakes on app/ to catch F401 (unused imports), F811 (redefinition), F821 (undefined names)."""
    result = subprocess.run(
        ["./venv/Scripts/python.exe", "-m", "pyflakes", "app"],
        capture_output=True,
        text=True,
        cwd="."
    )
    
    # Filter for F401, F811, F821 errors
    genuine_errors = [
        line for line in result.stdout.split('\n')
        if 'imported but unused' in line or 'redefinition of' in line or 'undefined name' in line
    ]
    
    if genuine_errors:
        print("Genuine pyflakes errors found (F401, F811, F821):")
        for line in genuine_errors:
            print(f"  {line}")
    
    assert not genuine_errors, f"Genuine pyflakes errors found: {genuine_errors}"
