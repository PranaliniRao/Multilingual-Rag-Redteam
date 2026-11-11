"""Static check for icon= arguments in Streamlit calls.

Parse app/**/*.py with ast and fail if any call has icon= with a string literal
that is neither a single emoji nor matches ^:material/[a-z0-9_]+:$.
"""
import ast
import os
import re
from pathlib import Path


def check_icon_args_in_file(filepath):
    """Check a single Python file for invalid icon= arguments."""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []  # Skip files with syntax errors
    
    invalid_icons = []
    
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            # Check if this is a st.something call
            if isinstance(node.func, ast.Attribute):
                # Check keyword arguments
                for keyword in node.keywords:
                    if keyword.arg == 'icon':
                        if isinstance(keyword.value, ast.Constant):
                            icon_value = keyword.value.value
                            if isinstance(icon_value, str):
                                # Check if it's a single emoji
                                if len(icon_value) == 1:
                                    continue  # Single emoji is valid
                                # Check if it matches :material/...: pattern
                                if re.match(r'^:material/[a-z0-9_]+:$', icon_value):
                                    continue  # Material icon is valid
                                # Otherwise, it's invalid
                                invalid_icons.append((filepath, node.lineno, icon_value))
    
    return invalid_icons


def test_static_icons():
    """Test that all icon= arguments in app/ are valid."""
    app_dir = Path(__file__).parent.parent / "app"
    
    invalid = []
    for py_file in app_dir.rglob("*.py"):
        invalid.extend(check_icon_args_in_file(py_file))
    
    if invalid:
        print("Invalid icon= arguments found:")
        for filepath, lineno, icon in invalid:
            print(f"  {filepath}:{lineno}: icon=\"{icon}\"")
        assert False, f"Found {len(invalid)} invalid icon= arguments"
