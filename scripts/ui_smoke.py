"""
UI smoke test using Playwright with Chromium.
Opens each page of the running app and fails if any element contains "Error rendering" or stException.

REQUIRES: playwright installation
    pip install playwright
    playwright install chromium

USAGE:
    python scripts/ui_smoke.py

If Playwright cannot be installed, this script will fail with a clear message.
"""

import sys
import subprocess

def check_playwright():
    """Check if playwright is installed."""
    try:
        import playwright
        return True
    except ImportError:
        print("ERROR: Playwright is not installed.")
        print("To install: pip install playwright && playwright install chromium")
        return False

def run_ui_smoke():
    """Run UI smoke test with Playwright."""
    if not check_playwright():
        sys.exit(1)
    
    from playwright.sync_api import sync_playwright
    
    # App URL (assumes running on localhost:8501)
    app_url = "http://localhost:8501"
    
    pages = [
        ("Guided Tour", f"{app_url}/guided-tour"),
        ("Overview", f"{app_url}/overview"),
        ("Results", f"{app_url}/results"),
        ("Question Explorer", f"{app_url}/question-explorer"),
        ("Try a Question", f"{app_url}/try-question"),
        ("Dataset", f"{app_url}/dataset"),
    ]
    
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        
        errors_found = []
        
        for page_name, page_url in pages:
            print(f"Checking {page_name} at {page_url}...")
            try:
                page.goto(page_url, timeout=30000)
                page.wait_for_load_state("networkidle", timeout=30000)
                
                # Check for error text
                content = page.content()
                if "Error rendering" in content:
                    errors_found.append(f"{page_name}: Found 'Error rendering' in page content")
                if "stException" in content:
                    errors_found.append(f"{page_name}: Found 'stException' in page content")
                
                # Check for Vega-Lite errors
                if "Unable to determine data type" in content:
                    errors_found.append(f"{page_name}: Found Vega-Lite data type error")
                
                print(f"  ✓ {page_name} checked")
            except Exception as e:
                errors_found.append(f"{page_name}: Exception during check: {e}")
                print(f"  ✗ {page_name} failed: {e}")
        
        browser.close()
        
        if errors_found:
            print("\nERRORS FOUND:")
            for error in errors_found:
                print(f"  - {error}")
            sys.exit(1)
        else:
            print("\n✓ All pages passed UI smoke test")
            sys.exit(0)

if __name__ == "__main__":
    run_ui_smoke()
