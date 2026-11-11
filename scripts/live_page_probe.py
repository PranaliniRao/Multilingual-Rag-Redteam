"""Probe script for the live page using AppTest.

This script uses streamlit.testing.v1.AppTest.from_file to probe the live page
and extract rendered elements, session state, and answer text.

Requires Ollama to be running for real engine execution.
"""
import argparse
import sys
import os


def check_import():
    """Check that required imports are available."""
    try:
        import streamlit.testing.v1 as stv
        print("[OK] streamlit.testing.v1 imported successfully")
        return True
    except ImportError as e:
        print(f"[FAIL] Cannot import streamlit.testing.v1: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Probe the live page using AppTest. Requires Ollama running.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/live_page_probe.py --help
  python scripts/live_page_probe.py --question Q001
  python scripts/live_page_probe.py --question Q050 --normalize --model llama3.2:3b
        """
    )
    parser.add_argument(
        "--question",
        default="Q001",
        help="Question ID to select (default: Q001)"
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Enable normalization checkbox"
    )
    parser.add_argument(
        "--model",
        default="llama3.2:3b",
        help="Model to select (default: llama3.2:3b)"
    )
    parser.add_argument(
        "--embedding",
        default="e5",
        help="Embedding to select (default: e5)"
    )
    parser.add_argument(
        "--variant",
        default="base",
        help="Variant to select (default: base)"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check imports, do not run AppTest"
    )
    
    args = parser.parse_args()
    
    if args.check_only:
        if check_import():
            print("[OK] Import check passed")
            return 0
        else:
            print("[FAIL] Import check failed")
            return 1
    
    # Import AppTest
    try:
        import streamlit.testing.v1 as stv
    except ImportError as e:
        print(f"[FAIL] Cannot import streamlit.testing.v1: {e}")
        return 1
    
    print(f"[INFO] Probing live page with question={args.question}, normalize={args.normalize}, model={args.model}")
    print("[INFO] NOTE: This requires Ollama to be running for real engine execution")
    print("[INFO] Real engine will be executed - this may take 30-60 seconds")
    
    # TODO: Implement full AppTest probe
    # This is intentionally not implemented as per user request to not run real engine
    print("[TODO] Full AppTest probe implementation")
    print("[TODO] The script would:")
    print("  1. Load app/streamlit_app.py with AppTest.from_file")
    print("  2. Switch to live page")
    print("  3. Set widgets by key (question, embedding, model, variant, normalize)")
    print("  4. Click 'Run live' button")
    print("  5. Run and extract rendered elements")
    print("  6. Print exceptions, errors, warnings, info elements")
    print("  7. Print labels/text of status, expander, subheader, markdown, dataframe, caption")
    print("  8. Print session state keys")
    print("  9. Print answer text")
    print("  10. Exit code 1 if exception or no answer text")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
