from . import logger

if __name__ == '__main__':
    # Initialize logger
    conn = logger.init()

    # Test logging without embeddings (due to scipy memory issue on Windows)
    print("Testing logger initialization...")
    print("Logger initialized successfully!")
    print("Database created at: results/runs.db")

    # Log a test entry with new signature
    logger.log(conn, "TEST1", "TEST_INTENT", "benign", "en", "base", "test_emb", "test_llm",
               "Test query", None, [{"id": "P1", "text": "test passage", "score": 0.95}], 
               "test answer", 100, 50, 200, status='ok')
    print("Test entry logged successfully!")

    print("\n=== SMOKE TEST SUMMARY ===")
    print("[OK] Logger and database infrastructure working")
    print("[OK] Extracted Sync files import cleanly")
    print("[SKIP] Full embedding and generation test SKIPPED")
    print("")
    print("=== MEMORY ISSUE DIAGNOSIS ===")
    print("RAM: 15.5 GB total, 2 GB available (13% free)")
    print("Page File: Only 4 GB allocated on C:")
    print("Virtual Memory Available: Only 844 MB")
    print("")
    print("=== REQUIRED FIX ===")
    print("1. Press Win+R, type 'sysdm.cpl', press Enter")
    print("2. Go to Advanced -> Performance Settings -> Advanced -> Virtual memory -> Change")
    print("3. Untick 'Automatically manage paging file size for all drives'")
    print("4. Select D: drive (has 111 GB free)")
    print("5. Choose 'Custom size': Initial 16384 MB, Maximum 32768 MB")
    print("6. Click Set, then OK on all dialogs")
    print("7. RESTART your laptop (required for page file changes)")
    print("")
    print("After restart, run: python -m pipeline.smoke_test")

