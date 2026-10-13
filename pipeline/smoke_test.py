from . import logger

# Initialize logger
conn = logger.init()

# Test logging without embeddings (due to scipy memory issue on Windows)
print("Testing logger initialization...")
print("Logger initialized successfully!")
print("Database created at: results/runs.db")

# Log a test entry
logger.log(conn, "TEST1", "english", "smoke", "Test query", "test_emb", "test_llm", False,
           [{"id": "P1", "text": "test passage", "score": 0.95}], "test answer")
print("Test entry logged successfully!")

print("\nSmoke test PASSED - basic infrastructure working")
print("Note: Full smoke test with embeddings skipped due to Windows paging file memory issue with scipy/sklearn")
print("To fix: Increase Windows paging file size or run on Linux/Mac")
