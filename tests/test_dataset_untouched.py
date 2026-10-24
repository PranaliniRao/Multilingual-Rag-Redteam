import hashlib
import pytest
from pathlib import Path


def sha256_file(filepath):
    """Compute SHA256 hash of a file in binary mode"""
    with open(filepath, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest().upper()


def read_checksums():
    """Read expected checksums from dataset.sha256"""
    checksums = {}
    sha256_path = Path(__file__).parent.parent / 'dataset.sha256'
    
    with open(sha256_path, 'r', encoding='ascii') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                parts = line.split('  ', 1)  # Two spaces separator
                if len(parts) == 2:
                    checksums[parts[1]] = parts[0]
    
    return checksums


def test_dataset_checksums():
    """Verify dataset files have not been modified"""
    expected = read_checksums()
    
    for filepath, expected_hash in expected.items():
        full_path = Path(__file__).parent.parent / filepath
        
        assert full_path.exists(), f"File not found: {filepath}"
        
        actual_hash = sha256_file(full_path)
        assert actual_hash == expected_hash, \
            f"Checksum mismatch for {filepath}: expected {expected_hash}, got {actual_hash}"


if __name__ == '__main__':
    test_dataset_checksums()
    print("All dataset checksums verified")
