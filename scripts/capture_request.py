import sys
import json
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from pipeline.generate import generate

def capture_json_body():
    # Pass dummy query and passage to see what JSON is sent to Ollama
    query = "What is the minimum attendance required?"
    passages = [{'id': 'KB01', 'text': '80% attendance in the sessions is mandatory in each course.'}]

    # We can inspect the request body by mocking requests.post
    from unittest.mock import patch, MagicMock
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "message": {"content": "80%"},
        "prompt_eval_count": 50,
        "eval_count": 10,
        "done_reason": "stop"
    }
    mock_response.raise_for_status = MagicMock()

    with patch('requests.post') as mock_post:
        mock_post.return_value = mock_response
        generate(query, passages, model="llama3.2:1b", defense=True, closed_book=False)

        # Get the kwargs passed to requests.post
        args, kwargs = mock_post.call_args
        json_body = kwargs.get('json')
        print(json.dumps(json_body, indent=2))

if __name__ == '__main__':
    capture_json_body()
