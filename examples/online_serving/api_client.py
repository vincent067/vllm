# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Example Python client for `vllm.entrypoints.api_server`

Start the demo server:
    python -m vllm.entrypoints.api_server --model <model_name>

NOTE: The API server is used only for demonstration and simple performance
benchmarks. It is not intended for production use.
For production use, we recommend `vllm serve` and the OpenAI client API.

Changelog:
    - Added error handling with user-friendly messages
    - Added retry logic with exponential backoff
    - Added configurable timeout and retry options
    - Improved JSON parsing error handling
"""

import argparse
import json
import time
from argparse import Namespace
from collections.abc import Iterable

import requests


def clear_line(n: int = 1) -> None:
    LINE_UP = "\033[1A"
    LINE_CLEAR = "\x1b[2K"
    for _ in range(n):
        print(LINE_UP, end=LINE_CLEAR, flush=True)


def post_http_request(
    prompt: str, api_url: str, n: int = 1, stream: bool = False, timeout: int = 300, max_retries: int = 3
) -> requests.Response:
    headers = {"User-Agent": "Test Client"}
    pload = {
        "prompt": prompt,
        "n": n,
        "temperature": 0.0,
        "max_tokens": 16,
        "stream": stream,
    }
    
    # Retry logic with exponential backoff
    for attempt in range(max_retries):
        try:
            response = requests.post(
                api_url, 
                headers=headers, 
                json=pload, 
                stream=stream,
                timeout=timeout
            )
            response.raise_for_status()
            return response
        except requests.exceptions.ConnectionError as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff: 1, 2, 4 seconds
                print(f"Connection error: {e}. Retrying in {wait_time}s... (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
            else:
                raise
        except requests.exceptions.Timeout as e:
            raise requests.exceptions.Timeout(
                f"Request timed out after {timeout}s. The server may be busy or unreachable."
            ) from e


def get_streaming_response(response: requests.Response) -> Iterable[list[str]]:
    for chunk in response.iter_lines(
        chunk_size=8192, decode_unicode=False, delimiter=b"\n"
    ):
        if chunk:
            try:
                data = json.loads(chunk.decode("utf-8"))
                output = data["text"]
                yield output
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Warning: Failed to parse chunk: {e}")
                continue


def get_response(response: requests.Response) -> list[str]:
    try:
        data = json.loads(response.content)
        output = data["text"]
        return output
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse response JSON: {e}") from e
    except KeyError as e:
        raise KeyError(f"Response missing expected 'text' field: {e}") from e


def parse_args():
    parser = argparse.ArgumentParser(
        description="vLLM API Client Example - Demonstrates basic interaction with vLLM API server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python api_client.py --prompt "Hello, how are you?"
    python api_client.py --host 192.168.1.100 --port 8080 --stream
    python api_client.py --n 3 --prompt "The capital of France is"
        """
    )
    parser.add_argument("--host", type=str, default="localhost",
                        help="Server hostname (default: localhost)")
    parser.add_argument("--port", type=int, default=8000,
                        help="Server port (default: 8000)")
    parser.add_argument("--n", type=int, default=1,
                        help="Number of output sequences to generate (default: 1)")
    parser.add_argument("--prompt", type=str, default="San Francisco is a",
                        help="Input prompt text (default: 'San Francisco is a')")
    parser.add_argument("--stream", action="store_true",
                        help="Enable streaming response")
    parser.add_argument("--timeout", type=int, default=300,
                        help="Request timeout in seconds (default: 300)")
    parser.add_argument("--max-retries", type=int, default=3,
                        help="Maximum number of retries on connection errors (default: 3)")
    return parser.parse_args()


def main(args: Namespace):
    prompt = args.prompt
    api_url = f"http://{args.host}:{args.port}/generate"
    n = args.n
    stream = args.stream
    timeout = args.timeout
    max_retries = args.max_retries

    print(f"Prompt: {prompt!r}")
    print(f"Server: {api_url}")
    print(f"Streaming: {stream}\n")

    try:
        response = post_http_request(prompt, api_url, n, stream, timeout, max_retries)

        if stream:
            num_printed_lines = 0
            for h in get_streaming_response(response):
                clear_line(num_printed_lines)
                num_printed_lines = 0
                for i, line in enumerate(h):
                    num_printed_lines += 1
                    print(f"Beam candidate {i}: {line!r}", flush=True)
        else:
            output = get_response(response)
            for i, line in enumerate(output):
                print(f"Beam candidate {i}: {line!r}", flush=True)
    except requests.exceptions.ConnectionError as e:
        print(f"Error: Failed to connect to server at {api_url}")
        print(f"Details: {e}")
        print("\nTroubleshooting tips:")
        print("  - Ensure the vLLM server is running")
        print(f"  - Check if the server is accessible at http://{args.host}:{args.port}")
        print("  - Verify firewall settings allow the connection")
    except requests.exceptions.Timeout as e:
        print(f"Error: {e}")
        print("\nTroubleshooting tips:")
        print("  - The server may be overloaded, try again later")
        print("  - Increase timeout with --timeout flag")
    except KeyboardInterrupt:
        print("\n\nRequest interrupted by user.")
    except Exception as e:
        print(f"Error: Unexpected error occurred: {e}")
        raise


if __name__ == "__main__":
    args = parse_args()
    main(args)