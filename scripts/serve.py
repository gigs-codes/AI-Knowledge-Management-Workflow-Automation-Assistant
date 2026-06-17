#!/usr/bin/env python
"""Launch the FastAPI assistant API.

Example:
    python scripts/serve.py --host 0.0.0.0 --port 8000
    # ChatGPT mode:
    AKMA_LLM_PROVIDER=openai OPENAI_API_KEY=sk-... python scripts/serve.py
"""

import argparse

import uvicorn


def main() -> None:
    p = argparse.ArgumentParser(description="Serve the assistant API")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    args = p.parse_args()
    uvicorn.run("akma.serving.api:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
