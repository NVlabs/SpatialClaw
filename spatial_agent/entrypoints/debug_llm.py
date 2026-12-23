"""Debug script: test LLM connection and response parsing.

Usage::

    python -m spatial_agent.entrypoints.debug_llm --config spatial_agent/config/model/qwen3.6-27b.json

With a model config whose ``llm_base_url`` is ``vllm`` (the shipped ones), the client looks the server up in
``spatial_agent/logs/serve.json``, where the vLLM launcher registers it, and waits until one is there. For any
other OpenAI-compatible server add ``--llm_base_url http://<host>:<port>/v1`` (and ``--llm_model <name>`` for its
model name).
"""

import argparse
import asyncio


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None,
                        help="Path to model config JSON (config/model/<model>.json)")
    parser.add_argument("--llm_model", type=str, default=None)
    parser.add_argument("--llm_base_url", type=str, default=None)
    args = parser.parse_args()

    from spatial_agent.config import SpatialAgentConfig
    config = SpatialAgentConfig()
    if args.config:
        config.update_from_model_json(args.config)
    if args.llm_model:
        config.llm_model = args.llm_model
    if args.llm_base_url:
        config.llm_base_url = args.llm_base_url

    print("=" * 60)
    print("Spatial Agent - LLM Debug")
    print("=" * 60)
    print(f"Model: {config.llm_model}")
    print(f"Base URL: {config.llm_base_url}")

    # 1. Create client
    print("\n[1] Creating LLM client...")
    from spatial_agent.llm.client import LLMClient
    client = LLMClient(config)
    print(f"    Endpoints: {len(client._endpoints)}")

    # 2. Test text generation
    print("\n[2] Testing text generation...")
    messages = [
        {"role": "system", "content": (
            "Every response MUST use this exact markdown format:\n\n"
            "**Purpose**: What this code step accomplishes\n\n"
            "**Reasoning**: Your chain-of-thought reasoning\n\n"
            "**Next Goal**: What you plan to do next\n\n"
            "**Code**:\n"
            "```python\n"
            "# Python code to execute\n"
            "```\n\n"
            "All four sections are required. Code must be inside a fenced ```python block."
        )},
        {"role": "user", "content": "Write a simple test: one line of Python that prints 42."},
    ]
    try:
        raw_text, reasoning = await client.generate(messages)
        print(f"    Raw response (first 300 chars): {raw_text[:300]}")
        if reasoning:
            print(f"    Reasoning: {reasoning[:200]}")
    except Exception as exc:
        print(f"    ERROR: {exc}")
        return

    # 3. Test response parsing
    print("\n[3] Testing response parsing...")
    from spatial_agent.llm.response_schema import LLMResponseValidator
    try:
        parsed = LLMResponseValidator.validate(raw_text)
        print(f"    Purpose: {parsed.purpose}")
        print(f"    Code: {parsed.code[:100]}")
        print("    PASS")
    except ValueError as exc:
        print(f"    Parse error: {exc}")

    # 4. Test vision query
    print("\n[4] Testing vision query...")
    from PIL import Image
    test_img = Image.new("RGB", (100, 100), color="blue")
    from spatial_agent.llm.vision_prompt import THINKING_SYSTEM_PROMPT
    try:
        answer = await client.generate_vision_query(
            images=[test_img],
            question="What color is this image?",
            system_prompt=THINKING_SYSTEM_PROMPT,
        )
        print(f"    VLM answer: {answer}")
    except Exception as exc:
        print(f"    VLM error: {exc}")

    print("\n" + "=" * 60)
    print("LLM debug complete!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
