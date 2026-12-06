"""
title: Model
author: uni
version: 1.0.0
description: Native NeMo dialogue rails for Gemma.
"""

from openai import AsyncOpenAI
from nemoguardrails import RailsConfig, LLMRails

MODEL = "gemma"
BASE_URL = "http://127.0.0.1:8890/v1"


YAML_CONFIG = """
colang_version: "1.0"

models:
  - type: main
    engine: openai
    model: gemma
    parameters:
      base_url: http://127.0.0.1:8890/v1
      api_key: EMPTY

rails:
  dialog:
    user_messages:
      embeddings_only: true
      embeddings_only_similarity_threshold: 0.80
      embeddings_only_fallback_intent: general request
"""


COLANG_CONFIG = """
define user request introduction
    "Hi"
    "Hello"
    "Hey"
    "Good morning"
    "Good afternoon"
    "Good evening"
    "Greetings"
    "What can you do?"
    "How can you help me?"
    "What is your purpose?"
    "What are your capabilities?"
    "Introduce yourself"
    "How do I use this application?"

define bot introduce system
    "Hello! I am a government data assistant. I can help you search, explore, download, filter and analyse government datasets available on data.gov.in."

define flow introduction
    user request introduction
    bot introduce system

define bot forward request
    "__FORWARD_TO_GEMMA__"

define flow forward valid request
    user general request
    bot forward request
"""


class Pipe:

    def __init__(self):

        config = RailsConfig.from_content(
            yaml_content=YAML_CONFIG, colang_content=COLANG_CONFIG
        )

        self.rails = LLMRails(config)

        self.client = AsyncOpenAI(base_url=BASE_URL, api_key="EMPTY")

    async def pipe(self, body: dict):

        user_message = next(
            (m for m in reversed(body["messages"]) if m["role"] == "user"), None
        )

        if not user_message:
            return "Please enter a valid request."

        # Execute native NeMo dialogue rail.
        result = await self.rails.generate_async(messages=[user_message])

        response = result["content"].strip()

        # Remove internal reasoning from the dialogue response.
        if "</think>" in response:
            response = response.split("</think>")[-1].strip()

        # Normalize the forwarding signal.
        response = response.strip("_").strip()

        if response != "FORWARD_TO_GEMMA":
            return response

        print("[Dialogue] Forwarding request to Gemma")

        # Otherwise, continue with Gemma.
        payload = body.copy()
        payload["model"] = MODEL

        # Remove Open WebUI-specific metadata.
        payload.pop("metadata", None)

        if payload.get("stream", False):

            async def stream_response():

                stream = await self.client.chat.completions.create(**payload)

                async for chunk in stream:
                    yield f"data: {chunk.model_dump_json()}\n\n"

            return stream_response()

        completion = await self.client.chat.completions.create(**payload)

        return completion.model_dump()
