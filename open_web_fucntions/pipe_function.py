"""
title: Model
author: uni
version: 1.3.0
description: Native NeMo dialogue rails for Gemma.
"""

import logging
import time
from openai import AsyncOpenAI
from nemoguardrails import RailsConfig, LLMRails

MODEL = "gemma"
BASE_URL = "http://host.containers.internal:8890/v1"

log = logging.getLogger(__name__)


YAML_CONFIG = """
colang_version: "1.0"

models:
  - type: main
    engine: openai
    model: gemma
    parameters:
      base_url: http://host.containers.internal:8890/v1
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


def trace(function):
    """Run a Langfuse step without ever breaking the chat."""

    try:
        return function()
    except Exception:
        log.exception("[Langfuse] Could not record from the pipe")
        return None


def fail_trace(state, generation, error):
    """Close the trace on failure, since outlet may not run."""

    if generation:
        generation.update(level="ERROR", status_message=str(error))
        generation.end()
    if state:
        state["root"].update(level="ERROR", status_message=str(error))
        state["root"].end()


class Pipe:

    def __init__(self):

        config = RailsConfig.from_content(
            yaml_content=YAML_CONFIG, colang_content=COLANG_CONFIG
        )

        self.rails = LLMRails(config)

        self.client = AsyncOpenAI(base_url=BASE_URL, api_key="EMPTY")

    async def pipe(
        self,
        body: dict,
        __metadata__: dict = None,
        __task__=None,
        __tools__=None,
    ):

        user_message = next(
            (m for m in reversed(body["messages"]) if m["role"] == "user"), None
        )

        if not user_message:
            return "Please enter a valid request."

        # changes for langfuse latency widget ____
        # Execute native NeMo dialogue rail.
        dialog_started = time.monotonic()

        result = await self.rails.generate_async(messages=[user_message])

        dialog_latency = time.monotonic() - dialog_started

        response = result["content"].strip()

        # Remove internal reasoning from the dialogue response.
        if "</think>" in response:
            response = response.split("</think>")[-1].strip()

        # Normalize the forwarding signal.
        response = response.strip("_").strip()

        state = (__metadata__ or {}).get("lf")
        forwarded = response == "FORWARD_TO_GEMMA"

        if state:
            route = "forwarded_to_gemma" if forwarded else "answered_by_dialog_rail"
            state["pipe_traced"] = True

            trace(
                lambda: state["root"]
                .start_observation(
                    name="rail: dialog",
                    as_type="guardrail",
                    input=user_message.get("content"),
                    output=route,
                )
                .end()
            )

            trace(
                lambda: state["root"].score_trace(
                    name="dialog_route",
                    value=route,
                    data_type="CATEGORICAL",
                )
            )

            # Dialogue guardrail latency in seconds.
            trace(
                lambda: state["root"].score_trace(
                    name="latency_dialog_sec",
                    value=round(dialog_latency, 3),
                    data_type="NUMERIC",
                )
            )

        if not forwarded:
            return response

        print("[Dialogue] Forwarding request to Gemma")

        # Otherwise, continue with Gemma.
        payload = body.copy()
        payload["model"] = MODEL

        # Remove Open WebUI-specific metadata.
        payload.pop("metadata", None)
        log.warning(
            "[Tool Debug] Task=%s | Selected=%s | Resolved=%s | Sent=%s",
            __task__,
            (__metadata__ or {}).get("tool_ids"),
            list((__tools__ or {}).keys()),
            [t.get("function", {}).get("name") for t in (payload.get("tools") or [])],
        )

        generation = None
        if state:
            generation = trace(
                lambda: state["start_observation"](
                    state["root"],
                    name="gemma",
                    as_type="generation",
                    model=MODEL,
                    input=payload["messages"],
                    metadata={"tools": payload.get("tools")},
                )
            )

        if payload.get("stream", False):

            async def stream_response():

                text, tool_calls, usage = [], [], None
                gemma_started = time.monotonic()

                try:
                    stream = await self.client.chat.completions.create(**payload)

                    async for chunk in stream:
                        if chunk.usage:
                            usage = chunk.usage
                        if chunk.choices:
                            delta = chunk.choices[0].delta
                            if delta.content:
                                text.append(delta.content)
                            if delta.tool_calls:
                                tool_calls.extend(
                                    c.model_dump() for c in delta.tool_calls
                                )
                        yield f"data: {chunk.model_dump_json()}\n\n"

                except Exception as e:
                    trace(lambda: fail_trace(state, generation, e))
                    raise

                # Record Gemma latency in seconds.
                if state:
                    trace(
                        lambda: state["root"].score_trace(
                            name="latency_gemma_sec",
                            value=round(time.monotonic() - gemma_started, 3),
                            data_type="NUMERIC",
                        )
                    )

                if generation:
                    trace(
                        lambda: self.finish(
                            generation, "".join(text), tool_calls, usage
                        )
                    )

            return stream_response()

        gemma_started = time.monotonic()

        try:
            completion = await self.client.chat.completions.create(**payload)
        except Exception as e:
            trace(lambda: fail_trace(state, generation, e))
            raise

        # Record non-streaming Gemma latency.
        if state:
            trace(
                lambda: state["root"].score_trace(
                    name="latency_gemma_sec",
                    value=round(time.monotonic() - gemma_started, 3),
                    data_type="NUMERIC",
                )
            )

        if generation:
            message = completion.choices[0].message
            calls = [c.model_dump() for c in message.tool_calls or []]
            trace(
                lambda: self.finish(
                    generation, message.content, calls, completion.usage
                )
            )

        return completion.model_dump()

    def finish(self, generation, text, tool_calls, usage):

        details = None
        if usage:
            details = {"input": usage.prompt_tokens, "output": usage.completion_tokens}

        output = {"content": text, "tool_calls": tool_calls} if tool_calls else text
        generation.update(output=output, usage_details=details)
        generation.end()
