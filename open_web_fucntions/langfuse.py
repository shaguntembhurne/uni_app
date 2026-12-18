"""
title: Langfuse
author: uni
version: 2.0.0
license: MIT
description: One Langfuse trace per message. The guardrails filter and the model pipe add their steps to it.
"""

import logging
from typing import Optional
import time
from langfuse import Langfuse, propagate_attributes
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)


class Filter:
    class Valves(BaseModel):
        # Must be lower than the guardrails filter (0).
        priority: int = Field(default=-10)

        public_key: str = Field(
            default="", description="Langfuse public key (pk-lf-...)"
        )

        secret_key: str = Field(
            default="", description="Langfuse secret key (sk-lf-...)"
        )

        host: str = Field(
            default="https://cloud.langfuse.com",
            description="Langfuse URL",
        )

    def __init__(self):
        self.valves = self.Valves()
        self.langfuse = None
        self.langfuse_settings = None

    def get_langfuse(self) -> Optional[Langfuse]:
        settings = (
            self.valves.public_key,
            self.valves.secret_key,
            self.valves.host,
        )

        if not (self.valves.public_key and self.valves.secret_key):
            return None

        if settings != self.langfuse_settings:
            self.langfuse = Langfuse(
                public_key=self.valves.public_key,
                secret_key=self.valves.secret_key,
                base_url=self.valves.host,
            )
            self.langfuse_settings = settings

        return self.langfuse

    async def inlet(
        self,
        body: dict,
        __user__: Optional[dict] = None,
        __metadata__: Optional[dict] = None,
        __model__: Optional[dict] = None,
    ) -> dict:

        root = None

        try:
            langfuse = self.get_langfuse()

            if langfuse is None or __metadata__ is None:
                return body

            user = __user__ or {}
            model = __model__ or {}

            chat_id = __metadata__.get("chat_id") or None
            message_id = __metadata__.get("message_id") or None

            question = next(
                (
                    m.get("content")
                    for m in reversed(body.get("messages", []))
                    if m.get("role") == "user"
                ),
                None,
            )

            # Trace attributes shared across observations.
            attributes = {
                "trace_name": "Open WebUI chat",
                "user_id": user.get("email"),
                "session_id": chat_id,
                "tags": ["open-webui"],
                "metadata": {
                    "user_name": user.get("name"),
                    "user_role": user.get("role"),
                    "model_name": model.get("name"),
                },
            }

            # One trace per message; the chat is the session.
            with langfuse.start_as_current_observation(
                trace_context={"trace_id": Langfuse.create_trace_id(seed=message_id)},
                name="chat-turn",
                as_type="span",
                input=question,
                end_on_exit=False,
            ) as root:

                with propagate_attributes(**attributes):
                    pass

            # Create child observations with shared trace attributes.
            def start_child(parent, **kwargs):
                with parent.start_as_current_observation(
                    end_on_exit=False,
                    **kwargs,
                ) as child:

                    with propagate_attributes(**attributes):
                        pass

                return child

            __metadata__["lf"] = {
                "root": root,
                "attributes": attributes,
                "start_observation": start_child,
                "model": model.get("info", {}).get("base_model_id")
                or body.get("model"),
                "request_started": time.monotonic(),
            }

        except Exception:
            log.exception("Langfuse: could not start the trace")

            if root is not None:
                root.end()

        return body

    async def outlet(
        self,
        body: dict,
        __metadata__: Optional[dict] = None,
    ) -> dict:

        state = (__metadata__ or {}).pop("lf", None)

        if state is None:
            return body

        root = state["root"]

        try:
            started = state.get("request_started")

            if started is not None:
                root.score_trace(
                    name="latency_request_total_sec",
                    value=round(time.monotonic() - started, 3),
                    data_type="NUMERIC",
                )

            reply = body["messages"][-1]

            self.log_tools(state, reply.get("output") or [])

            # Fallback if the pipe did not record the model call.
            if not state.get("pipe_traced"):

                usage = reply.get("usage") or {}

                input_tokens = usage.get(
                    "input_tokens",
                    usage.get("prompt_tokens"),
                )

                output_tokens = usage.get(
                    "output_tokens",
                    usage.get("completion_tokens"),
                )

                details = None

                if input_tokens is not None and output_tokens is not None:
                    details = {
                        "input": input_tokens,
                        "output": output_tokens,
                    }

                state["start_observation"](
                    root,
                    name="chat-reply",
                    as_type="generation",
                    model=state.get("model"),
                    input=body["messages"][:-1],
                    output=reply.get("content"),
                    usage_details=details,
                ).end()

            # In SDK v5, trace output comes from the root observation.
            root.update(output=reply.get("content"))

        except Exception:
            log.exception("Langfuse: could not record the reply")

        finally:
            root.end()

        return body

    def log_tools(self, state, items: list) -> None:
        """Record MCP tool calls and their results from the reply."""

        root = state["root"]

        results = {
            i.get("call_id"): i.get("output")
            for i in items
            if i.get("type") == "function_call_output"
        }

        for item in items:

            if item.get("type") != "function_call":
                continue

            state["start_observation"](
                root,
                name=f"tool: {item.get('name')}",
                as_type="tool",
                input=item.get("arguments"),
                output=results.get(item.get("call_id")),
            ).end()
