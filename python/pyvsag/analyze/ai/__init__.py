# Copyright 2024-present the vsag project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Opt-in AI analysis for ``pyvsag analyze``.

A standard-library client for OpenAI-compatible chat-completions endpoints,
configuration loading and the prompt/context builder.  Everything here is
one-shot: the report is prepared once, optionally confirmed by the user, and
sent once.
"""

from .client import AIError, build_endpoint, chat_completion, encode_body
from .config import (
    ENV_API_KEY,
    ENV_BASE_URL,
    ENV_MODEL,
    ENV_TIMEOUT,
    AIConfig,
    AIConfigError,
    config_path,
    load_config,
)
from .context import MAX_REQUEST_BYTES, build_messages, fit_messages

__all__ = [
    "AIConfig",
    "AIConfigError",
    "AIError",
    "ENV_API_KEY",
    "ENV_BASE_URL",
    "ENV_MODEL",
    "ENV_TIMEOUT",
    "MAX_REQUEST_BYTES",
    "build_endpoint",
    "build_messages",
    "build_request",
    "chat_completion",
    "config_path",
    "encode_body",
    "explain",
    "load_config",
]


def build_request(report, config=None, known_paths=()):
    """Return the dry-run description of the request that would be sent.

    The result is ``{"endpoint": url|None, "model": model|None, "messages": [...]}``.
    With ``config=None`` the configuration is loaded without requiring the
    endpoint and model so ``--ai-dry-run`` works without any configuration.
    Raises :class:`AIError` when the context cannot be shrunk below the size
    limit.
    """
    if config is None:
        config = load_config(require=False)
    messages = fit_messages(report, config.model, known_paths=known_paths)
    endpoint = build_endpoint(config.base_url) if config.base_url else None
    return {"endpoint": endpoint, "model": config.model, "messages": messages}


def explain(report, config=None, request=None, known_paths=()):
    """Ask the model to explain ``report``; return the ``Report.ai`` dict.

    ``request`` may be a value returned by :func:`build_request` so the exact
    messages shown in the confirmation prompt are the ones sent.  Raises
    :class:`AIError` on any failure and :class:`AIConfigError` when the
    configuration is incomplete.
    """
    if config is None:
        config = load_config(require=True)
    if not config.base_url or not config.model:
        raise AIConfigError(
            "AI configuration is incomplete: base_url and model are required"
        )
    if request is None:
        request = build_request(report, config, known_paths=known_paths)
    content, model = chat_completion(config, request["messages"])
    return {"status": "ok", "model": model, "content": content}
