"""Exact SDK 0.0.4 one-prompt contract guard for optional isolated transport.

A custom role caller or unavailable source MUST keep the original path.
No monkeypatch of OpenAI or the installed SDK. No model calls at import.
"""
import hashlib
import inspect
import textwrap

_METHOD_SHA256 = "7157f99caa060af66bf54fd6110ed2dd9dfc4eb0cb0a8b2a3305201ac5539b12"

def matches_sdk_caller(caller):
    fn = getattr(caller, "__func__", None)
    if (fn is None or getattr(fn, "__module__", None) != "agent_build_sdk.sdk.role_agent"
            or getattr(fn, "__qualname__", None) != "BasicRoleAgent.llm_caller"):
        return False
    try:
        source = textwrap.dedent(inspect.getsource(fn)).strip().replace("\r\n", "\n")
        return hashlib.sha256(source.encode("utf-8")).hexdigest() == _METHOD_SHA256
    except (OSError, TypeError, UnicodeError):
        return False
