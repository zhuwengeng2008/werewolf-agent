"""E06: reuse validated, static SDK prompt templates, never filled prompts.

The native SDK format method remains responsible for interpolation. Only the
exact SDK/LangChain implementation tested here is eligible. Unknown versions,
modified methods, non-project templates and unusual mappings take the original
SDK path. No histories, role variables or model replies enter a cache.
"""
import hashlib
import inspect
import os
from functools import lru_cache
from importlib.metadata import version
from string import Formatter

from agent_build_sdk.sdk.agent import format_prompt as _native_format
from villager import prompt as _villager
from wolf import prompt as _wolf
from witch import prompt as _witch
from seer import prompt as _seer

_STATIC_TEMPLATES = frozenset((
    _villager.DESC_PROMPT, _villager.VOTE_PROMPT,
    _wolf.DESC_PROMPT, _wolf.VOTE_PROMPT, _wolf.KILL_PROMPT,
    _witch.DESC_PROMPT, _seer.DESC_PROMPT, _seer.SKILL_PROMPT,
))
_STATIC_FIELDS = {template: frozenset(field for _, field, _, _ in Formatter().parse(template)
                                     if field is not None)
                  for template in _STATIC_TEMPLATES}


def _source_digest(fn):
    return hashlib.sha256(inspect.getsource(fn).encode('utf-8')).hexdigest()


@lru_cache(maxsize=1)
def _native_template_class():
    try:
        if (version('werewolf-agent-build-sdk') != '0.0.4'
                or version('langchain') != '0.0.291'
                or _source_digest(_native_format) != 'f67886c6602ff7cc5f1e7d69bb25ef5717a1492a8ced733d96ddfe4040e684f7'):
            return None
        cls = _native_format.__globals__['PromptTemplate']
        if (_source_digest(cls.format) != 'cabaede55343d72040f6e0281d3cf740113710f94c53096ba303661d2183054a'
                or _source_digest(cls._merge_partial_and_user_variables) != '52b46e86255ab4e1fcf57d73179041548ea937816a2f28cc7810c9eabf35fad4'):
            return None
        return cls
    except Exception:
        return None


@lru_cache(maxsize=16)
def _template(cls, template, keys):
    # Same arguments as the actual SDK. Do not weaken its placeholder checks.
    obj = cls(template=template, input_variables=list(keys))
    if (obj.template != template or obj.template_format != 'f-string'
            or obj.partial_variables or set(obj.input_variables) != set(keys)):
        return None
    return obj


def format_prompt(template, variables):
    if (os.getenv('WEREWOLF_E06_PROMPT_CACHE', 'on') != 'on'
            or type(template) is not str or template not in _STATIC_TEMPLATES
            or type(variables) is not dict
            or any(type(key) is not str for key in variables)
            or variables.keys() != _STATIC_FIELDS[template]):
        return _native_format(template, variables)
    cls = _native_template_class()
    if cls is None:
        return _native_format(template, variables)
    # Caching only constructor inputs (static template and variable names).
    # The native interpolation returns a new string and has no state writes.
    obj = _template(cls, template, tuple(variables))
    if obj is None:
        return _native_format(template, variables)
    return obj.format(**variables)
