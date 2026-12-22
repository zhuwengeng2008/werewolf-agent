"""
WerewolfPku Agent - 支持身份牌识别 + 狼人杀
部署到 ModelScope 创空间

身份牌识别协议:
  - card_noise_add: 收到自己的身份牌图片，加噪后返回 cardImage
  - card_noise_recognize: 收到别人的加噪牌，识别角色返回 recognizedRole
  - card_noise_result: 收到识别结果（perceive，无需响应）

狼人杀协议: 委托给 SDK 的 WerewolfAgent 处理
"""

import base64
import io
import os
import logging
import time
import asyncio
import json
import hashlib
import threading
from contextvars import ContextVar, copy_context
from pathlib import Path
from itertools import count
from concurrent.futures import Future
from types import SimpleNamespace
import round_guard as r4
from shared_strategy import SharedStrategy
from iflow_transport import IFlowTransport
from sdk_deadline_contract import matches_sdk_caller
from role_cards import CardTemplates, DEFAULT_NOISE_LIMIT, ROLE_NAMES, add_card_noise, pixel_mse

import numpy as np
import joblib
from PIL import Image
from fastapi import FastAPI
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel
from typing import Optional
import uvicorn

from agent_build_sdk.model.roles import ROLE_VILLAGER, ROLE_WOLF, ROLE_SEER, ROLE_WITCH
from agent_build_sdk.sdk.werewolf_agent import WerewolfAgent
from agent_build_sdk.model.werewolf_model import AgentReq

from seer.seer_agent import SeerAgent
from villager.villager_agent import VillagerAgent
from witch.witch_agent import WitchAgent
from wolf.wolf_agent import WolfAgent
from vote_utils import parse_vote_choices, filter_vote_choices, extract_vote_target
from speech_utils import complete_speech
from public_reply_guard import public_reply_rejection
import re

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("pku_agent")

_REQUEST_ID = ContextVar("werewolf_request_id", default=None)
_REQUEST_IDS = count(1)


class _RequestLogFilter(logging.Filter):
    def filter(self, record):
        request_id = _REQUEST_ID.get()
        if request_id is not None:
            record.msg = f"[req={request_id}] {record.msg}"
        return True


logger.addFilter(_RequestLogFilter())
logging.getLogger("agent.builder").addFilter(_RequestLogFilter())


def _log_request_in(kind, request):
    message = (request.message or "").encode("utf-8")
    logger.info("[%s-IN] role=%r status=%r round=%s message_bytes=%d message_sha256=%s",
                kind, request.role, request.status, request.round, len(message),
                hashlib.sha256(message).hexdigest()[:16])


def _action_route(route):
    meta = _CURRENT_INTERACTION.get()
    if meta is not None:
        meta["route"] = route


# Evidence support is additive, independent of the proven minimal JSON protocol.
# Set WEREWOLF_SHARED_INTEL=0 for an immediate behaviour rollback.
_SHARED_ENABLED = os.getenv("WEREWOLF_SHARED_INTEL", "1").strip().lower() not in {"0", "false", "off"}
try:
    _SHARED_CHARS = max(1200, min(4800, int(os.getenv("WEREWOLF_SHARED_INTEL_CHARS", "2700"))))
except (ValueError, TypeError):
    _SHARED_CHARS = 2700
_SHARED_STORE = SharedStrategy()
_CORE_VOTE_SHADOW = None
_CORE_SHADOW_ENABLED = os.getenv("WEREWOLF_CORE_SHADOW", "off").strip().lower() == "shadow"
_RELATION_SHADOW_ENABLED = os.getenv("WEREWOLF_RELATION_SHADOW", "off").strip().lower() == "shadow"
if _SHARED_ENABLED and (_CORE_SHADOW_ENABLED or _RELATION_SHADOW_ENABLED):
    try:
        from core_vote_shadow import VoteShadow
        from starlette.background import BackgroundTask
        _CORE_VOTE_SHADOW = VoteShadow(
            _SHARED_STORE, logger, value_enabled=os.getenv("WEREWOLF_CORE_SHADOW_VALUE") == "1",
            core_enabled=_CORE_SHADOW_ENABLED, relations_enabled=_RELATION_SHADOW_ENABLED)
    except Exception as exc:
        logger.warning("[CORE-VOTE-STARTUP-SKIP] reason=%s", type(exc).__name__)
_IFLOW_TRANSPORT = IFlowTransport()
_CURRENT_INTERACTION = ContextVar("werewolf_shared_request", default=None)
_MODEL_CALL_DEADLINE = ContextVar("werewolf_model_call_deadline", default=None)
# Bayesian inference is experimental. "shadow" computes without altering prompts.
_BAYES_MODE = os.getenv("WEREWOLF_BAYES_MODE", "off").strip().lower()
if _BAYES_MODE not in {"off", "shadow", "on"}:
    _BAYES_MODE = "off"
logger.warning("[SHARED-INTEL-CONFIG] enabled=%s max_chars=%s bayes_mode=%s",
               _SHARED_ENABLED, _SHARED_CHARS, _BAYES_MODE)
# Fully independent of Bayes. Default OFF preserves tomorrow's baseline.
# SHADOW performs only local analysis/logging; ON is a separate later experiment.
_CSP_MODE = os.getenv("WEREWOLF_CSP_MODE", "off").strip().lower()
if _CSP_MODE not in {"off", "shadow", "on"}:
    _CSP_MODE = "off"
logger.warning("[CSP-CONFIG] mode=%s (bayes=%s)", _CSP_MODE, _BAYES_MODE)

# The synchronous SDK may keep retrying after an action's deadline.
def _env_seconds(name, default, low, high):
    try:
        return min(high, max(low, float(os.getenv(name, str(default)))))
    except (TypeError, ValueError):
        return float(default)


_WOLF_LLM_TIMEOUT_S = _env_seconds("WOLF_LLM_TIMEOUT_S", 28.0, 8.0, 36.0)
_WOLF_ACTION_TIMEOUT_S = max(
    _env_seconds("WOLF_ACTION_TIMEOUT_S", 40.0, 20.0, 48.0),
    _WOLF_LLM_TIMEOUT_S + 6.0,
)
# Admission counts live vendor workers (including expired requests), not
# current games or HTTP waiters. Never replace these semaphores on /init.
# Python cannot kill a synchronous SDK socket call in another thread.
_MODEL_PROCESS_LIMIT = 4
_MODEL_ROLE_LIMIT = 2
_MODEL_PROCESS_SLOTS = threading.BoundedSemaphore(_MODEL_PROCESS_LIMIT)
_WOLF_LLM_SLOTS = threading.BoundedSemaphore(_MODEL_ROLE_LIMIT)
_WITCH_DISCUSS_TIMEOUT_S = _env_seconds("WITCH_DISCUSS_TIMEOUT_S", 12.0, 2.0, 30.0)
_VILLAGER_VOTE_TIMEOUT_S = _env_seconds("VILLAGER_VOTE_TIMEOUT_S", 12.0, 2.0, 28.0)
# Villager speech and vote deliberately share the same role admission limit.
_VILLAGER_VOTE_SLOTS = threading.BoundedSemaphore(_MODEL_ROLE_LIMIT)
_WITCH_DISCUSS_SLOTS = threading.BoundedSemaphore(_MODEL_ROLE_LIMIT)
_SEER_LLM_SLOTS = threading.BoundedSemaphore(_MODEL_ROLE_LIMIT)
_WOLF_FLIGHT_LOCK = threading.Lock()
_WOLF_FLIGHTS = {}      # (game, action) -> (Future, monotonic deadline)
_WOLF_OUTCOMES = {}     # (game, action) -> one canonical response
_WOLF_GAME_EPOCH = 0
_WOLF_PERCEIVE_REV = 0
logger.warning("[WOLF-DEADLINE-CONFIG] llm_s=%.1f action_s=%.1f max_inflight=%d",
               _WOLF_LLM_TIMEOUT_S, _WOLF_ACTION_TIMEOUT_S, 2)


def _discuss_timeout(role):
    if role == "villager":
        return _env_seconds("VILLAGER_DISCUSS_TIMEOUT_S", 28.0, 8.0, 40.0)
    return _env_seconds("SEER_DISCUSS_TIMEOUT_S", 35.0, 10.0, 45.0)


def _speech_model_budget(role):
    # Leave one second for local validation/serialization before the outer
    # HTTP deadline. This is a wait budget, not a remote socket cancellation.
    return _discuss_timeout(role) - 1.0


logger.warning("[MODEL-ADMISSION-CONFIG] process_limit=%d role_limit=%d",
               _MODEL_PROCESS_LIMIT, _MODEL_ROLE_LIMIT)


def _bounded_llm(call, prompt, args, kwargs, *, slots, seconds, label):
    """Admit only bounded live workers; discard expired answers."""
    meta = _CURRENT_INTERACTION.get()
    if not slots.acquire(blocking=False):
        if meta is not None:
            meta["model"] = "capacity"
        logger.warning("[%s-CAPACITY-FALLBACK] scope=role limit=%d", label, _MODEL_ROLE_LIMIT)
        return None
    if not _MODEL_PROCESS_SLOTS.acquire(blocking=False):
        slots.release()
        if meta is not None:
            meta["model"] = "capacity"
        logger.warning("[%s-CAPACITY-FALLBACK] scope=process limit=%d", label, _MODEL_PROCESS_LIMIT)
        return None
    complete = threading.Event()
    result = {}
    context = copy_context()
    deadline = time.monotonic() + seconds
    admission = threading.Lock()
    wait_abandoned = False

    def worker():
        # The caller's timeout and the worker's admission are serialized.
        # Event.wait may time out before the coarse monotonic clock crosses
        # the deadline (e.g. Windows). Never admit an abandoned wait.
        # Once admitted, a live call is NOT cancelled or released early.
        worker_started = time.monotonic()
        try:
            with admission:
                worker_started = time.monotonic()
                if wait_abandoned or worker_started >= deadline:
                    result["dispatch_skipped"] = True
                    return
            def invoke():
                token = _MODEL_CALL_DEADLINE.set(deadline)
                try:
                    return call(prompt, *args, **kwargs)
                finally:
                    _MODEL_CALL_DEADLINE.reset(token)
            result["answer"] = context.run(invoke)
        except Exception as exc:
            result["error"] = exc
        finally:
            result["completed_at"] = time.monotonic()
            slots.release()
            _MODEL_PROCESS_SLOTS.release()
            complete.set()
            # Preserve the original diagnostic for actual clock overruns;
            # also record discard at a same-tick/early waiter timeout.
            with admission:
                abandoned = wait_abandoned
            if (result["completed_at"] > deadline or abandoned
                    or result.get("dispatch_skipped")):
                reason = ("completed_after_deadline" if result["completed_at"] > deadline
                          else "discarded_at_wait_or_dispatch_deadline")
                context.run(logger.warning,
                            "[%s-LATE-DISCARDED] %s worker_ms=%.1f overrun_ms=%.1f dispatch_skipped=%s",
                            label, reason, (result["completed_at"] - worker_started) * 1000,
                            max(0.0, result["completed_at"] - deadline) * 1000,
                            bool(result.get("dispatch_skipped")))

    try:
        threading.Thread(target=worker, name=label.lower(), daemon=True).start()
    except RuntimeError:
        slots.release()
        _MODEL_PROCESS_SLOTS.release()
        raise
    if (not complete.wait(max(0.0, deadline - time.monotonic()))
            or result.get("completed_at", float("inf")) > deadline
            or result.get("dispatch_skipped")):
        with admission:
            wait_abandoned = True
        if meta is not None:
            meta["model"] = "timeout"
        logger.warning("[%s-TIMEOUT] budget_s=%.1f; model result discarded", label, seconds)
        return None
    if "error" in result:
        if meta is not None:
            meta["model"] = "error"
        logger.warning("[%s-ERROR-FALLBACK] reason=%s", label, type(result["error"]).__name__)
        return None
    return result.get("answer")


# ==================== 请求/响应模型 ====================


class PerceiveRequest(BaseModel):
    status: str
    name: Optional[str] = None
    message: Optional[str] = None
    round: Optional[int] = None
    role: Optional[str] = None
    word: Optional[str] = None
    # 身份牌识别字段
    card_image: Optional[str] = None
    noise_limit: Optional[float] = None
    card_role: Optional[str] = None


class InteractRequest(BaseModel):
    status: str
    name: Optional[str] = None
    message: Optional[str] = None
    round: Optional[int] = None
    role: Optional[str] = None
    # 身份牌识别字段
    card_image: Optional[str] = None
    noise_limit: Optional[float] = None
    card_role: Optional[str] = None


def _wire_reply(
    status: str,
    success: bool,
    result=None,
    err_msg=None,
    skill_target_player=None,
    card_image=None,
    recognized_role=None,
):
    """诊断版：显式构造 HTTP JSON，省略 None 字段，并记录确切响应摘要。

    注意：日志只证明本服务准备发送了哪些字节，不能证明游戏平台已接受它。
    """
    payload = {"success": bool(success)}
    fields = (
        ("result", result),
        ("errMsg", err_msg),
        ("skillTargetPlayer", skill_target_player),
        ("cardImage", card_image),
        ("recognizedRole", recognized_role),
    )
    for key, value in fields:
        if value is not None:
            payload[key] = value if isinstance(value, (str, bool, int, float)) else str(value)

    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    meta = _CURRENT_INTERACTION.get()
    if meta and success and status in ("vote", "discuss"):
        try:
            _audit_plan(meta, status, result)
        except Exception as exc:
            logger.warning("[R4-AUDIT-SKIP] type=%s", type(exc).__name__)
    target = str(result) if status in ("skill", "vote") and re.fullmatch(r"(?:[救毒]?[1-6]号|不使用)", str(result)) else None
    logger.warning(
        "[WIRE-OUT] status=%s success=%s keys=%s bytes=%d sha256=%s target=%r route=%s model=%s probes=%d elapsed_ms=%.1f",
        status, payload["success"], list(payload.keys()), len(body), hashlib.sha256(body).hexdigest()[:16],
        target, meta["route"] if meta else "unscoped", meta["model"] if meta else "not_called",
        meta["probes"] if meta else 0, (time.perf_counter() - meta["started"]) * 1000 if meta else 0,
    )
    return Response(content=body, media_type="application/json")


# ==================== 身份牌识别 - 图像处理 ====================


def _load_card_templates():
    path = Path(__file__).with_name("card_templates.npz")
    try:
        model = CardTemplates.load(path)
        logger.info("[CARD-TEMPLATES] ready roles=%d", len(model.templates))
        return model
    except Exception as exc:
        logger.warning("[CARD-TEMPLATES] unavailable reason=%s", type(exc).__name__)
        return None


_card_templates = _load_card_templates()


def add_noise_to_image(image_base64: str, noise_limit: float, *, retry=False) -> str:
    try:
        with Image.open(io.BytesIO(base64.b64decode(image_base64))) as image:
            original = np.array(image.convert("RGB"))
        output, policy = add_card_noise(
            original, noise_limit, retry, _card_templates, np.random.default_rng()
        )
        logger.info(
            "[CARD-NOISE] policy=%s mse=%.4f limit=%s",
            policy, pixel_mse(original, output), noise_limit,
        )
        if output is original:
            return image_base64
        with io.BytesIO() as buffer:
            Image.fromarray(output).save(buffer, format="PNG")
            return base64.b64encode(buffer.getvalue()).decode("utf-8")
    except Exception as exc:
        logger.warning("[CARD-NOISE] fallback=original reason=%s", type(exc).__name__)
        return image_base64


def _load_classifier():
    """加载训练好的 sklearn 分类器（懒加载，全局单例）"""
    model_path = os.path.join(os.path.dirname(__file__), "card_classifier.pkl")
    if not os.path.exists(model_path):
        logger.error(f"[分类器] 模型不存在: {model_path}")
        return None
    try:
        model_data = joblib.load(model_path)
        logger.info(f"[分类器] 模型加载成功: {os.path.basename(model_path)}")
        return model_data
    except Exception as e:
        logger.error(f"[分类器] 模型加载失败: {e}")
        return None


# 启动时加载模型（全局单例）
_classifier_data = _load_classifier()


def recognize_role(image_base64: str) -> str:
    """Match known templates; use the deployed SVM on unfamiliar artwork."""
    try:
        with Image.open(io.BytesIO(base64.b64decode(image_base64))) as image:
            if _card_templates is not None:
                matched = _card_templates.classify(np.array(image.convert("RGB")))
                if matched is not None:
                    logger.info("[CARD-RECOGNIZE] source=template role=%s", matched)
                    return ROLE_NAMES[matched]
            if _classifier_data is None:
                raise RuntimeError("No legacy classifier available")
            size = _classifier_data["resize_dim"]
            image = image.convert("L").resize((size, size), Image.BILINEAR)
            features = np.array(image, dtype=np.float64).reshape(1, -1) / 255.0
        prediction = _classifier_data["classifier"].predict(features)
        role = _classifier_data["label_encoder"].inverse_transform(prediction)[0]
        logger.info("[CARD-RECOGNIZE] source=legacy role=%s", role)
        return role
    except Exception as exc:
        from random import choice
        logger.warning("[CARD-RECOGNIZE] source=random reason=%s", type(exc).__name__)
        return choice(tuple(ROLE_NAMES.values()))


# ==================== Agent 实例 ====================

model_name = os.getenv("MODEL_NAME", "")
agent = WerewolfAgent("spy", model_name=model_name)
agent.register_role_agent(ROLE_VILLAGER, VillagerAgent(model_name=model_name))
agent.register_role_agent(ROLE_WOLF, WolfAgent(model_name=model_name))
agent.register_role_agent(ROLE_SEER, SeerAgent(model_name=model_name))
agent.register_role_agent(ROLE_WITCH, WitchAgent(model_name=model_name))

# 调试探针：不改变模型输出，只记录四个角色的模型调用过程。
# 注意：不要记录完整 prompt 或 API_KEY。
logger.warning(
    "[CONFIG] model=%r api_key_present=%s base_url_present=%s",
    model_name, bool(os.getenv("API_KEY")), bool(os.getenv("BASE_URL"))
)

# Once per process, report only dependency versions, never configuration values.
def _log_runtime_versions():
    import platform
    from importlib.metadata import version
    versions = {}
    for name in ("werewolf-agent-build-sdk", "openai", "httpx"):
        try:
            value = version(name)
            versions[name] = value if re.fullmatch(r"[A-Za-z0-9.!+_-]{1,80}", value) else "unknown"
        except Exception:
            versions[name] = "unknown"
    logger.info("[RUNTIME-VERSIONS] %s", json.dumps(
        dict(python=platform.python_version(), **versions), sort_keys=True))


_log_runtime_versions()


_SDK_DEADLINE_CONTRACT_ROLES = set()


def _install_llm_probe(role_obj, role_label):
    original_call = role_obj.llm_caller
    sdk_contract = matches_sdk_caller(original_call)
    if sdk_contract:
        _SDK_DEADLINE_CONTRACT_ROLES.add(str(role_label).lower())
    if _IFLOW_TRANSPORT._sdk_deadline_mode == "on":
        logger.info("[SDK-DEADLINE-CONTRACT] role=%s matched=%s", role_label, sdk_contract)

    def traced_call(prompt, *args, **kwargs):
        prep_started = time.perf_counter()
        base_chars = len(prompt) if type(prompt) is str else -1
        meta = _CURRENT_INTERACTION.get()
        wolf_epoch = meta.get("wolf_epoch") if meta is not None else None
        if wolf_epoch is not None and wolf_epoch != _WOLF_GAME_EPOCH:
            return None
        # ContextVar isolates concurrent/late role requests, including calls
        # run via asyncio.to_thread and Starlette's thread pool. Original role
        # instructions remain last, so HTTP/skill output formats are unchanged.
        public_wolf_writer = str(role_label).lower() == "wolf" and meta is not None and meta.get("status") == "discuss"
        if _SHARED_ENABLED and isinstance(prompt, str) and not public_wolf_writer:
            if meta is not None and meta["role"] == str(role_label).lower():
                try:
                    # The seer role's existing validator also accepts a host
                    # message with an explicit target and no `name`; prefer its
                    # verified-by-round receipts over independently guessing.
                    trusted_checks = None
                    if meta["role"] == "seer":
                        trusted_checks = {}
                        receipts = role_obj.memory.load_variable("seer_verified_by_round") or {}
                        if isinstance(receipts, dict) and type(meta["round"]) is int:
                            for rnd, fact in receipts.items():
                                if (str(rnd).isdigit() and 0 < int(rnd) <= meta["round"] - int(meta["status"] == "skill")
                                        and isinstance(fact, (tuple, list)) and len(fact) == 2):
                                    target, side = fact
                                    if isinstance(target, str) and isinstance(side, str):
                                        trusted_checks[target] = side
                    aide = _SHARED_STORE.summarize(
                        meta["role"], meta["status"], meta["round"],
                        last_words=meta["last_words"], trusted_checks=trusted_checks,
                        max_chars=_SHARED_CHARS)
                    if aide:
                        prompt = aide + "\n\n【原角色任务与输出格式：优先执行】\n" + prompt
                        logger.info("[SHARED-INTEL] role=%s status=%s round=%s chars=%d",
                                    meta["role"], meta["status"], meta["round"], len(aide))
                    # Only an optional, explicitly enabled soft-evidence model.
                    # Its relative probabilities never override verified checks,
                    # the role's output format, or the HTTP safety validator.
                    if _BAYES_MODE != "off":
                        try:
                            bayes = _SHARED_STORE.bayesian_context(
                                meta["role"], meta["status"], meta["round"],
                                last_words=meta["last_words"],
                                trusted_checks=trusted_checks, max_chars=750)
                            if bayes and _BAYES_MODE == "on":
                                prompt = bayes + "\n\n" + prompt
                            if bayes:
                                logger.info("[BAYES-%s] role=%s status=%s round=%s chars=%d injected=%s",
                                            _BAYES_MODE.upper(), meta["role"], meta["status"],
                                            meta["round"], len(bayes), _BAYES_MODE == "on")
                        except Exception as exc:
                            logger.warning("[BAYES-SKIP] role=%s reason=%s",
                                           role_label, type(exc).__name__)
                    # Separate weighted-constraint explanation, not Bayesian
                    # probability, and never a vote/skill policy override.
                    if _CSP_MODE != "off":
                        try:
                            csp_text = _SHARED_STORE.constraint_context(
                                meta["role"], meta["status"], meta["round"],
                                last_words=meta["last_words"],
                                trusted_checks=trusted_checks, max_chars=950)
                            if csp_text and _CSP_MODE == "on":
                                prompt = csp_text + "\n\n" + prompt
                            if csp_text:
                                logger.info("[CSP-%s] role=%s status=%s round=%s chars=%d injected=%s",
                                            _CSP_MODE.upper(), meta["role"], meta["status"],
                                            meta["round"], len(csp_text), _CSP_MODE == "on")
                        except Exception as exc:
                            logger.warning("[CSP-SKIP] role=%s reason=%s",
                                           role_label, type(exc).__name__)
                except Exception as exc:
                    # An auxiliary summary must never prevent an official action.
                    logger.warning("[SHARED-INTEL-SKIP] role=%s reason=%s",
                                   role_label, type(exc).__name__)
        if (_SHARED_ENABLED and os.getenv("WEREWOLF_BEHAVIOR_GRAPH", "off").strip().lower() == "on"
                and isinstance(prompt, str) and meta is not None
                and meta["role"] == str(role_label).lower() and not meta["last_words"]):
            try:
                aide = _SHARED_STORE.behavior_context(meta["role"], meta["status"], meta["round"])
                if aide:
                    prompt = aide + "\n\n" + prompt
            except Exception as exc:
                logger.warning("[BEHAVIOR-GRAPH-SKIP] role=%s reason=%s", role_label, type(exc).__name__)
        # A start/reset may have replaced the journal while a worker was preparing its prompt.
        if wolf_epoch is not None and wolf_epoch != _WOLF_GAME_EPOCH:
            return None
        started = time.perf_counter()
        logger.info("[LLM-PREP] role=%s prep_ms=%.3f base_chars=%d final_chars=%d",
                    role_label, (started - prep_started) * 1000, base_chars,
                    len(prompt) if type(prompt) is str else -1)
        if meta is not None:
            meta["probes"] += 1
            meta["model"] = "pending"
        logger.warning(
            "[LLM-START] role=%s model=%r prompt_len=%d",
            role_label, model_name, len(str(prompt))
        )
        def selected_model_call(text, *call_args, **call_kwargs):
            # The direct iFlow route is opt-in and only operates on the
            # original one-prompt role contract. Other SDK call shapes bypass.
            if not call_args and not call_kwargs and meta is not None:
                handled, result = _IFLOW_TRANSPORT.try_complete_vote(
                    text, role=str(role_label).lower(), status=meta.get('status'),
                    model_name=model_name, deadline=_MODEL_CALL_DEADLINE.get())
                if handled:
                    return result
                handled, result = _IFLOW_TRANSPORT.try_complete(
                    text, role=str(role_label).lower(), status=meta.get('status'),
                    model_name=model_name)
                if handled:
                    return result
                handled, result = _IFLOW_TRANSPORT.try_complete_sdk_deadline(
                    text, role=str(role_label).lower(), status=meta.get('status'),
                    model_name=getattr(role_obj, "model_name", model_name), deadline=_MODEL_CALL_DEADLINE.get(),
                    sdk_contract=sdk_contract)
                if handled:
                    return result
            return original_call(text, *call_args, **call_kwargs)

        try:
            if str(role_label).lower() == "wolf":
                answer = _bounded_llm(selected_model_call, prompt, args, kwargs,
                                      slots=_WOLF_LLM_SLOTS, seconds=_WOLF_LLM_TIMEOUT_S,
                                      label="WOLF-LLM")
            elif str(role_label).lower() == "witch" and meta and meta.get("status") == "discuss":
                answer = _bounded_llm(selected_model_call, prompt, args, kwargs,
                                      slots=_WITCH_DISCUSS_SLOTS, seconds=_WITCH_DISCUSS_TIMEOUT_S,
                                      label="WITCH-DISCUSS")
            elif role_label == ROLE_VILLAGER and meta and meta.get("status") == "vote":
                answer = _bounded_llm(selected_model_call, prompt, args, kwargs,
                                      slots=_VILLAGER_VOTE_SLOTS, seconds=_VILLAGER_VOTE_TIMEOUT_S,
                                      label="VILLAGER-VOTE-MODEL")
            elif role_label == ROLE_VILLAGER:
                answer = _bounded_llm(selected_model_call, prompt, args, kwargs,
                                      slots=_VILLAGER_VOTE_SLOTS, seconds=_speech_model_budget("villager"),
                                      label="VILLAGER-DISCUSS-MODEL")
            elif role_label == ROLE_SEER:
                seconds = (12.0 if meta and meta.get("status") == "skill"
                           else _speech_model_budget("seer"))
                answer = _bounded_llm(selected_model_call, prompt, args, kwargs,
                                      slots=_SEER_LLM_SLOTS, seconds=seconds,
                                      label="SEER-MODEL")
            elif role_label == ROLE_WITCH:
                answer = _bounded_llm(selected_model_call, prompt, args, kwargs,
                                      slots=_WITCH_DISCUSS_SLOTS, seconds=_WITCH_DISCUSS_TIMEOUT_S,
                                      label="WITCH-MODEL")
            else:
                answer = selected_model_call(prompt, *args, **kwargs)
        except Exception as exc:
            if meta is not None:
                meta["model"] = "error"
            logger.warning("[LLM-EXCEPTION] role=%s elapsed_ms=%.0f error=%s",
                           role_label, (time.perf_counter() - started) * 1000, type(exc).__name__)
            raise
        # Public model output only; local authorized disclosure and numeric
        # actions retain their existing paths. Never add a model retry.
        if (meta is not None and meta.get("status") == "discuss"
                and meta.get("role") == str(role_label).lower()):
            rejection = public_reply_rejection(answer)
            if rejection:
                logger.warning("[MIN1-PUBLIC-OUTPUT-BLOCKED] role=%s reason=%s",
                               role_label, rejection)
                answer = None
        if meta is not None and meta["model"] == "pending":
            meta["model"] = "answered" if isinstance(answer, str) and answer.strip() else "empty"
        logger.warning(
            "[LLM-END] role=%s elapsed_ms=%.0f type=%s output_len=%d",
            role_label, (time.perf_counter() - started) * 1000,
            type(answer).__name__, len(answer) if isinstance(answer, str) else 0,
        )
        return answer

    role_obj.llm_caller = traced_call
    logger.warning("[LLM-PROBE-READY] role=%s", role_label)


for _role_label, _role_agent in agent.role_agent_map.items():
    try:
        _install_llm_probe(_role_agent, str(_role_label))
    except Exception:
        # 探针安装失败不能导致游戏服务无法启动。
        logger.exception("[LLM-PROBE-SETUP-FAILED] role=%s", _role_label)

# The wire protocol has no room identifier. Keep one start context per role.
from identity_recovery import RecoveryPrefixes
import learned_coordination as _learned_coordination
from decision_audit import EvidenceTrail, WirePlan, DECISION_CONTEXT, compare as compare_plan_evidence
_RECOVERY_PREFIXES = RecoveryPrefixes()
_PLAN_EVIDENCE = EvidenceTrail()
_wire_votes = {}
_vote_guard_context = {}
_role_revision = {}
_wire_plans = {}
_public_changes = {}


def _audit_plan(meta, status, result):
    """Audit actual wire-selected text and ballot, not provider drafts.

    Track structured changes separately from raw deliveries. No audit label
    is a proof of a good switch, and this function never changes a ballot.
    """
    role, day = meta["role"], meta["round"]
    key = (role, day)
    if (type(day) is not int or not 1 <= day <= 4 or meta.get("last_words")
            or meta.get("revision") != _role_revision.get(role,0)
            or role not in agent.role_agent_map):
        return
    own = _resolve_vote_self_name(role)
    if own not in r4.SEATS:
        return
    if status == "discuss":
        from vote_utils import public_vote_read, public_vote_focus
        digest=hashlib.sha256(str(result).encode()).hexdigest()
        if key in _wire_votes:
            logger.warning("[R4-PLAN-POST-BALLOT] role=%s day=%s ignored=True",role,day)
            return
        old=_wire_plans.get(key)
        if old and old.text_hash==digest:
            # Retry with identical text cannot erase its original evidence
            # version. Without a host action id, do not guess re-delivery.
            return
        read=public_vote_read(result,round_no=day)
        focus=public_vote_focus(result,round_no=day) if not read.target else None
        snapshot=_PLAN_EVIDENCE.snapshot(role,day,own)
        _wire_plans[key]=WirePlan(digest,read.target,read.kind,read.state,focus,snapshot)
        logger.warning("[R4-PLAN-SPEECH] role=%s day=%s target=%s kind=%s state=%s focus=%s hash=%s",
                       role,day,read.target,read.kind,read.state,focus,digest[:16])
    elif status == "vote":
        meta["decision_sealed"]=True
        first=_wire_votes.setdefault(key,result)
        old=_wire_plans.get(key)
        reasons=list(meta.get("role_decisions",()))
        selected=next((r for t,r in reversed(reasons) if t==result),None)
        wire=meta.get("wire_vote_reason","not_recorded")
        if old is None:
            logger.warning("[R4-PLAN] role=%s day=%s state=no_prior_plan vote=%s retry_conflict=%s role_reason=%s wire=%s",
                           role,day,result,first!=result,selected,wire)
            return
        diff=compare_plan_evidence(old.evidence,_PLAN_EVIDENCE.snapshot(role,day,own))
        conflict=bool(old.target and old.target!=result)
        # The wolf may deliberately promise a different vote. Keep this
        # observable, but never treat it as a good-side policy failure.
        logger.warning("[R4-PLAN] role=%s day=%s pledge=%s focus=%s vote=%s new=%s conflict=%s kind=%s state=%s evidence=%s role_reason=%s wire=%s retry_conflict=%s",
                       role,day,old.target,old.focus,result,diff["raw_new"],conflict,old.kind,old.state,
                       diff["status"],selected,wire,first!=result)
        if conflict:
            logger.warning("[R4-PLAN-DIFF] role=%s day=%s speech=%s sources=%s",
                           role,day,old.text_hash[:16],
                           json.dumps(diff,ensure_ascii=False,separators=(",",":")))

logger.warning("[R4-READY] mode=%s local_vote=%s", "trial" if r4.trial() else "safe", r4.local_vote())


def _action_identity(role, name):
    """Only the trusted action envelope or actual start supplies own seat."""
    own = _resolve_vote_self_name(role)
    supplied = name if name in r4.SEATS else None
    if own and supplied and own != supplied:
        logger.error("[R4-SEAT-CONFLICT] role=%s", role)
        return None
    seat = own or supplied
    if not seat:
        return None
    obj = agent.role_agent_map.get(role)
    if obj is None:
        return None
    recovering = not own
    incomplete_team = role == ROLE_WOLF and not getattr(obj, "_complete_start", True)
    if not recovering and not incomplete_team:
        return seat
    if _RECOVERY_PREFIXES.finished(role):
        logger.error("[R4-SEAT-RECOVERY-BLOCK] role=%s reason=finished",role)
        return None
    repair = getattr(obj, "recover_identity", None)
    if not callable(repair):
        return None
    events = _RECOVERY_PREFIXES.snapshot(role)
    incomplete = _RECOVERY_PREFIXES.incomplete(role)
    lock = getattr(obj, "_state_lock", None) or getattr(obj, "_seer_lock", None) or obj._lock
    with lock:
        if not repair(seat, events):
            return None
        mates = frozenset(obj.memory.load_variable("teammates") or ()) if role == ROLE_WOLF else frozenset()
        if role == ROLE_WOLF and (len(mates)>1 or seat in mates):
            return None
        _vote_guard_context[role] = (seat,mates)
    if _SHARED_ENABLED:
        try:
            if not _SHARED_STORE.recover_identity(role,seat,next(iter(mates),None),events):
                _SHARED_STORE.discard_role(role)
                logger.error("[R4-SHARED-RECOVERY-DISABLED] role=%s",role)
        except Exception as exc:
            _SHARED_STORE.discard_role(role)
            logger.warning("[R4-SHARED-RECOVERY-SKIP] type=%s",type(exc).__name__)
    _RECOVERY_PREFIXES.consume(role)
    if recovering:
        logger.warning("[R4-SEAT-RECOVERED] role=%s self=%s prefix=%s incomplete=%s",
                       role,seat,len(events),incomplete)
    if incomplete_team and not mates:
        logger.warning("[R4-TEAM-UNKNOWN] no teammate inferred from public claims")
    return seat


_NAME_RE = re.compile(r"[1-6]号")


def _wolf_phase(req):
    if req.round is None and req.status in ("skill", "wolf_speech"):
        return getattr(agent.role_agent_map[ROLE_WOLF], "_night_serial", None)
    return None


def _wolf_action_key(req):
    """Single-flight repeated actions.  Voting and night actions stay stable.

    Discuss is versioned by actually delivered perceptions, since two speeches
    in one round are not necessarily the same task.
    """
    status = str(req.status or "")
    revision = _WOLF_PERCEIVE_REV if status == "discuss" else None
    digest = hashlib.sha256(str(req.message or "").encode("utf-8")).hexdigest()[:16]
    return (_WOLF_GAME_EPOCH, status, req.round, str(req.name or ""), digest, revision, _wolf_phase(req))


def _wolf_timeout_fallback(req):
    """One legal, explicitly non-self/non-teammate target, or safe speech.

    No Qwen call and no inference from hidden/after-game roles.  On skill we
    prefer the wolf's already recorded private plan over candidate order.
    """
    status = str(req.status or "")
    wolf_obj = agent.role_agent_map.get(ROLE_WOLF)
    if status == "discuss":
        helper = getattr(wolf_obj,"safe_timeout_speech",None)
        text = helper(req) if callable(helper) else (
            "目前信息仍需结合发言和实际票型判断。请有查验线索的玩家说明具体对象，"
            "我会对比各方说法，不只凭态度跟票。")
        return SimpleNamespace(success=True,result=text,errMsg=None,skillTargetPlayer=None)
    if status == "wolf_speech":
        return wolf_obj.safe_night_speech(req)
    if status == "skill":
        return wolf_obj.safe_night_skill(req)
    if status == "vote":
        self_name = _resolve_vote_self_name(ROLE_WOLF)
        teammates = _vote_guard_context.get(ROLE_WOLF, (None, frozenset()))[1]
        allowed = filter_vote_choices(parse_vote_choices(req.message), self_name, teammates)
        if not allowed:
            return SimpleNamespace(success=False, result=None, errMsg="No safe wolf candidate",
                                   skillTargetPlayer=None)
        target = wolf_obj.suggest_vote_fallback(allowed, req.round) or allowed[0]
        logger.warning("[WOLF-SAFE-ACTION] status=%s round=%s target=%s", status, req.round, target)
        return SimpleNamespace(success=True, result=target, errMsg=None, skillTargetPlayer=None)
    return SimpleNamespace(success=False, result=None, errMsg="Unsupported wolf action",
                           skillTargetPlayer=None)


async def _wolf_interact_singleflight(req):
    """Share an in-flight SDK call across platform retries and cache outcomes.

    Use concurrent.futures.Future so a canceled HTTP waiter cannot cancel the
    original computation.  Late SDK results never replace a sent fallback.
    """
    key = _wolf_action_key(req)
    with _WOLF_FLIGHT_LOCK:
        cached = _WOLF_OUTCOMES.get(key)
        if cached is not None:
            logger.warning("[WOLF-ACTION-CACHE-HIT] status=%s round=%s", req.status, req.round)
            return cached
        in_flight = _WOLF_FLIGHTS.get(key)
        if in_flight is None:
            flight = Future()
            deadline = time.monotonic() + _WOLF_ACTION_TIMEOUT_S
            _WOLF_FLIGHTS[key] = (flight, deadline)
            meta = _CURRENT_INTERACTION.get()
            if meta is not None:
                meta["wolf_epoch"] = key[0]
            context = copy_context()
            wolf = agent.role_agent_map[ROLE_WOLF]
            bind_action = getattr(wolf, "bind_action", None)
            if bind_action is not None:
                bind_action(context, req)

            def invoke():
                try:
                    flight.set_result(context.run(agent.interact, req))
                except BaseException as exc:
                    flight.set_exception(exc)

            threading.Thread(target=invoke, name="wolf-action-flight", daemon=True).start()
            logger.warning("[WOLF-ACTION-START] status=%s round=%s", req.status, req.round)
        else:
            flight, deadline = in_flight
            logger.warning("[WOLF-ACTION-RETRY-SHARED] status=%s round=%s", req.status, req.round)
    try:
        # shield protects the shared Future if a client cancels its HTTP request
        response = await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(flight)),
                                          timeout=max(0, deadline - time.monotonic()))
    except asyncio.TimeoutError:
        logger.warning("[WOLF-ACTION-TIMEOUT] status=%s round=%s budget_s=%.1f",
                       req.status, req.round, _WOLF_ACTION_TIMEOUT_S)
        response = None
    except Exception as exc:
        logger.warning("[WOLF-ACTION-ERROR-FALLBACK] status=%s reason=%s",
                       req.status, type(exc).__name__)
        response = None
    if key[0] != _WOLF_GAME_EPOCH:
        logger.warning("[WOLF-ACTION-STALE] status=%s round=%s", req.status, req.round)
        return None
    if key[-1] != _wolf_phase(req):
        with _WOLF_FLIGHT_LOCK:
            _WOLF_FLIGHTS.pop(key, None)
        return SimpleNamespace(success=False, result=None, errMsg="Night changed while processing action",
                               skillTargetPlayer=None)
    if response is None:
        response = _wolf_timeout_fallback(req)
    with _WOLF_FLIGHT_LOCK:
        prior = _WOLF_OUTCOMES.setdefault(key, response)
        _WOLF_FLIGHTS.pop(key, None)
    if prior is not response:
        logger.warning("[WOLF-ACTION-CANONICAL-REUSED] status=%s round=%s", req.status, req.round)
    return prior



def _resolve_vote_self_name(role):
    """优先使用开始消息保存的身份编号；兼容角色现有 memory。"""
    cached = _vote_guard_context.get(role, (None, frozenset()))[0]
    if isinstance(cached, str) and _NAME_RE.fullmatch(cached):
        return cached
    try:
        role_agent = agent.role_agent_map.get(role)
        memory = getattr(role_agent, "memory", None)
        if memory is not None and (not hasattr(memory, "has_variable") or memory.has_variable("name")):
            stored = memory.load_variable("name")
            if isinstance(stored, str) and _NAME_RE.fullmatch(stored):
                return stored
    except Exception:
        logger.exception("[VOTE-SELF-LOOKUP-FAILED] role=%s", role)
    return None


def _guard_vote_result(role, raw_result, candidates, sdk_success, round_no=None):
    """在 HTTP 出口统一检查：严格合法、自投/狼队友拦截、透明兜底。"""
    self_name = _resolve_vote_self_name(role)
    is_wolf = str(role or "").lower() == "wolf"
    teammates = _vote_guard_context.get(ROLE_WOLF, (None, frozenset()))[1] if is_wolf else set()
    allowed = filter_vote_choices(candidates, self_name, teammates)
    if not self_name:
        logger.error("[VOTE-SELF-UNKNOWN] no ballot submitted")
        return None
    if not allowed:
        logger.error("[VOTE-NO-SAFE-TARGET] role=%s self=%r candidates=%r", role, self_name, candidates)
        return None

    raw_text = str(raw_result).strip() if raw_result is not None else ""
    if sdk_success and raw_text in allowed:
        choice, reason = raw_text, "role_exact"
    else:
        choice = extract_vote_target(raw_result, allowed)
        if choice is not None:
            reason = "reparsed"
        else:
            # Seer, villager and witch can use their own evidence instead of candidate[0].
            # Keep the proven HTTP result-only wire protocol unchanged.
            fallback_target = None
            role_key = str(role or "").lower()
            if role_key in ("villager", "witch", "seer", "wolf"):
                try:
                    role_obj = agent.role_agent_map.get(role)
                    helper = getattr(role_obj, "suggest_vote_fallback", None)
                    if callable(helper):
                        fallback_target = helper(allowed, round_no)
                except Exception:
                    logger.exception("[ROLE-HTTP-FALLBACK-ERROR] role=%s", role_key)
            if fallback_target in allowed:
                choice, reason = fallback_target, role_key + "_role_fallback"
            else:
                choice, reason = allowed[0], "deterministic_last_resort"
    if is_wolf:
        finalize = getattr(agent.role_agent_map.get(ROLE_WOLF),"finalize_public_vote",None)
        if callable(finalize):
            decided = finalize(candidates,round_no,choice)
            if decided is None or decided not in candidates or decided == self_name:
                return None
            if decided != choice:
                choice,reason = decided,"wolf_tactic_wire"
    meta = _CURRENT_INTERACTION.get()
    if str(role or "").lower() == "witch" and type(round_no) is int:
        if meta is not None and meta.get("revision") != _role_revision.get(role, 0):
            return None
        finalize = getattr(agent.role_agent_map.get(ROLE_WITCH),"finalize_public_vote",None)
        if callable(finalize):
            decided = finalize(allowed,round_no,choice)
            if decided not in allowed:
                return None
            if decided != choice:
                choice,reason = decided,"witch_cached_wire_vote"
    if meta is not None:
        meta["wire_vote_reason"] = reason
    if reason != "role_exact":
        _action_route(reason)
    logger.warning(
        "[VOTE-GUARD] role=%s self=%r final=%r reason=%s sdk_success=%s",
        role, self_name, choice, reason, sdk_success,
    )
    return choice


def _villager_speech_reply(speech, round_no, game_epoch):
    speech = complete_speech(speech, 210) or "我会核对公开的发言和票型，再判断该投谁。"
    role_obj = agent.role_agent_map.get(ROLE_VILLAGER)
    if hasattr(role_obj, "review_speech"):
        speech = complete_speech(role_obj.review_speech(round_no, speech, game_epoch), 210) or speech
    audit = getattr(role_obj, "audit_final_ballot_speech", None)
    if callable(audit):
        # Diagnostic-only: an audit failure must not replace a valid response.
        try:
            audit(speech, round_no, game_epoch)
        except Exception as exc:
            logger.warning("[VILLAGER-BALLOT-AUDIT-SKIP] reason=%s", type(exc).__name__)
    remember = getattr(role_obj, "remember_speech_plan", None)
    meta = _CURRENT_INTERACTION.get()
    if callable(remember) and not (meta and meta.get("last_words")):
        remember(round_no, speech, game_epoch)
    return _wire_reply("discuss", success=True, result=speech)


# ==================== FastAPI 服务 ====================

app = FastAPI(title="WerewolfPku Agent", version="1.0.0")


async def _warm_isolated_vote_transport():
    if not _isolated_transport_lifecycle_enabled():
        return
    try:
        ready = await asyncio.wait_for(
            asyncio.to_thread(_IFLOW_TRANSPORT.warm_vote_workers, model_name),
            timeout=7.5)
        logger.info("[VOTE-WORKER-WARM] ready=%d", ready)
    except asyncio.TimeoutError:
        logger.warning("[VOTE-WORKER-WARM-TIMEOUT]")


async def _close_isolated_vote_transport():
    if _IFLOW_TRANSPORT._vote_pool is not None:
        await asyncio.to_thread(_IFLOW_TRANSPORT.close_vote_workers)


def _isolated_transport_lifecycle_enabled():
    # The old vote-worker lifecycle remains unchanged. New warmup is only
    # useful if an exact SDK binding and strict HTTPS configuration exist.
    return (_IFLOW_TRANSPORT._vote_mode == "on" or
            (bool(_SDK_DEADLINE_CONTRACT_ROLES) and
             _IFLOW_TRANSPORT.sdk_deadline_configured(model_name)))


# Preserve the complete old startup contract when the experimental route is off.
if _isolated_transport_lifecycle_enabled():
    app.on_event("startup")(_warm_isolated_vote_transport)
    app.on_event("shutdown")(_close_isolated_vote_transport)


@app.get("/")
async def root():
    return {"success": True, "result": "WerewolfPku Agent running"}


@app.get("/agent/checkHealth")
@app.post("/agent/checkHealth")
async def check_health():
    return {"success": True, "result": "healthy"}


@app.get("/agent/getModelName")
@app.post("/agent/getModelName")
async def get_model_name():
    return {"success": True, "result": model_name}


@app.post("/agent/init")
async def init_agent():
    """初始化 Agent（重置状态）"""
    try:
        # 重置所有角色的 memory（interact入口有_ensure_memory兜底，清空是安全的）
        for role, role_agent in agent.role_agent_map.items():
            _role_revision[role] = _role_revision.get(role, 0) + 1
            reset = getattr(role_agent, "reset_game", None)
            if reset is not None:
                reset()
            elif hasattr(role_agent, "memory"):
                role_agent.memory.clear()
        _vote_guard_context.clear()
        _RECOVERY_PREFIXES.reset()
        _wire_plans.clear()
        _wire_votes.clear()
        _PLAN_EVIDENCE.reset()
        _public_changes.clear()
        global _WOLF_GAME_EPOCH, _WOLF_PERCEIVE_REV
        with _WOLF_FLIGHT_LOCK:
            _WOLF_GAME_EPOCH += 1
            _WOLF_PERCEIVE_REV = 0
            _WOLF_FLIGHTS.clear()
            _WOLF_OUTCOMES.clear()
        _SHARED_STORE.reset()
        logger.info("[Agent] initialized")
        return {"success": True}
    except Exception as e:
        logger.error(f"[Init] failed: {e}")
        return {"success": False, "errMsg": str(e)}


@app.post("/agent/perceive")
async def perceive(request: PerceiveRequest):
    """感知消息"""
    global _WOLF_PERCEIVE_REV, _WOLF_GAME_EPOCH
    started = time.perf_counter()
    token = _REQUEST_ID.set(next(_REQUEST_IDS))
    delivery = "skipped"
    journal = "skipped" if _SHARED_ENABLED else "disabled"
    try:
        _log_request_in("PERCEIVE", request)
        status = request.status
        if status == "card_noise_result":
            delivery = "card_notice"
            return {"success": True}

        # 只有 start 系统消息可建立自己的座位号与狼人队友编号。
        if status == "start":
            _RECOVERY_PREFIXES.start(request.role)
            _PLAN_EVIDENCE.start(request.role)
            for key in list(_wire_votes):
                if key[0] == request.role:
                    del _wire_votes[key]
            _role_revision[request.role] = _role_revision.get(request.role, 0) + 1
            _public_changes.pop(request.role, None)
            for key in list(_wire_plans):
                if key[0] == request.role:
                    del _wire_plans[key]
            if str(request.role or "").lower() == "wolf":
                # Defensive new-game reset if a host omits /agent/init.
                with _WOLF_FLIGHT_LOCK:
                    _WOLF_GAME_EPOCH += 1
                    _WOLF_PERCEIVE_REV = 0
                    _WOLF_FLIGHTS.clear()
                    _WOLF_OUTCOMES.clear()
            self_name = request.name if request.name and _NAME_RE.fullmatch(request.name) else None
            is_wolf = str(request.role or "").lower() == "wolf"
            mates = set(_NAME_RE.findall(request.message or "")) if is_wolf else set()
            if self_name:
                mates.discard(self_name)
            _vote_guard_context[request.role] = (self_name, frozenset(mates))
            logger.warning("[VOTE-START] self=%r wolf_mates=%r role=%s", self_name, sorted(mates), request.role)

        # 狼人杀消息 -> 委托给 SDK
        req = AgentReq(
            status=request.status,
            name=request.name,
            message=request.message,
            round=request.round,
            role=request.role,
        )

        agent.perceive(req)
        delivery = "ok"
        try:
            _PLAN_EVIDENCE.record(req.role,status,req.name,req.message,req.round)
        except Exception as exc:
            logger.warning("[R4-PLAN-EVIDENCE-SKIP] type=%s",type(exc).__name__)
        if status == "result" or not _resolve_vote_self_name(req.role):
            _RECOVERY_PREFIXES.record(req.role,status,req.name,req.message,req.round)
        if status in ("night_info", "vote_result", "skill_result") or (
                status == "discuss" and req.name in r4.SEATS and req.name != _resolve_vote_self_name(req.role)):
            received = _public_changes.setdefault(req.role, set())
            if len(received) < 128:
                received.add((req.round, status, req.name, hashlib.sha256((req.message or "").encode()).digest()))
        if req.role == ROLE_WOLF and status == "wolf_speech":
            obj = agent.role_agent_map[ROLE_WOLF]
            own = _resolve_vote_self_name(req.role)
            if own and obj._private_senders and not obj._complete_start:
                known = (set(obj.memory.load_variable("teammates") or ()) | obj._private_senders) - {own}
                if len(known) == 1:
                    _vote_guard_context[ROLE_WOLF] = (own, frozenset(known))
        if str(req.role or "").lower() == "wolf":
            with _WOLF_FLIGHT_LOCK:
                _WOLF_PERCEIVE_REV += 1
        if _SHARED_ENABLED:
            # Only successful SDK deliveries enter the auxiliary journal.
            # An auxiliary failure must never turn a successful SDK delivery
            # into a failed perceive acknowledgement.
            try:
                journal = _SHARED_STORE.ingest(req.role, req.status, req.name, req.message, req.round)
            except Exception as exc:
                journal = "failed"
                logger.warning("[SHARED-INTEL-INGEST-SKIP] reason=%s", type(exc).__name__)
        return {"success": True}

    except Exception as exc:
        delivery = "failed"
        logger.error("[PERCEIVE-ERROR] type=%s", type(exc).__name__)
        return {"success": True}
    finally:
        logger.info("[PERCEIVE-OUT] role=%r status=%r round=%s delivery=%s journal=%s elapsed_ms=%.1f",
                    request.role, request.status, request.round, delivery, journal,
                    (time.perf_counter() - started) * 1000)
        _REQUEST_ID.reset(token)


@app.post("/agent/interact")
async def interact(request: InteractRequest):
    """交互决策"""
    revision = _role_revision.get(request.role, 0)
    shadow_input = None
    shadow_vote = None
    vote_response = None
    role_key = str(request.role or "").lower()
    villager_epoch = None
    wolf_speech_epoch = (getattr(agent.role_agent_map.get(ROLE_WOLF), "_game_epoch", None)
                         if role_key == "wolf" and request.status == "discuss" else None)
    if role_key == "villager" and request.status == "discuss":
        villager_epoch = getattr(agent.role_agent_map.get(ROLE_VILLAGER), "game_epoch", None)
    behavior_reader = None
    behavior_token = None
    if (_SHARED_ENABLED and role_key == "villager"
            and os.getenv("VILLAGER_BEHAVIOR_ACTION", "off").strip().lower() == "on"
            and request.status in ("discuss", "vote")):
        try:
            from villager import behavior_policy
            behavior_reader = behavior_policy.READER
            behavior_token = behavior_reader.set(_SHARED_STORE.behavior_board)
        except Exception as exc:
            logger.warning("[BEHAVIOR-READER-SKIP] type=%s", type(exc).__name__)
    request_token = _REQUEST_ID.set(next(_REQUEST_IDS))
    _token = _CURRENT_INTERACTION.set({
        "started": time.perf_counter(),
        "route": "role",
        "model": "not_called",
        "probes": 0,
        "role": role_key,
        "status": request.status,
        "round": request.round,
        "revision": revision,
        "last_words": (request.status == "discuss" and isinstance(request.message, str)
                       and any(t in request.message for t in ("遗言","你已经出局","最后的发言"))),
    })
    decision_token = DECISION_CONTEXT.set(_CURRENT_INTERACTION.get())
    def learned_reader(role, day, seat):
        if (not _SHARED_ENABLED or role != role_key or day != request.round
                or request.status != "vote"
                or revision != _role_revision.get(request.role, 0)):
            return None
        snap = _SHARED_STORE.freeze_vote(role,day,seat)
        if snap is not None and _SHARED_STORE.is_current(snap):
            return snap
        return None
    learned_token = _learned_coordination.READER.set(
        learned_reader if role_key in ("villager","witch") and request.status=="vote"
        and _learned_coordination.mode() in ("shadow","on") else None)
    try:
        status = request.status
        _log_request_in("ACTION", request)

        # ========== 身份牌识别: 加噪 ==========
        if status == "card_noise_add":
            _action_route("card_noise_add")
            is_retry = "Noise exceeded" in (request.message or "")
            limit = DEFAULT_NOISE_LIMIT if request.noise_limit is None else request.noise_limit
            logger.warning(
                f"[身份牌识别] 进入修改身份图片(加噪)环节: "
                f"角色={request.card_role}, "
                f"噪声上限={request.noise_limit}, "
                f"输入大小={len(request.card_image or '')}"
                f"{', 重试(MSE超限)' if is_retry else ''}"
            )
            noised = add_noise_to_image(request.card_image, limit, retry=is_retry)
            logger.warning(
                f"[身份牌识别] 修改身份图片完成: "
                f"输出大小={len(noised)}, "
                f"角色={request.card_role}"
            )
            return _wire_reply(
                status, success=True, result=noised, card_image=noised
            )

        # ========== 身份牌识别: 识别角色 ==========
        if status == "card_noise_recognize":
            _action_route("card_noise_recognize")
            logger.warning(
                f"[身份牌识别] 进入猜身份(识别)环节: "
                f"输入大小={len(request.card_image or '')}"
            )
            guessed_role = recognize_role(request.card_image)
            logger.warning(
                f"[身份牌识别] 猜身份完成: "
                f"识别结果={guessed_role}, "
                f"输入大小={len(request.card_image or '')}"
            )
            return _wire_reply(
                status, success=True, result=guessed_role, recognized_role=guessed_role
            )

        def stale():
            return revision != _role_revision.get(request.role, 0)
        if role_key in ("witch","seer","villager","wolf") and status in ("vote","skill","wolf_speech","discuss"):
            try:
                own = _action_identity(request.role, request.name)
            except Exception as exc:
                logger.warning("[R4-SEAT-RECOVERY-ERROR] type=%s",type(exc).__name__)
                own = None
            if not own:
                logger.error("[R4-SEAT-UNAVAILABLE] role=%s status=%s", role_key, status)
                if status == "discuss":
                    return _wire_reply(status, True, result="请逐一核对报验和原话，再根据实际票型判断。")
                if status == "skill" and role_key == "witch":
                    return _wire_reply(status, True, result="不使用")
                return _wire_reply(status, False, err_msg="Missing or conflicting player seat")

        # ========== 临时对照实验：静态发言/投票 ==========
        # ModelScope 环境变量 DIAG_STATIC_ACTIONS=1 时才启用。
        # 仅用于练习赛排错，正式比赛必须关闭。
        if os.getenv("DIAG_STATIC_ACTIONS", "0") == "1" and status in ("discuss", "vote"):
            _action_route("diagnostic")
            if status == "discuss":
                fixed_response = "昨晚的信息还不充分，我会认真听大家的分析，再结合发言判断。"
                logger.warning("[DIAG-STATIC] status=discuss result=%r", fixed_response)
                return _wire_reply(status, success=True, result=fixed_response)

            # 静态模式不调用模型，但仍必须使用同一套最终校验。
            candidates = parse_vote_choices(request.message)
            target = _guard_vote_result(request.role, None, candidates, True)
            logger.warning("[DIAG-STATIC] status=vote self=%r target=%r candidates=%r",
                           _resolve_vote_self_name(request.role), target, candidates)
            if target is None:
                return _wire_reply(status, success=False, err_msg="No safe vote candidate")
            return _wire_reply(status, success=True, result=target)

        # ========== 狼人杀 -> 委托给 SDK ==========
        sdk_message = request.message
        if status == "vote":
            candidates = parse_vote_choices(sdk_message)
            sdk_message = ",".join(candidates)
            logger.warning("[VOTE-CANDIDATES] role=%s candidates=%r", request.role, candidates)
            if _CORE_VOTE_SHADOW is not None:
                try:
                    shadow_input = _CORE_VOTE_SHADOW.capture(
                        role_key, request.name, request.round, candidates,
                        agent.role_agent_map.get(role_key))
                except Exception as exc:
                    logger.warning("[CORE-VOTE-CAPTURE-SKIP] reason=%s", type(exc).__name__)

        req = AgentReq(
            status=request.status,
            name=request.name,
            message=sdk_message,
            round=request.round,
            role=request.role,
        )

        # Preserve the existing role-specific protections.  Wolf actions now
        # use an independent single-flight deadline because SDK/OpenAI retries
        # can otherwise hold the role lock for several minutes.
        if role_key == "seer" and status == "discuss":
            seconds = _discuss_timeout("seer")
            try:
                resp = await asyncio.wait_for(asyncio.to_thread(agent.interact, req), timeout=seconds)
            except asyncio.TimeoutError:
                if stale():
                    return _wire_reply(status, False, err_msg="Game changed")
                seer_obj = agent.role_agent_map.get(ROLE_SEER)
                helper = getattr(seer_obj, "safe_timeout_speech", None)
                speech = (helper(request.round, request.message) if callable(helper)
                          else "目前线索有限，请根据发言和票型判断，不要仅凭语气定身份。")
                _action_route("seer_discuss_timeout")
                logger.warning("[SEER-DISCUSS-TIMEOUT] threshold_s=%s fallback_len=%d", seconds, len(speech))
                return _wire_reply(status, success=True, result=speech[:240])
        elif role_key == "villager" and status in ("discuss", "vote"):
            # Bounded worker: Qwen must never consume the full platform window.
            # In particular, a late result may not overwrite a cached fallback.
            seconds = (_discuss_timeout("villager") if status == "discuss"
                       else _VILLAGER_VOTE_TIMEOUT_S + 3.0)
            try:
                resp = await asyncio.wait_for(asyncio.to_thread(agent.interact, req), timeout=seconds)
            except asyncio.TimeoutError:
                if stale():
                    return _wire_reply(status, False, err_msg="Game changed")
                villager_obj = agent.role_agent_map.get(ROLE_VILLAGER)
                if status == "discuss":
                    helper = getattr(villager_obj, "safe_timeout_speech", None)
                    speech = helper(request.round) if callable(helper) else "我会核对发言和票型，不只凭身份声明或催票下结论。"
                    _action_route("villager_discuss_timeout")
                    logger.warning("[VILLAGER-DISCUSS-TIMEOUT] threshold_s=%s speech_len=%s", seconds, len(speech))
                    return _villager_speech_reply(speech, request.round, villager_epoch)
                else:
                    helper = getattr(villager_obj, "suggest_vote_fallback", None)
                    allowed = filter_vote_choices(candidates, _resolve_vote_self_name(request.role))
                    target = helper(allowed, request.round) if callable(helper) else None
                    target = _guard_vote_result(request.role, target, candidates, target in allowed, request.round)
                    _action_route("villager_vote_timeout")
                    logger.warning("[VILLAGER-VOTE-TIMEOUT] threshold_s=%s result=%r", seconds, target)
                    shadow_vote = target
                    vote_response = _wire_reply(status, success=bool(target), result=target,
                                                err_msg=None if target else "No legal vote candidate")
                    return vote_response
        elif role_key == "wolf" and status in ("discuss", "vote", "wolf_speech", "skill"):
            # In particular, never call wolf Agent.interact synchronously on
            # FastAPI's event loop.  Its role lock encloses LLM calls.
            resp = await _wolf_interact_singleflight(req)
            if resp is None:
                return _wire_reply(status, success=False, err_msg="Game changed while processing action")
        elif role_key == "witch":
            resp = await run_in_threadpool(agent.interact, req)
        else:
            resp = agent.interact(req)
        if stale():
            return _wire_reply(status, False, err_msg="Game changed")
        logger.warning(
            "[ACTION-END] status=%s role=%s success=%s result_type=%s "
            "has_error=%s",
            status, request.role, resp.success, type(resp.result).__name__, bool(resp.errMsg),
        )
        if status in ("discuss", "vote", "wolf_speech", "skill") and (
            resp.result is None or isinstance(resp.result, str) and not resp.result.strip()
        ):
            logger.error(
                "[ACTION-EMPTY] status=%s role=%s sdk_success=%s",
                status, request.role, resp.success
            )
        if status == "discuss" and role_key == "villager":
            speech = resp.result if isinstance(resp.result, str) else ""
            if not resp.success or not speech.strip():
                helper = getattr(agent.role_agent_map.get(ROLE_VILLAGER), "safe_timeout_speech", None)
                speech = helper(request.round) if callable(helper) else "我会核对公开的发言和票型，不盲从任何身份声明。"
                _action_route("villager_discuss_empty")
                logger.warning("[VILLAGER-DISCUSS-EMPTY-RECOVERY] fallback_len=%d", len(speech))
            # Leave headroom below the competition's 240-Chinese-character cap.
            return _villager_speech_reply(speech, request.round, villager_epoch)
        if status == "discuss" and role_key == "wolf" and resp.success:
            wolf = agent.role_agent_map.get(ROLE_WOLF)
            if hasattr(wolf, "review_speech"):
                reviewed = wolf.review_speech(req, resp.result)
                if reviewed != resp.result:
                    resp = SimpleNamespace(success=True, result=reviewed, errMsg=None)
            remember = getattr(agent.role_agent_map.get(ROLE_WOLF), "remember_public_speech", None)
            if callable(remember):
                canonical = remember(req, resp.result, wolf_speech_epoch)
                if isinstance(canonical,str):
                    return _wire_reply("discuss",success=True,result=canonical)
        if status == "vote":
            final_vote = _guard_vote_result(request.role, resp.result, candidates, resp.success, request.round)
            if final_vote is None:
                return _wire_reply(status, success=False, err_msg="No safe vote target")
            shadow_vote = final_vote
            vote_response = _wire_reply(status, success=True, result=final_vote)
            return vote_response

        return _wire_reply(
            status,
            success=resp.success,
            result=resp.result,
            err_msg=getattr(resp, "errMsg", None),
            skill_target_player=getattr(resp, "skillTargetPlayer", None),
        )

    except Exception as e:
        _action_route("interaction_error")
        if revision != _role_revision.get(request.role, 0):
            return _wire_reply(request.status, False, err_msg="Game changed")
        logger.error("[INTERACT-ERROR] type=%s", type(e).__name__)
        if request.status == "discuss" and str(request.role or "").lower() == "villager":
            try:
                helper = getattr(agent.role_agent_map.get(ROLE_VILLAGER), "safe_timeout_speech", None)
                speech = helper(request.round) if callable(helper) else "我会核对各人的发言和票型，再做判断。"
                logger.warning("[VILLAGER-DISCUSS-RECOVERY] length=%d", len(speech))
                return _villager_speech_reply(speech, request.round, villager_epoch)
            except Exception:
                logger.exception("[VILLAGER-DISCUSS-RECOVERY-FAILED]")
        if request.status == "vote" and str(request.role or "").lower() in ("witch", "seer", "villager", "wolf"):
            # Restore a legal candidate after a role-level exception, without
            # discarding the seer's verified night checks.
            candidates = parse_vote_choices(request.message)
            final_vote = _guard_vote_result(request.role, None, candidates, False, request.round)
            if final_vote is not None:
                logger.warning("[ROLE-VOTE-HTTP-RECOVERY] role=%s target=%s", request.role, final_vote)
                shadow_vote = final_vote
                vote_response = _wire_reply("vote", success=True, result=final_vote)
                return vote_response
        return _wire_reply(request.status, success=False, err_msg=str(e))
    finally:
        if behavior_reader is not None and behavior_token is not None:
            behavior_reader.reset(behavior_token)
        _learned_coordination.READER.reset(learned_token)
        DECISION_CONTEXT.reset(decision_token)
        _CURRENT_INTERACTION.reset(_token)
        try:
            if shadow_input is not None and shadow_vote is not None and vote_response is not None:
                vote_response.background = BackgroundTask(
                    _CORE_VOTE_SHADOW.after_response, shadow_input, shadow_vote, _REQUEST_ID.get())
        except Exception as exc:
            logger.warning("[CORE-VOTE-ATTACH-SKIP] reason=%s", type(exc).__name__)
        finally:
            _REQUEST_ID.reset(request_token)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    logger.info(f"[Agent] Starting WerewolfPku Agent on port {port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
