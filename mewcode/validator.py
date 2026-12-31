"""MewCode 的配置校验逻辑。"""

from __future__ import annotations

import math

import struct

VALID_PROTOCOLS = {"anthropic", "openai", "openai-compat"}

VALID_PERMISSION_MODES = {
    "default",
    "acceptEdits",
    "plan",
    "bypassPermissions",
}

VALID_TEAMMATE_MODES = {"", "in-process"}

# 记忆检索后端：memory=本地嵌入式混合检索，llm_selector=旧 LLM 清单选择（降级）
VALID_MEMORY_BACKENDS = {"memory", "llm_selector"}

# Embedding 提供方：fastembed=本地 ONNX，api=远程 embedding 接口
VALID_EMBEDDING_PROVIDERS = {"fastembed", "api"}

DEFAULT_CONTEXT_WINDOW = 200_000

# 内置的"模型名子串 -> context window（最大输入 token 数）"映射表，
# 是 context window 回退链的第 3 层（见 ProviderConfig.get_context_window）。
# 按从最具体到最通用排序，第一个子串命中即生效。值仅为合理起始点，
# 模型更新/重命名后可能过时。如果值不准确，在配置中设置 context_window 覆盖（最高优先级）。
MODEL_CONTEXT_WINDOWS: list[tuple[str, int]] = [
    ("1m", 1_000_000),       # 也覆盖 "-1m" 后缀（如 claude-...-1m）
    ("gpt-4.1", 1_000_000),  # GPT-4.1 系列的 window 为 1M
    ("gpt-4o", 128_000),
    ("gpt-4-turbo", 128_000),
    ("o1", 200_000),         # OpenAI 推理模型 o1 / o3 / o4
    ("o3", 200_000),
    ("o4", 200_000),
    ("gpt-3.5", 16_385),
    ("claude", 200_000),
]


def lookup_model_context_window(model: str) -> int:
    """通过子串匹配（第 3 层），返回内置映射表中该模型对应的
    context window；没有匹配则返回 0。"""
    m = model.lower()
    for substr, window in MODEL_CONTEXT_WINDOWS:
        if substr in m:
            return window
    return 0


class ConfigError(Exception):
    pass


def validate_providers(raw_providers: list) -> list[dict]:
    """校验 providers 列表，返回清洗后的 provider 字典列表。"""
    if not isinstance(raw_providers, list) or len(raw_providers) == 0:
        raise ConfigError("At least one provider must be configured")

    providers: list[dict] = []
    for i, entry in enumerate(raw_providers):
        if not isinstance(entry, dict):
            raise ConfigError(f"Provider #{i + 1}: must be a mapping")

        missing = [f for f in ("name", "protocol", "base_url", "model") if f not in entry]
        if missing:
            raise ConfigError(f"Provider #{i + 1}: missing fields: {', '.join(missing)}")

        protocol = entry["protocol"]
        if protocol not in VALID_PROTOCOLS:
            raise ConfigError(
                f"Provider #{i + 1}: invalid protocol '{protocol}', "
                f"must be one of: {', '.join(sorted(VALID_PROTOCOLS))}"
            )

        # 默认为 0（"未设置"）而非硬编码的 window 值：0 会让
        # ProviderConfig.get_context_window() 走四层回退链解析
        #（自动拉取 / 映射表 / 默认值）。配置中显式指定的值仍须为正整数，
        # 且作为最高优先级覆盖。
        context_window = entry.get("context_window", 0)
        if not isinstance(context_window, int) or isinstance(context_window, bool) or context_window < 0:
            raise ConfigError(
                f"Provider #{i + 1}: context_window must be a positive integer"
            )

        thinking = entry.get("thinking", False)
        if not isinstance(thinking, bool):
            raise ConfigError(f"Provider #{i + 1}: thinking must be a boolean")

        max_output_tokens = entry.get("max_output_tokens", 0)
        if not isinstance(max_output_tokens, int) or max_output_tokens < 0:
            raise ConfigError(
                f"Provider #{i + 1}: max_output_tokens must be a non-negative integer"
            )

        fast_model = entry.get("fast_model", "")
        if not isinstance(fast_model, str):
            raise ConfigError(f"Provider #{i + 1}: fast_model must be a string")

        providers.append(
            {
                "name": entry["name"],
                "protocol": protocol,
                "base_url": entry["base_url"],
                "model": entry["model"],
                "api_key": entry.get("api_key", ""),
                "thinking": thinking,
                "context_window": context_window,
                "max_output_tokens": max_output_tokens,
                "fast_model": fast_model.strip(),
            }
        )

    return providers


def validate_permission_mode(mode: str) -> str:
    """校验 permission_mode 取值。"""
    if mode not in VALID_PERMISSION_MODES:
        raise ConfigError(
            f"Invalid permission_mode '{mode}', "
            f"must be one of: {', '.join(sorted(VALID_PERMISSION_MODES))}"
        )
    return mode


def validate_mcp_servers(raw_mcp: list | None) -> list[dict]:
    """校验 mcp_servers 配置段，返回清洗后的 server 配置字典列表。"""
    if raw_mcp is None:
        return []

    if not isinstance(raw_mcp, list):
        raise ConfigError("'mcp_servers' must be a list of server configs")

    servers: list[dict] = []
    for i, entry in enumerate(raw_mcp):
        if not isinstance(entry, dict):
            raise ConfigError(f"MCP server #{i + 1}: must be a mapping")
        name = entry.get("name")
        if not name:
            raise ConfigError(f"MCP server #{i + 1}: missing 'name'")
        has_command = "command" in entry
        has_url = "url" in entry
        if has_command and has_url:
            raise ConfigError(
                f"MCP server '{name}': cannot have both 'command' and 'url'"
            )
        if not has_command and not has_url:
            raise ConfigError(
                f"MCP server '{name}': must have either 'command' or 'url'"
            )
        retry_tools = entry.get("retry_read_only_tools", [])
        if (
            not isinstance(retry_tools, list)
            or any(not isinstance(tool, str) or not tool.strip() for tool in retry_tools)
        ):
            raise ConfigError(
                f"MCP server '{name}': 'retry_read_only_tools' must be a list of non-empty strings"
            )
        servers.append(
            {
                "name": name,
                "command": entry.get("command"),
                "args": entry.get("args", []),
                "url": entry.get("url"),
                "headers": entry.get("headers", {}),
                "env": entry.get("env", {}),
                "retry_read_only_tools": list(dict.fromkeys(retry_tools)),
            }
        )

    return servers


def validate_hooks(raw_hooks: list | None) -> list:
    """校验 hooks 配置段。"""
    if raw_hooks is None:
        return []
    if not isinstance(raw_hooks, list):
        raise ConfigError("'hooks' must be a list of hook definitions")
    return raw_hooks


def validate_bool_field(value: object, field_name: str) -> bool:
    """校验一个布尔类型的配置字段。"""
    if not isinstance(value, bool):
        raise ConfigError(f"'{field_name}' must be a boolean")
    return value


def validate_positive_finite_seconds(value: object, field_name: str) -> float:
    """Validate a timeout expressed as a finite, positive number of seconds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"'{field_name}' must be a positive finite number")
    try:
        seconds = float(value)
    except (OverflowError, ValueError):
        raise ConfigError(f"'{field_name}' must be a positive finite number") from None
    if not math.isfinite(seconds) or seconds <= 0:
        raise ConfigError(f"'{field_name}' must be a positive finite number")
    return seconds


def validate_worktree(raw_wt: dict | None) -> dict:
    """校验 worktree 配置段，返回清洗后的配置字典。"""
    defaults = {
        "symlink_directories": ["node_modules", ".venv", "vendor"],
        "stale_cleanup_interval": 3600,
        "stale_cutoff_hours": 24,
    }

    if raw_wt is None:
        return defaults

    if not isinstance(raw_wt, dict):
        raise ConfigError("'worktree' must be a mapping")

    sym = raw_wt.get("symlink_directories", defaults["symlink_directories"])
    if not isinstance(sym, list) or not all(isinstance(s, str) for s in sym):
        raise ConfigError("'worktree.symlink_directories' must be a list of strings")

    interval = raw_wt.get("stale_cleanup_interval", defaults["stale_cleanup_interval"])
    if not isinstance(interval, int) or interval <= 0:
        raise ConfigError("'worktree.stale_cleanup_interval' must be a positive integer")

    cutoff = raw_wt.get("stale_cutoff_hours", defaults["stale_cutoff_hours"])
    if not isinstance(cutoff, int) or cutoff <= 0:
        raise ConfigError("'worktree.stale_cutoff_hours' must be a positive integer")

    return {
        "symlink_directories": sym,
        "stale_cleanup_interval": interval,
        "stale_cutoff_hours": cutoff,
    }


def validate_teammate_mode(mode: object) -> str:
    """校验 teammate_mode 取值。"""
    if not isinstance(mode, str) or mode not in VALID_TEAMMATE_MODES:
        raise ConfigError(
            f"Invalid teammate_mode '{mode}', "
            f"must be one of: {', '.join(repr(m) for m in sorted(VALID_TEAMMATE_MODES))}"
        )
    return mode


def validate_sandbox(raw_sb: dict | None) -> dict:
    """校验 sandbox 配置段，返回清洗后的配置字典。"""
    defaults = {
        "enabled": False,
        "auto_allow": False,
        "network_enabled": False,
    }

    if raw_sb is None:
        return defaults

    if not isinstance(raw_sb, dict):
        raise ConfigError("'sandbox' must be a mapping")

    result = dict(defaults)
    for key in ("enabled", "auto_allow", "network_enabled"):
        if key in raw_sb:
            val = raw_sb[key]
            if not isinstance(val, bool):
                raise ConfigError(f"'sandbox.{key}' must be a boolean")
            result[key] = val

    return result


def validate_execution(raw_execution: object) -> tuple[dict, frozenset[str]]:
    """Validate execution policy while preserving which leaf values were explicit."""
    defaults = {
        "max_active": 4,
        "max_background": 2,
        "retained_completed": 128,
        "completed_tail_mib": 16,
        "resource_limits": {
            "enabled": False,
            "memory_mib": 1024,
            "active_processes": 32,
            "cpu_percent": 20,
        },
    }
    if raw_execution is None:
        return defaults, frozenset()
    if not isinstance(raw_execution, dict):
        raise ConfigError("'execution' must be a mapping")
    unknown = set(raw_execution) - set(defaults)
    if unknown:
        raise ConfigError(f"Unknown execution setting(s): {', '.join(sorted(unknown))}")

    result = {
        **defaults,
        "resource_limits": dict(defaults["resource_limits"]),
    }
    explicit: set[str] = set()
    for key in ("max_active", "max_background", "retained_completed", "completed_tail_mib"):
        if key not in raw_execution:
            continue
        value = raw_execution[key]
        minimum = 0 if key == "max_background" else 1
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ConfigError(f"'execution.{key}' must be an integer >= {minimum}")
        result[key] = value
        explicit.add(key)
    if result["max_background"] >= result["max_active"]:
        raise ConfigError("'execution.max_background' must be less than 'execution.max_active'")

    raw_limits = raw_execution.get("resource_limits")
    if raw_limits is not None:
        if not isinstance(raw_limits, dict):
            raise ConfigError("'execution.resource_limits' must be a mapping")
        unknown_limits = set(raw_limits) - set(defaults["resource_limits"])
        if unknown_limits:
            raise ConfigError(f"Unknown execution.resource_limits setting(s): {', '.join(sorted(unknown_limits))}")
        for key, value in raw_limits.items():
            if key == "enabled":
                result["resource_limits"][key] = validate_bool_field(
                    value, "execution.resource_limits.enabled"
                )
            else:
                if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                    raise ConfigError(f"'execution.resource_limits.{key}' must be a positive integer")
                if key == "memory_mib" and value < 128:
                    raise ConfigError("'execution.resource_limits.memory_mib' must be at least 128")
                if key == "active_processes" and value < 4:
                    raise ConfigError("'execution.resource_limits.active_processes' must be at least 4")
                if key == "cpu_percent" and value > 100:
                    raise ConfigError("'execution.resource_limits.cpu_percent' must not exceed 100")
                if key == "memory_mib" and value * 1024 * 1024 > (1 << (8 * struct.calcsize("P"))) - 1:
                    raise ConfigError("'execution.resource_limits.memory_mib' exceeds Win32 SIZE_T")
                result["resource_limits"][key] = value
            explicit.add(f"resource_limits.{key}")
    return result, frozenset(explicit)


def validate_memory_retrieval(raw_mr: dict | None) -> dict:
    """校验 memory_retrieval 配置段，返回清洗后的配置字典。

    覆盖总开关、后端、embedding 提供方/模型、top_k、冷启动阈值、
    RRF 常数、代码感知、索引优化开关。缺省字段补默认值。
    """
    defaults = {
        "enabled": True,
        "backend": "memory",
        "embedding": {
            "provider": "fastembed",
            "model": "BAAI/bge-small-zh-v1.5",
        },
        "top_k": 5,
        "cold_start_threshold": 15,
        "rrf_k": 60,
        "code_aware": True,
        "optimize_after_sync": True,
    }

    if raw_mr is None:
        return defaults

    if not isinstance(raw_mr, dict):
        raise ConfigError("'memory_retrieval' must be a mapping")

    result = dict(defaults)

    if "enabled" in raw_mr:
        result["enabled"] = validate_bool_field(raw_mr["enabled"], "memory_retrieval.enabled")

    backend = raw_mr.get("backend", defaults["backend"])
    if backend not in VALID_MEMORY_BACKENDS:
        raise ConfigError(
            f"Invalid memory_retrieval.backend '{backend}', must be one of: "
            f"{', '.join(sorted(VALID_MEMORY_BACKENDS))}"
        )
    result["backend"] = backend

    # embedding 子段
    raw_emb = raw_mr.get("embedding")
    emb = dict(defaults["embedding"])
    if raw_emb is not None:
        if not isinstance(raw_emb, dict):
            raise ConfigError("'memory_retrieval.embedding' must be a mapping")
        provider = raw_emb.get("provider", emb["provider"])
        if provider not in VALID_EMBEDDING_PROVIDERS:
            raise ConfigError(
                f"Invalid memory_retrieval.embedding.provider '{provider}', must be one of: "
                f"{', '.join(sorted(VALID_EMBEDDING_PROVIDERS))}"
            )
        emb["provider"] = provider
        model = raw_emb.get("model", emb["model"])
        if not isinstance(model, str) or not model.strip():
            raise ConfigError("'memory_retrieval.embedding.model' must be a non-empty string")
        emb["model"] = model.strip()
    result["embedding"] = emb

    for key in ("top_k", "cold_start_threshold", "rrf_k"):
        if key in raw_mr:
            val = raw_mr[key]
            if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                raise ConfigError(f"'memory_retrieval.{key}' must be a positive integer")
            result[key] = val

    for key in ("code_aware", "optimize_after_sync"):
        if key in raw_mr:
            result[key] = validate_bool_field(raw_mr[key], f"memory_retrieval.{key}")

    return result


def validate_config_structure(raw: object) -> dict:
    """校验的主入口。校验解析后的原始配置，返回清洗后的字典。

    返回的字典包含以下键：
        providers、permission_mode、mcp_servers、hooks、
        enable_fork、enable_verification_agent、worktree、
        teammate_mode、enable_coordinator_mode、sandbox、memory_retrieval
    """
    if not isinstance(raw, dict) or "providers" not in raw:
        raise ConfigError("Config must contain a 'providers' list")

    execution, execution_explicit = validate_execution(raw.get("execution"))
    mcp_call_timeout_seconds = None
    if "mcp_call_timeout_seconds" in raw:
        mcp_call_timeout_seconds = validate_positive_finite_seconds(
            raw["mcp_call_timeout_seconds"], "mcp_call_timeout_seconds"
        )
    fast_model = raw.get("fast_model", "")
    if not isinstance(fast_model, str):
        raise ConfigError("'fast_model' must be a string")
    return {
        "providers": validate_providers(raw["providers"]),
        "fast_model": fast_model.strip(),
        "permission_mode": validate_permission_mode(raw.get("permission_mode", "default")),
        "mcp_servers": validate_mcp_servers(raw.get("mcp_servers")),
        "mcp_call_timeout_seconds": mcp_call_timeout_seconds,
        "hooks": validate_hooks(raw.get("hooks")),
        "enable_fork": validate_bool_field(raw.get("enable_fork", True), "enable_fork"),
        "enable_verification_agent": validate_bool_field(
            raw.get("enable_verification_agent", False), "enable_verification_agent"
        ),
        "worktree": validate_worktree(raw.get("worktree")),
        "teammate_mode": validate_teammate_mode(raw.get("teammate_mode", "")),
        "enable_coordinator_mode": validate_bool_field(
            raw.get("enable_coordinator_mode", False), "enable_coordinator_mode"
        ),
        "sandbox": validate_sandbox(raw.get("sandbox")),
        "memory_retrieval": validate_memory_retrieval(raw.get("memory_retrieval")),
        "execution": execution,
        "execution_explicit": execution_explicit,
    }
