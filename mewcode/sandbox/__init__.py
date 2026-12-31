"""OS 级沙箱：限制 Bash 命令的文件写入和网络访问。

macOS 使用 sandbox-exec（Seatbelt），Linux 使用 bubblewrap（bwrap）。
与 permissions/sandbox.py 中的 PathSandbox（路径级权限检查）不同，
这里是操作系统层面的强制隔离——即使命令绕过了路径检查，
内核也会阻止越权的写操作。
"""

from __future__ import annotations

import platform
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SandboxConfig:
    """Sandbox policy for writable, read-only and fully denied paths."""

    # 允许写入的路径列表（白名单）
    allow_write: list[str] = field(default_factory=list)
    # Paths that may be read or executed but must remain read-only.
    allow_readonly: list[str] = field(default_factory=list)
    # 强制只读的路径列表（优先级高于 allow_write）
    deny_write: list[str] = field(default_factory=list)
    # 是否允许网络访问
    network_enabled: bool = False
    # Paths whose contents must not be visible to the workload.
    deny_paths: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SandboxLaunch:
    """Direct executable invocation used when a sandbox needs structured argv."""

    executable: str
    args: tuple[str, ...]


class Sandbox(ABC):
    """沙箱抽象基类，各平台实现 wrap() 和 available()。"""

    @abstractmethod
    def wrap(self, command: str, config: SandboxConfig) -> str:
        """将原始命令包装为沙箱内执行的命令字符串。"""
        ...

    @abstractmethod
    def available(self) -> bool:
        """检测当前环境是否支持该沙箱。"""
        ...


class SandboxUnavailableError(RuntimeError):
    """Requested OS isolation cannot be applied; never execute without it."""


def default_write_paths(work_dir: str) -> list[str]:
    """Return platform-appropriate writable roots for the interactive sandbox."""
    paths = [work_dir]
    if platform.system() != "Windows":
        paths.append("/tmp")
    return paths


def default_sandbox_config(work_dir: str, network_enabled: bool = False) -> SandboxConfig:
    """Build the same conservative sandbox policy for every application entrypoint."""
    root = Path(work_dir).resolve()
    denied = [
        root / ".env",
        root / ".env.local",
        root / ".env.development",
        root / ".env.production",
        root / ".env.test",
        root / ".env.development.local",
        root / ".env.production.local",
        root / ".env.test.local",
        root / ".mewcode" / "config.yaml",
        root / ".mewcode" / "permissions.local.yaml",
    ]
    denied.extend(
        path for path in root.glob(".env.*")
        if path.name.lower() not in {".env.example", ".env.sample", ".env.template"}
    )
    deny_paths: list[str] = []
    for path in denied:
        # Deny both the workspace alias and a symlink's resolved target.
        for candidate in (path.absolute(), path.resolve()):
            value = str(candidate)
            if value not in deny_paths:
                deny_paths.append(value)
    return SandboxConfig(
        allow_write=default_write_paths(work_dir),
        deny_write=[
            str(root / ".mewcode" / "config.yaml"),
            str(root / ".mewcode" / "permissions.local.yaml"),
        ],
        network_enabled=network_enabled,
        deny_paths=deny_paths,
    )


def require_available_sandbox(sandbox: Sandbox | None, config: SandboxConfig | None) -> None:
    """Validate the actual backend/config pair at permission and launch time."""
    if sandbox is None or config is None:
        raise SandboxUnavailableError("Requested OS sandbox backend/config is missing; command blocked")
    try:
        available = sandbox.available()
    except Exception as exc:
        raise SandboxUnavailableError("Requested OS sandbox availability check failed; command blocked") from exc
    if not available:
        reason = getattr(sandbox, "availability_error", None)
        suffix = f": {reason}" if reason else ""
        raise SandboxUnavailableError(f"Requested OS sandbox is unavailable{suffix}; command blocked")


def create_sandbox() -> Sandbox | None:
    """根据操作系统自动选择沙箱实现。

    macOS -> SeatbeltSandbox（基于 sandbox-exec）
    Linux -> BwrapSandbox（基于 bubblewrap）
    Windows -> MXC ProcessContainer
    其他系统 -> None（不支持沙箱）
    """
    system = platform.system()
    if system == "Darwin":
        from .seatbelt import SeatbeltSandbox
        return SeatbeltSandbox()
    elif system == "Linux":
        from .bwrap import BwrapSandbox
        return BwrapSandbox()
    elif system == "Windows":
        from .windows import WindowsSandbox
        return WindowsSandbox()
    return None
