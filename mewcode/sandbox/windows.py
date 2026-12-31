"""Native Windows OS sandbox adapter backed by Microsoft's MXC executor."""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

from mewcode.sandbox import (
    Sandbox,
    SandboxConfig,
    SandboxLaunch,
    SandboxUnavailableError,
)


class WindowsSandbox(Sandbox):
    """Translate the shared sandbox intent into an MXC ProcessContainer request."""

    def __init__(self, executable: str | None = None) -> None:
        self.executable = executable or os.environ.get("MEWCODE_MXC_EXECUTABLE") or shutil.which("wxc-exec.exe")
        self.availability_error: str | None = None
        self.signature_verified = False
        self._probe_result: dict | None = None

    def _verify_signature(self) -> bool:
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        powershell = Path(system_root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        if not powershell.is_file():
            self.availability_error = "Windows PowerShell is unavailable for MXC signature verification"
            return False
        script = (
            "$p=[Console]::In.ReadLine(); $s=Get-AuthenticodeSignature -LiteralPath $p; "
            "$n=$s.SignerCertificate.GetNameInfo(" 
            "[System.Security.Cryptography.X509Certificates.X509NameType]::SimpleName,$false); "
            "Write-Output $s.Status; Write-Output $n; "
            "if($s.Status -eq 'Valid' -and $n -eq 'Microsoft Corporation'){exit 0}; exit 1"
        )
        try:
            env = os.environ.copy()
            module_path = Path(system_root) / "System32" / "WindowsPowerShell" / "v1.0" / "Modules"
            env["PSModulePath"] = os.pathsep.join(filter(None, [env.get("PSModulePath", ""), str(module_path)]))
            result = subprocess.run(
                [str(powershell), "-NoProfile", "-NonInteractive", "-Command", script],
                input=f"{self.executable}\n", capture_output=True, text=True, timeout=8, check=False, env=env,
            )
            self.signature_verified = result.returncode == 0
            if not self.signature_verified:
                detail = (result.stdout or result.stderr).strip()
                self.availability_error = "MXC executor must have a valid Microsoft Authenticode signature"
                if detail:
                    self.availability_error += f" ({detail})"
            return self.signature_verified
        except Exception as exc:
            self.availability_error = f"MXC signature verification failed ({type(exc).__name__})"
            return False

    def _probe(self) -> dict | None:
        if self._probe_result is not None:
            return self._probe_result
        if not self.executable or not Path(self.executable).is_file():
            self.availability_error = (
                "MXC executor not found; install the signed wxc-exec.exe and set "
                "MEWCODE_MXC_EXECUTABLE or add it to PATH"
            )
            return None
        try:
            if not self._verify_signature():
                return None
            result = subprocess.run(
                [self.executable, "--probe"], capture_output=True, text=True, timeout=8, check=False
            )
            if result.returncode != 0:
                raise RuntimeError(result.stderr.strip() or f"probe exited {result.returncode}")
            data = json.loads(result.stdout)
            probes = data.get("probes", {})
            if data.get("tier") != "base-container" or not probes.get("baseContainerApiPresent"):
                raise RuntimeError("native ProcessContainer is unavailable on this Windows build")
            if data.get("needsDaclAugmentation"):
                raise RuntimeError("MXC requires host ACL changes; refusing automatic setup")
            if data.get("warnings"):
                raise RuntimeError("MXC probe reported warnings")
            self._probe_result = data
            self.availability_error = None
            return data
        except Exception as exc:
            self.availability_error = f"MXC ProcessContainer probe failed ({type(exc).__name__})"
            return None

    def available(self) -> bool:
        return self._probe() is not None

    def prepare(self, command: str, config: SandboxConfig, *, cwd: str | None = None) -> SandboxLaunch:
        if not self.available():
            raise SandboxUnavailableError(f"MXC ProcessContainer is unavailable: {self.availability_error}")
        assert self.executable
        path_entries = [entry.strip('"') for entry in os.environ.get("PATH", "").split(os.pathsep) if entry.strip()]
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        shell = str(Path(system_root) / "System32" / "cmd.exe")
        command_line = f'{subprocess.list2cmdline([shell])} /d /s /c "{command}"'
        readonly_paths = list(dict.fromkeys([*config.allow_readonly, *path_entries]))
        readonly_paths = [str(Path(path).resolve()) for path in readonly_paths if Path(path).exists()]
        writable_paths = [str(Path(path).resolve()) for path in config.allow_write]
        denied_paths = list(dict.fromkeys(
            str(Path(path).resolve()) for path in [*config.deny_write, *config.deny_paths]
        ))
        temp_dir = Path(writable_paths[0]) / ".mewcode" / "sandbox-temp" if writable_paths else None
        if temp_dir:
            temp_dir.mkdir(parents=True, exist_ok=True)
        env = [
            f"PATH={os.pathsep.join(path_entries)}",
            f"SYSTEMROOT={system_root}",
            f"WINDIR={system_root}",
            f"LOCALAPPDATA={os.environ.get('LOCALAPPDATA', '')}",
        ]
        if temp_dir:
            env.extend([f"TEMP={temp_dir}", f"TMP={temp_dir}"])
        document = {
            "$schema": "https://raw.githubusercontent.com/microsoft/mxc/v1.1.0/schemas/stable/mxc-config.schema.1.0.0.json",
            "version": "1.0.0",
            "containerId": f"mewcode-{uuid.uuid4().hex}",
            "containment": "processcontainer",
            "process": {
                "commandLine": command_line,
                **({"cwd": str(Path(cwd).resolve())} if cwd else {}),
                "env": env,
                "inheritDefaultEnv": False,
            },
            "filesystem": {
                "readwritePaths": writable_paths,
                "readonlyPaths": readonly_paths,
                "deniedPaths": denied_paths,
            },
            "network": {
                "egress": {"default": "allow" if config.network_enabled else "deny"},
                "ingress": {
                    "default": "deny",
                    "hostLoopback": "allow" if config.network_enabled else "deny",
                },
            },
            "ui": {"disable": False},
        }
        encoded = base64.b64encode(json.dumps(document, separators=(",", ":")).encode()).decode("ascii")
        args = ("--config-base64", encoded)
        invocation = subprocess.list2cmdline([self.executable, *args])
        if len(invocation) > 32700:
            raise SandboxUnavailableError("MXC sandbox policy exceeds the Windows command-line size limit")
        return SandboxLaunch(self.executable, args)

    def wrap(self, command: str, config: SandboxConfig) -> str:
        launch = self.prepare(command, config)
        return subprocess.list2cmdline([launch.executable, *launch.args])
