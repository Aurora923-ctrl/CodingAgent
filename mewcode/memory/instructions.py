from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

MAX_INCLUDE_DEPTH = 5
_RULE_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


# ---------------------------------------------------------------------------
# @ 引用指令格式
# ---------------------------------------------------------------------------
# 支持以下格式：
#   @./relative/path  @../relative/path  @~/home/path  @/absolute/path
# 其他 @-token（如 @username）被忽略，不视为引用指令。


def _parse_include(trimmed: str) -> str:
    """解析一行文本，提取 @ 引用路径。

    支持 @./path @../path @~/path @/path 语法。
    返回空字符串表示该行不是引用指令。
    """
    if not trimmed.startswith("@") or trimmed.startswith("@@"):
        return ""
    rest = trimmed[1:]
    if not rest:
        return ""
    if " " in rest or "\t" in rest:
        return ""
    if rest.startswith("./") or rest.startswith("../") or rest.startswith("~/") or rest.startswith("/"):
        return rest
    return ""


def _resolve_include(path: str, base_dir: Path) -> Path:
    """将 include 路径解析为绝对路径。

    ~/ 展开为 home，相对路径基于 base_dir 解析。
    """
    if path.startswith("~/"):
        return Path.home() / path[2:]
    if os.path.isabs(path):
        return Path(path)
    return base_dir / path


def process_includes(
    content: str,
    base_dir: Path,
    project_root: Path,
    depth: int = 0,
    seen: set[str] | None = None,
) -> str:
    """展开 @ 引用指令。

    - 循环检测：通过 seen 集合记录已包含文件的绝对路径，防止 A→B→A 无限递归
    - 代码块跳过：``` 围栏代码块内的 @ 引用不展开
    - 深度限制：最多递归 MAX_INCLUDE_DEPTH 层
    """
    if depth > MAX_INCLUDE_DEPTH:
        return content

    if seen is None:
        seen = set()

    lines = content.split("\n")
    result: list[str] = []
    in_code = False  # 追踪是否处于 ``` 围栏代码块内

    for line in lines:
        stripped = line.strip()

        # 检测围栏代码块边界
        if stripped.startswith("```"):
            in_code = not in_code
            result.append(line)
            continue

        # 代码块内不展开 include 指令
        if not in_code:
            include_path = _parse_include(stripped)
            if include_path:
                resolved = _resolve_include(include_path, base_dir)
                try:
                    abs_str = str(resolved.resolve())
                except OSError:
                    result.append(line)
                    continue

                # 循环检测：已包含过的文件跳过
                if abs_str in seen:
                    result.append(line)
                    continue

                if not resolved.exists() or not resolved.is_file():
                    result.append("<!-- @ skipped: file not found -->")
                    continue

                try:
                    included = resolved.read_text(encoding="utf-8")
                except OSError:
                    result.append(line)
                    continue

                seen.add(abs_str)
                result.append(f"<!-- included from {include_path} -->")
                result.append(
                    process_includes(
                        included, resolved.parent, project_root, depth + 1, seen
                    )
                )
                continue

        result.append(line)

    return "\n".join(result)


def _find_git_root(start: Path) -> Path | None:
    """从 start 向上查找 .git 目录，返回 git 仓库根目录。"""
    cur = start.resolve()
    while True:
        if (cur / ".git").exists():
            return cur
        parent = cur.parent
        if parent == cur:
            return None
        cur = parent


def _project_instruction_dirs(work_dir: Path) -> list[Path]:
    """返回从 git root 到 work_dir 的所有目录。

    如果 work_dir 不在 git 仓库内，只返回 [work_dir]。
    """
    abs_dir = work_dir.resolve()
    root = _find_git_root(abs_dir)
    if root is None:
        return [abs_dir]

    dirs: list[Path] = []
    cur = abs_dir
    while True:
        dirs.insert(0, cur)
        if cur == root:
            break
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return dirs


def load_instructions(project_root: str) -> str:
    """发现并拼接项目和用户指令文件。

    发现顺序（低优先级在前，高优先级在后）：
    1. 用户全局：~/.mewcode/MEWCODE.md, ~/.mewcode/AGENTS.md
    2. 项目目录链：从 git root 到 workDir，每个目录的 MEWCODE.md、AGENTS.md
       和 .mewcode/MEWCODE.md
    3. workDir/MEWCODE.local.md（本地覆盖）
    """
    root = Path(project_root).resolve()
    home = Path.home()
    seen: set[str] = set()  # 用于文件去重
    sources: list[tuple[str, str]] = []  # (label, content)

    def _add(path: Path) -> None:
        """尝试加载一个指令文件，处理 include 展开。"""
        try:
            abs_path = path.resolve()
            abs_str = str(abs_path)
        except OSError:
            return
        if abs_str in seen:
            return
        if not abs_path.exists() or not abs_path.is_file():
            return
        try:
            data = abs_path.read_text(encoding="utf-8")
        except OSError:
            return
        seen.add(abs_str)
        # 每个文件独立的 include seen 集合，但共享全局文件去重
        include_seen: set[str] = {abs_str}
        content = process_includes(data, abs_path.parent, root, 0, include_seen)

        # 生成标签：尽量用相对路径
        try:
            label = str(abs_path.relative_to(root))
        except ValueError:
            label = abs_str
        sources.append((label, content.rstrip("\n")))

    # 1. 用户全局
    _add(home / ".mewcode" / "MEWCODE.md")
    _add(home / ".mewcode" / "AGENTS.md")

    # 2. 项目目录链
    for d in _project_instruction_dirs(root):
        _add(d / "MEWCODE.md")
        _add(d / "AGENTS.md")
        # .mewcode/ 下的同名文件：想让指令进 .gitignore 的项目放这里
        _add(d / ".mewcode" / "MEWCODE.md")

    # 3. 本地覆盖
    _add(root / "MEWCODE.local.md")

    # 4. 无路径条件的全局/项目 rules（.mewcode/rules/*.md 未声明 paths 时默认加载）
    for rules_dir in (home / ".mewcode" / "rules", root / ".mewcode" / "rules"):
        if not rules_dir.is_dir():
            continue
        for rule_file in sorted(rules_dir.glob("*.md")):
            try:
                raw = rule_file.read_text(encoding="utf-8")
            except OSError:
                continue
            patterns, body = _parse_rule_frontmatter(raw)
            if patterns:
                # 带 paths 条件的规则留给 DynamicInstructionTracker 按需注入
                continue
            if body.strip():
                _add(rule_file)

    if not sources:
        return ""

    parts = [f"Contents of {label}:\n\n{content}" for label, content in sources]
    return "\n\n---\n\n".join(parts)


# ---------------------------------------------------------------------------
# 按路径触发的规则（Path-scoped Rules）+ 子目录 MEWCODE.md 懒加载
# ---------------------------------------------------------------------------


@dataclass
class PathRule:
    path: str
    patterns: list[str]
    content: str


def _parse_rule_frontmatter(raw: str) -> tuple[list[str], str]:
    """解析规则文件 frontmatter 中的 paths 列表，返回 (patterns, body)。"""
    m = _RULE_FRONTMATTER_RE.match(raw)
    if not m:
        return [], raw

    fm_block = m.group(1)
    body = raw[m.end():].strip()
    patterns: list[str] = []
    in_paths_list = False

    for line in fm_block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("paths:"):
            rest = stripped[len("paths:"):].strip()
            if rest.startswith("[") and rest.endswith("]"):
                inner = rest[1:-1]
                for item in inner.split(","):
                    cleaned = item.strip().strip('"').strip("'")
                    if cleaned:
                        patterns.append(cleaned)
                in_paths_list = False
            elif rest:
                cleaned = rest.strip('"').strip("'")
                if cleaned:
                    patterns.append(cleaned)
                in_paths_list = False
            else:
                in_paths_list = True
            continue

        if in_paths_list:
            if stripped.startswith("- "):
                cleaned = stripped[2:].strip().strip('"').strip("'")
                if cleaned:
                    patterns.append(cleaned)
            else:
                in_paths_list = False

    return patterns, body


def _glob_match_posix(rel_posix: str, pattern: str) -> bool:
    """支持 `**` 的 POSIX 路径通配符匹配。"""
    pat = pattern.replace("\\", "/").lstrip("./")
    if fnmatch.fnmatch(rel_posix, pat):
        return True
    # 处理 `dir/**` 匹配 `dir/a.py` 与 `dir/sub/a.py`
    if "/**" in pat:
        prefix = pat.split("/**", 1)[0]
        if rel_posix == prefix or rel_posix.startswith(prefix + "/"):
            return True
    if pat.startswith("**/"):
        tail = pat[3:]
        if fnmatch.fnmatch(rel_posix, tail) or fnmatch.fnmatch(
            rel_posix.rsplit("/", 1)[-1], tail
        ):
            return True
    return False


def load_path_rules(project_root: str) -> list[PathRule]:
    """加载所有带 paths 条件的规则文件（~/.mewcode/rules/*.md 与 <project>/.mewcode/rules/*.md）。"""
    root = Path(project_root).resolve()
    home = Path.home()
    rules: list[PathRule] = []
    seen: set[str] = set()

    for rules_dir in (home / ".mewcode" / "rules", root / ".mewcode" / "rules"):
        if not rules_dir.is_dir():
            continue
        for rule_file in sorted(rules_dir.glob("*.md")):
            try:
                abs_str = str(rule_file.resolve())
            except OSError:
                continue
            if abs_str in seen:
                continue
            seen.add(abs_str)
            try:
                raw = rule_file.read_text(encoding="utf-8")
            except OSError:
                continue
            patterns, body = _parse_rule_frontmatter(raw)
            if not patterns or not body:
                continue
            expanded = process_includes(body, rule_file.parent, root, 0, {abs_str})
            rules.append(PathRule(path=abs_str, patterns=patterns, content=expanded))
    return rules


class DynamicInstructionTracker:
    """追踪会话中按文件访问动态触发的规则与子目录 MEWCODE.md。"""

    def __init__(self, project_root: str) -> None:
        self._root = Path(project_root).resolve()
        self._path_rules = load_path_rules(project_root)
        self._initial_dirs: set[str] = {
            str(d.resolve()) for d in _project_instruction_dirs(self._root)
        }
        self._loaded_dirs: set[str] = set(self._initial_dirs)
        self._injected_rules: set[str] = set()

    def reset(self) -> None:
        """压缩清空上下文后重置已注入记录，允许后续再次按需触发。"""
        self._loaded_dirs = set(self._initial_dirs)
        self._injected_rules.clear()

    def on_file_access(self, file_path: str) -> list[str]:
        """在工具读/改 `file_path` 时调用，返回新命中的规则或子目录指令文本列表。"""
        if not file_path:
            return []
        try:
            p = Path(file_path)
            if not p.is_absolute():
                p = self._root / p
            resolved = p.resolve()
        except OSError:
            return []

        try:
            rel_posix = resolved.relative_to(self._root).as_posix()
        except ValueError:
            rel_posix = resolved.as_posix()

        injected: list[str] = []

        # 1) 按路径条件匹配的 rules
        for rule in self._path_rules:
            if rule.path in self._injected_rules:
                continue
            if any(_glob_match_posix(rel_posix, pat) for pat in rule.patterns):
                self._injected_rules.add(rule.path)
                rule_name = Path(rule.path).name
                injected.append(
                    f"# Path-Scoped Rule ({rule_name} matched `{rel_posix}`)\n\n"
                    + rule.content
                )

        # 2) 子目录 MEWCODE.md / AGENTS.md 懒加载（仅限 project_root 内部的未加载子目录）
        cur = resolved.parent if resolved.is_file() or not resolved.exists() else resolved
        dirs_to_check: list[Path] = []
        while True:
            try:
                cur.relative_to(self._root)
            except ValueError:
                break
            cur_str = str(cur)
            if cur_str in self._loaded_dirs:
                break
            dirs_to_check.insert(0, cur)
            if cur == self._root or cur.parent == cur:
                break
            cur = cur.parent

        for d in dirs_to_check:
            self._loaded_dirs.add(str(d))
            for candidate in (d / "MEWCODE.md", d / "AGENTS.md", d / ".mewcode" / "MEWCODE.md"):
                if not candidate.is_file():
                    continue
                try:
                    raw = candidate.read_text(encoding="utf-8")
                    abs_str = str(candidate.resolve())
                except OSError:
                    continue
                expanded = process_includes(raw, candidate.parent, self._root, 0, {abs_str}).strip()
                if expanded:
                    try:
                        label = str(candidate.relative_to(self._root))
                    except ValueError:
                        label = abs_str
                    injected.append(
                        f"# Directory Instructions ({label})\n\n{expanded}"
                    )

        return injected

