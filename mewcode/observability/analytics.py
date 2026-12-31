"""DuckDB 分析层：用 SQL 直接扫描 trace.jsonl 做聚合分析。

DuckDB 是嵌入式列式数据库，无需独立服务进程。为避免不同会话 attributes
字段集合不一致导致 STRUCT 推断冲突，这里读取时强制把 attributes/events 当作
JSON，再用 json_extract 系列函数提取指标，缺失字段返回 NULL，聚合时自动忽略。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb

# 显式列定义：固定结构，嵌套对象统一为 JSON，保证跨会话 schema 一致
_COLUMNS_SQL = (
    "{"
    "span_id: 'VARCHAR', trace_id: 'VARCHAR', parent_span_id: 'VARCHAR', "
    "name: 'VARCHAR', kind: 'VARCHAR', start_time_unix_ns: 'BIGINT', "
    "end_time_unix_ns: 'BIGINT', duration_ms: 'DOUBLE', status: 'VARCHAR', "
    "status_message: 'VARCHAR', attributes: 'JSON', events: 'JSON'"
    "}"
)


class TraceAnalytics:
    """对一个或多个 trace.jsonl 做 SQL 聚合的连接封装。

    构造参数可任意混合：trace.jsonl 文件、会话目录、traces 根目录。
    """

    def __init__(self, *paths: str | Path) -> None:
        self._files = self._resolve_files(paths)
        if not self._files:
            raise FileNotFoundError(
                f"未在给定路径找到 trace.jsonl：{paths}"
            )
        self._con = duckdb.connect()
        path_list = self._sql_path_list(self._files)
        self._con.execute(
            f"CREATE VIEW spans AS "
            f"SELECT * FROM read_ndjson({path_list}, columns={_COLUMNS_SQL})"
        )

    @staticmethod
    def _sql_path_list(files: list[Path]) -> str:
        # 正斜杠避免转义，单引号双写防止路径含引号破坏 SQL
        quoted = ", ".join(
            "'" + p.as_posix().replace("'", "''") + "'" for p in files
        )
        return f"[{quoted}]"

    # ------------------------------------------------------------------
    # 路径解析与生命周期
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_files(paths: tuple[str | Path, ...]) -> list[Path]:
        resolved: set[Path] = set()
        for raw in paths:
            path = Path(raw).expanduser().resolve()
            if path.is_file():
                if path.name == "trace.jsonl":
                    resolved.add(path)
            elif path.is_dir():
                resolved.update(path.rglob("trace.jsonl"))
        return sorted(resolved)

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> TraceAnalytics:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _query(self, sql: str) -> list[dict[str, Any]]:
        cur = self._con.execute(sql)
        columns = [desc[0] for desc in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # 预置查询
    # ------------------------------------------------------------------

    def tool_failure_rate(self) -> list[dict[str, Any]]:
        """按工具名下钻：调用次数、失败次数、平均耗时、失败率。"""
        return self._query(
            """
            SELECT json_extract_string(attributes, 'tool.name') AS tool_name,
                   count(*)                                      AS calls,
                   coalesce(sum(CAST(json_extract(attributes, 'tool.is_error') AS INTEGER)), 0)
                       AS failures,
                   count(*) FILTER (WHERE json_extract_string(attributes, 'tool.outcome') = 'succeeded') AS succeeded,
                   count(*) FILTER (WHERE json_extract_string(attributes, 'tool.outcome') = 'not_started') AS not_started,
                   count(*) FILTER (WHERE json_extract_string(attributes, 'tool.outcome') = 'failed') AS failed,
                   count(*) FILTER (WHERE json_extract_string(attributes, 'tool.outcome') = 'unknown') AS unknown,
                   count(*) FILTER (WHERE json_extract(attributes, 'tool.interrupted') = TRUE) AS interrupted,
                   count(*) FILTER (WHERE json_extract_string(attributes, 'tool.outcome') IS NULL
                       AND coalesce(json_extract(attributes, 'tool.interrupted') = TRUE, FALSE) = FALSE) AS legacy,
                   round(avg(duration_ms), 2)                    AS avg_duration_ms,
                   round(
                       100.0 * coalesce(sum(
                           CAST(json_extract(attributes, 'tool.is_error') AS INTEGER)
                       ), 0) / count(*), 2
                   )                                             AS failure_rate_pct
            FROM spans
            WHERE kind = 'tool'
              AND json_extract_string(attributes, 'tool.name') IS NOT NULL
            GROUP BY tool_name
            ORDER BY failures DESC, calls DESC
            """
        )

    def llm_summary(self) -> dict[str, Any]:
        """LLM 调用汇总：次数、token、成本、平均耗时、平均 TTFT。"""
        rows = self._query(
            """
            SELECT count(*) AS calls,
                   sum(CAST(json_extract(attributes, 'gen_ai.usage.input_tokens')
                       AS BIGINT))  AS input_tokens,
                   sum(CAST(json_extract(attributes, 'gen_ai.usage.output_tokens')
                       AS BIGINT))  AS output_tokens,
                   round(sum(CAST(json_extract(attributes, 'gen_ai.cost_usd')
                       AS DOUBLE)), 6) AS cost_usd,
                   round(avg(duration_ms), 2) AS avg_duration_ms,
                   round(avg(CAST(json_extract(attributes,
                       'gen_ai.time_to_first_token_ms') AS DOUBLE)), 2)
                       AS avg_ttft_ms,
                   sum(CASE WHEN status = 'error' THEN 1 ELSE 0 END)
                       AS error_calls
            FROM spans
            WHERE kind = 'llm'
            """
        )
        return rows[0]

    def session_summary(self) -> list[dict[str, Any]]:
        """每个会话的轮次、token、工具调用、成本与状态。"""
        return self._query(
            """
            SELECT json_extract_string(attributes, 'session.id') AS session_id,
                   CAST(json_extract(attributes, 'session.turns') AS INTEGER)
                       AS turns,
                   CAST(json_extract(attributes,
                       'session.total_input_tokens') AS BIGINT) AS input_tokens,
                   CAST(json_extract(attributes,
                       'session.total_output_tokens') AS BIGINT) AS output_tokens,
                   CAST(json_extract(attributes,
                       'session.total_tool_calls') AS INTEGER) AS tool_calls,
                   round(duration_ms, 2) AS duration_ms,
                   status,
                   round(CAST(json_extract(attributes,
                       'session.total_cost_usd') AS DOUBLE), 6) AS cost_usd
            FROM spans
            WHERE kind = 'session'
            ORDER BY session_id
            """
        )

    def compact_summary(self) -> dict[str, Any]:
        """压缩次数与压缩前平均 token。"""
        rows = self._query(
            """
            SELECT count(*) AS compactions,
                   round(avg(CAST(json_extract(attributes,
                       'compact.before_tokens') AS BIGINT)), 1)
                       AS avg_before_tokens,
                   sum(CASE WHEN status = 'error' THEN 1 ELSE 0 END)
                       AS error_compactions
            FROM spans
            WHERE kind = 'compact'
            """
        )
        return rows[0]

    def overall_metrics(self) -> dict[str, Any]:
        """跨会话北极星指标的聚合基础数据。"""
        rows = self._query(
            """
            WITH sess AS (
                SELECT * FROM spans WHERE kind = 'session'
            ),
            tools AS (
                SELECT count(*) AS calls,
                       sum(CAST(json_extract(attributes, 'tool.is_error')
                           AS INTEGER)) AS failures,
                       count(*) FILTER (WHERE json_extract_string(attributes, 'tool.outcome') = 'succeeded') AS succeeded,
                       count(*) FILTER (WHERE json_extract_string(attributes, 'tool.outcome') = 'not_started') AS not_started,
                       count(*) FILTER (WHERE json_extract_string(attributes, 'tool.outcome') = 'failed') AS failed,
                       count(*) FILTER (WHERE json_extract_string(attributes, 'tool.outcome') = 'unknown') AS unknown,
                       count(*) FILTER (WHERE json_extract(attributes, 'tool.interrupted') = TRUE) AS interrupted,
                       count(*) FILTER (WHERE json_extract_string(attributes, 'tool.outcome') IS NULL
                           AND coalesce(json_extract(attributes, 'tool.interrupted') = TRUE, FALSE) = FALSE) AS legacy
                FROM spans
                WHERE kind = 'tool'
                  AND json_extract_string(attributes, 'tool.name') IS NOT NULL
            )
            SELECT (SELECT count(*) FROM sess)                       AS session_count,
                   (SELECT coalesce(avg(CAST(json_extract(attributes,
                       'session.turns') AS DOUBLE)), 0) FROM sess)   AS avg_turns,
                   (SELECT coalesce(round(avg(duration_ms), 2), 0)
                       FROM sess)                                    AS avg_session_duration_ms,
                   (SELECT coalesce(round(sum(CAST(json_extract(attributes,
                       'session.total_cost_usd') AS DOUBLE)), 6), 0)
                       FROM sess)                                    AS total_cost_usd,
                   (SELECT coalesce(calls, 0) FROM tools)            AS tool_calls,
                   (SELECT coalesce(failures, 0) FROM tools)         AS tool_failures,
                   (SELECT coalesce(succeeded, 0) FROM tools)        AS tool_succeeded,
                   (SELECT coalesce(not_started, 0) FROM tools)      AS tool_not_started,
                   (SELECT coalesce(failed, 0) FROM tools)           AS tool_failed,
                   (SELECT coalesce(unknown, 0) FROM tools)          AS tool_unknown,
                   (SELECT coalesce(interrupted, 0) FROM tools)       AS tool_interrupted,
                   (SELECT coalesce(legacy, 0) FROM tools)           AS tool_legacy
            """
        )
        return rows[0]
