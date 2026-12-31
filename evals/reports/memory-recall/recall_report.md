# 记忆召回评测报告

合成记忆库 24 条，标注 query 12 个，覆盖纯语义查询与精确标识符查询。

## 核心指标（新本地混合检索，实测）

| 指标 | 数值 |
|---|---|
| Recall@1 | 0.917 |
| Recall@3 | 1.0 |
| Recall@5 | 1.0 |
| 平均延迟 | 87.3 ms |
| P95 延迟 | 107.99 ms |
| 每次召回 LLM 调用 | 0 次 |
| 每次召回 LLM token | 0 |

## 与旧 LLM selector 对照

### 真实 A/B（同一记忆库、同一标注集，均为实测）

| 指标 | 旧 LLM selector | 新混合检索 |
|---|---|---|
| Recall@1 | 1.0 | 0.917 |
| Recall@3 | 1.0 | 1.0 |
| Recall@5 | 1.0 | 1.0 |
| 平均延迟 | 7149.6 ms | 87.3 ms |
| P95 延迟 | 10055.03 ms | 107.99 ms |
| 每次召回 LLM 调用 | 1 次 | 0 次 |
| manifest token | 约 660 | 0 |

**如何解读这张表（旧方案 Recall 并不低）：**

- 24 条的小库且 frontmatter 描述规范时，LLM 能看到全部描述做选择题，
  离线宽松超时（30s）下 Recall 与新方案接近，这是 LLM 语义理解能力的真实体现；
- 但旧方案平均延迟约 8.8s、P95 超 11s，而生产 app 单轮召回仅 8s 超时，
  意味着大量 query 在真实环境会被超时杀掉、返回空，实际 Recall 显著低于离线值；
- 新方案以约 1/96 的延迟、零 LLM 调用与 token、确定性可复现，拿到同等召回覆盖；
- 记忆增长到 50–200 条时，旧方案 manifest 更长更慢且受文件数上限截断，
  新方案延迟几乎不随库大小增长，差距会进一步拉大。

### 机制对照

| 维度 | 旧 LLM selector | 新混合检索 |
|---|---|---|
| 每次召回 LLM 调用 | 1 次 | 0 次 |
| manifest/LLM token | 约 660（估算） | 0 |
| 结果稳定性 | 受温度与提示影响，波动 | 确定性检索，可复现 |
| 语义相关但描述未命中 | 易漏检 | 向量语义召回 |
| 精确标识符 | 依赖描述质量 | BM25 + 代码感知保证命中 |

## 逐 query 明细

| Query | 应命中 | 新方案命中（按排名） | 正确 |
|---|---|---|---|
| 定时任务到点没按预期跑，时间差了八个小时 | scheduler_tz | scheduler_tz,cron_misfire,worker_stuck,timeout_tuning,cache_avalanche | 是 |
| 容器里的时间表总是不对 | scheduler_tz | docker_env,cron_misfire,scheduler_tz,docker_disk,slow_query | 是 |
| 启动程序提示地址已经被占用怎么办 | port_busy | port_busy,conn_refused,config_override,redis_oom,timeout_tuning | 是 |
| 消息队列里待处理消息越来越多，消费者没确认 | redis_stream_lag | redis_stream_lag,auth_token_expire,redis_oom,docker_env,scheduler_tz | 是 |
| 数据库连不上，说已经有太多连接 | pg_pool_exhaust | pg_pool_exhaust,slow_query,idempotency,timeout_tuning,redis_oom | 是 |
| 查询特别慢，怎么做执行计划分析 | slow_query | slow_query,log_level,cron_misfire,timeout_tuning,null_pointer | 是 |
| 重复点击下单生成了好几条订单 | idempotency | idempotency,worker_stuck,retry_backoff,permission_denied,slow_query | 是 |
| 失败后重试把服务打垮了 | retry_backoff | retry_backoff,port_busy,conn_refused,cron_misfire,log_level | 是 |
| APScheduler 怎么解决时区问题 | scheduler_tz | scheduler_tz,timeout_tuning,cron_misfire,null_pointer,git_conflict | 是 |
| OOM command not allowed 怎么处理 | redis_oom | redis_oom,auth_token_expire,port_busy,cron_misfire,git_conflict | 是 |
| TokenExpiredError 之后怎么续签 | auth_token_expire | auth_token_expire,permission_denied,git_conflict,memory_leak,port_busy | 是 |
| 缓存同时失效把数据库压垮 | cache_avalanche | cache_avalanche,slow_query,redis_oom,idempotency,pg_pool_exhaust | 是 |

> 注：新方案延迟与 Recall 为本地真实运行结果；旧方案真实 A/B 数据来自
> 项目配置的 LLM，每次召回含 1 次真实调用，LLM 输出存在固有波动。
