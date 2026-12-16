# NexusFlow 知识库服务改造交付报告

2026-12-16 · ragdemo 基线 `6a3f353` · NexusFlow 只读参照 `4b5de68`

交付复核时 NexusFlow HEAD 已推进到 `9179136`。相对开工基线，Go 客户端、workflow-and-stream-spec.md 和初始 SQL 迁移均无差异。上游集成规范是未跟踪文件，本次直接按工作区文件核对，交付时 SHA-256 为 `884e3b1d7f6731da55223d5479f8af7df6c4b0311ed30822b8a5f7dafcd7ee24`。

已实现内部 v1 的 12 个业务接口和存活探针。本次交付仅涉及 ragdemo，未进行生产部署。NexusFlow 业务接入另行确认。原有 `data/README.txt` 删除状态、`.openidea/` 和 `docs/design/` 保留。

## 文档删除专项整改（基于 d34fca5）

据 NexusFlow 独立验收反馈，首版 391 项测试和 Go 客户端契约验证通过。额外验收发现，变更 Embedding 模型或丢失 `signature.json` 后，在重建前删除两份文档中的一份，会使整个库持续返回 `KB_BUSY`。

**根因**。删除先提交文档墓碑和库的 `cleaning` 标记，再复制旧索引中保留文档的向量。旧代签名校验失败后，删除返回 503，重试仍读取同一失效索引。导入、重建和检索受清理标记保护，原先整库删除也被阻止。清理只在成功路径执行，失败会遗留新建的索引目录。

**修复**。旧代有效时继续复制向量。启动对账发现索引失效，或删除时旧代校验、读取失败，则排除墓碑对应的文档，仅用其余文档的生效修订和库切片配置重建。没有保留文档时直接清空索引指针。新代指针、删除目标的失效状态和剩余切片数在同一事务内提交。无论成功或失败，都按数据库已提交的指针和任务记录回收无效目录，保留恢复所需源文件。清理完成后解除写入和检索限制。内部协议、数据库结构和独立版均未改动。

**已卡住的库如何恢复**。升级并重启服务，使用原工作空间、文档路径和原 `Idempotency-Key` 重试 DELETE，无需手工改库、清除墓碑或先调用 rebuild。回退重建同步执行，会增加删除耗时和向量调用量。若保留源文件缺失、模型服务不可用或磁盘清理失败，仍会返回 `503 CLEANUP_FAILED`。排除故障后可继续重试，期间墓碑持续生效。只有业务明确要永久删除整个库时才调用整库 DELETE，该操作可接管未完成的文档清理，无需重建。

**新增回归**。在 `tests/test_internal.py` 增加 5 项测试。

| 用例 | 覆盖范围 |
| --- | --- |
| `test_invalid_delete_changed_model` | 更换模型后删除、重启幂等、再次重建及整库删除 |
| `test_invalid_delete_missing_signature` | 启动前移除签名，检查保留文档 rev#2、文件名、标题、正文和浏览、检索、调试候选的引用一致性 |
| `test_invalid_delete_live_signature` | 服务运行中丢失签名，清理复制失败的新代并重建 |
| `test_invalid_delete_retry` | 连续三次注入快照失败，墓碑有效、索引目录数不增长，重启后原键恢复 |
| `test_invalid_delete_whole_library` | 重建失败后重启，整库删除接管清理，再重启验证幂等和目录回收 |

**跨版本验证**。分别在两份临时卷上模拟模型变更和签名缺失。用 `d34fca5` 代码连续删除两次都返回 503，随后重建、检索和整库删除均返回 409。修复版重新打开这两份卷，原键重试均成功，保留文档修订及引用校验通过，每库只剩一个索引代。

**本次实测**。下节 T 通过 25 项。E 使用回环模型桩，3 份文档、3 个切片，导入耗时 510 ms，并发 2 检索 30 次，错误 0，P50 为 22.48 ms，P95 为 25.29 ms。峰值 RSS 211.9 MiB。R 运行 27 个脚本，原有 391 项和新增 5 项共 396 项全部通过，退出码 0。另在临时卷上验证，索引正常时删除一份文档、运行中签名丢失时删除最后一份文档，均未调用 Embedding。后者返回空库 ready 状态，无索引目录残留。

## 如何复跑

在 ragdemo 根目录使用锁文件安装好的 Python 3.12 虚拟环境。首次安装可执行 `uv sync --locked`。不要开启 Python 的 -O 优化，以免关闭断言。

```bash
# T，25 组纯断言，自动创建临时 RAG_HOME 和独立数据卷
.venv/bin/python tests/test_internal.py

# E，自动启动回环模型桩、独立 HTTP 子进程和临时卷，验证并打印 JSON 基线
.venv/bin/python scripts/verify_nexusflow.py

# R，复制当前源码、测试和文档到临时目录，调用现有 tests/run_all.py
.venv/bin/python scripts/verify_nexusflow.py --regression
```

R 需要 Git 工作区。原有 test_questions 依赖仓库自带的 30 道评测题，脚本只从 HEAD 提取该固定测试文件。现用 .env、数据库、kbs 和用户资料均不复制。所有自动验收使用本机桩和合成资料，无需业务令牌或供应商密钥。

供外部客户端单独验收时，在同一个 shell 中执行以下命令。令牌随机生成且仅用于本轮回环测试。--seed 应在临时服务显示已就绪后执行一次。测试结束请停止该进程，让它回收临时卷。

```bash
export NEXUSFLOW_DEMO_TOKEN="$(openssl rand -hex 32)"
.venv/bin/python scripts/verify_nexusflow.py --serve --port 18081 &
demo_pid=$!
# 等待“已就绪”
.venv/bin/python scripts/verify_nexusflow.py --seed --port 18081
curl -fsS http://127.0.0.1:18081/internal/v1/kb/retrieve \
  -H "X-Internal-Token: $NEXUSFLOW_DEMO_TOKEN" \
  -H 'X-Workspace-Id: ws_a' -H 'X-Trace-Id: req_demo' \
  -H 'Content-Type: application/json' \
  -d '{"workspace_id":"ws_a","kb_ids":["kb_manual","kb_faq"],"query":"标准版支持几天退货？","top_k":4,"score_threshold":0.65}'
# 完成所有外部测试后
kill -INT "$demo_pid"
wait "$demo_pid"
unset NEXUSFLOW_DEMO_TOKEN
```

样例包含 ws_a 的 kb_manual 和 kb_faq、ws_b 的同号 kb_manual。传给 Go 的 baseURL 为 `http://127.0.0.1:18081`，使用当前测试令牌。ws_a 双库查询应返回两条引用，ws_b 同一双库查询应整次 404。

## 逐项验收

T 的函数都位于 [tests/test_internal.py](../tests/test_internal.py)。E 的入口为 [scripts/verify_nexusflow.py](../scripts/verify_nexusflow.py) 中的 engine、Client.seed、Client.verify 和 main，模型桩见 [nexusflow_stub.py](../scripts/nexusflow_stub.py)。R 对应 [tests/run_all.py](../tests/run_all.py) 的 main。下表报告实施方实测结果。

| 项目 | 命令及函数 | 实测观察 |
| --- | --- | --- |
| A01 | T · test_a01、test_a13_standalone、test_protocol_and_recovery | 通过。两种应用独立启动；禁用、空令牌、占位符、目录重叠、本地模型与 Qdrant 被拒。错误令牌、旧 Key 返回 401，未落盘。缺空间 422，头体不符 403 |
| A02 | T · test_a02_a03、test_a02_a03_boundaries、test_a13_standalone，E | 通过。同号库映射不同物理集合，分别命中甲乙标记，改名、重建、删除互不影响。独立版列表、文档、搜索、诊断及托管版旧路径不可串读 |
| A03 | T · test_a02_a03、test_a02_a03_boundaries、test_a05 | 通过。越界库、文档、切片、删除与任务轮询均 404。混合请求在模型调用前整体失败，原对象仍可读 |
| A04 | T · test_a04、test_a02_a03、test_a14_limits | 通过。真实 PDF、DOCX、Markdown、TXT 解析，PDF 页码从 1 起，章节和分页符合预期。预览最多 20 段，无模型调用。空文件、路径、非法类型、超限均被拒绝 |
| A05 | T · test_a05、test_protocol_and_recovery | 通过。4 路同键重放返回一个任务 ID。同名文档分别命中不同正文。相同修订异内容、同键改参数和 rev#10 后提交 rev#9 均冲突 |
| A06 | T · test_a06_a07，E | 通过。第二批写入及 BM25 快照构建分别注入异常，旧切片和 rev#1 七天政策保留。新键重试后只命中 rev#2 十四天政策 |
| A07 | T · test_a06_a07、test_startup_index_check | 通过。失败保持 500，暂停构建时浏览和检索仍见完整旧代。成功后 150 生效且切片 ID 改变。缺失签名的库重启后报错，重建可恢复 |
| A08 | T · test_a08_a09、test_a08_cleanup、test_a08_inflight_read、test_a09_restart、test_invalid_delete_*，E | 通过。导入和重建中删除会隔离旧任务。清理异常返回 503，重试成功并保留其他文档。精排中删除使在途结果失效，后续拒答且缓存清空。重启不复活 |
| A09 | T · test_a08_a09、test_a09_restart、test_a09_queue、test_a14_limits | 通过。同库忙返回 409，跨库队列满返回 429，排队任务可完成，双写线程可并发。子进程在 running 时直接退出，重启重放返回原任务及 INTERRUPTED，新键重试成功 |
| A10 | T · test_a10_a11_a12、test_a10_duplicate_candidates | 通过。两库同分按标识稳定排序，全局 Top K 生效，重复候选仅保留一条，空库无命中 |
| A11 | T · test_a10_a11_a12、test_a11_missing_usage、test_a11_failed_provider_usage、test_protocol_and_recovery | 通过。等于阈值保留，低分过滤，拒答时 chunks 为空。debug 候选分离。关闭精排可用 RRF，正阈值报错。慢精排返回 504，未报告用量或向量请求超时返回 null |
| A12 | T · test_a10_a11_a12、test_a12_response_limit、test_protocol_and_recovery，E | 通过。规范原样请求得到顶层数组与数值 score，trace 回传且过滤令牌。序列化超出 4 MiB 返回 413。真实进程日志未包含正文标记、查询、服务令牌或临时卷路径 |
| A13 | T · test_a13_standalone，R | 通过。临时独立版 v4 数据库升级至 v6，两次启动均保留原库名称。完整回归见下节 |
| A14 | T · test_a14_limits、test_a10_a11_a12，E | 通过。两库交替访问时缓存上限 1，并发限制、超时生效，未加载本地模型。桩只收到 embeddings 和 rerank，用量与记录相符 |

**Go 只读自测**。将上游 `backend/internal/kbclient/client.go` 原样复制到临时 Go 模块，关闭外部模块下载，使用原 NewClient 和 Retrieve 读取 --seed 数据。ws_a 返回两条，逐条检查 doc_id、doc_name、revision、content、score。ws_b 请求包含无权库时客户端返回错误且无片段。未改上游文件，未使用上游数据库。

## 回归与基线

首轮全量运行有 5 个脚本失败，均在未改的 `6a3f353` 临时副本中复现。补齐独立版环境模板的 RAG_KB_ROOT 和 API 文档中漏列的 8 个入口。修订 test_providers 的默认库路径解析、test_questions 的 kb_id 精确断言和 test_toc 的 Markdown 章节断言，保持独立版实际行为及原有场景。五个脚本复跑合计 82 项通过。

首版交付执行 R，现有虚拟环境的 Python 运行 tests/run_all.py，退出码 0。27 个脚本、391 项测试全部通过，其中新增内部服务 20 项，原有 26 个脚本 371 项。最终失败 0，未发现跳过项。另单跑 test_db.py 的 15 项，未触发只读目录权限跳过提示。

Web 在临时检出目录复用已有依赖，Node 22.23.1 下直接运行 oxlint、tsc -b、vite build，全部成功。pnpm 启动时 Corepack 默认缓存目录不可写，改用本地二进制执行相同脚本。Vite 提示主包约 703 kB，超过 500 kB 的构建警告阈值。未改 Web 文件。FastAPI TestClient 发出 httpx 兼容性弃用提示。

**本机小样本基线**。macOS arm64、Python 3.12，真实内网协议通过回环 HTTP，真实解析器、Chroma 和 BM25，确定性 16 维向量桩与固定 0.91 精排桩。两个空间三个库共 3 份合成文档，UTF-8 正文 132 字节，3 个切片。串行建库、导入和轮询共 646 ms。并发 2，双库检索 30 次，缓存容量 1，按客户端耗时最近秩统计 P50 为 28.07 ms，P95 为 32.36 ms。服务子进程峰值 RSS 212.2 MiB，错误 0。含后续更新、删除验证在内，共报告 108 个桩向量 token、32 次精排调用。未施加 2C4G 配额，数据只用于复跑比对。

## 变更与运行维护

- `src/ragbase/internal/` 下的 `__init__.py`、`__main__.py`、`api.py`、`schemas.py`、`service.py`、`index.py`、`search.py` 提供独立进程、协议适配、库与任务管理、代切换和联合检索。`src/ragbase/config.py` 增加 InternalSettings。
- `src/ragbase/db/core.py`、`db/migrations.py` 支持选择专用迁移序列。托管卷的 internal.sqlite 从空库依次执行 1、2 两个版本，初始化 libraries、requests、jobs、removed。独立版继续用原 6 个迁移。`models/api_client.py` 按调用上下文统计用量，`vectorstores/chroma.py` 在关闭时释放底层客户端。
- 文档与配置包括本报告、[内部 API 与部署](nexusflow-internal.md)、[环境示例](nexusflow.env.example)、[独立版接口清单](api.md)、`.env.example` 和 `src/ragbase/resources/env.example`。脚本及测试见验收表和回归说明。
- 部署用 `python -m ragbase.internal`，显式注入 RAG_INTERNAL_ENABLED、RAG_INTERNAL_TOKEN、RAG_INTERNAL_ROOT 及两路远程模型配置。单实例、单进程，写线程默认 1，队列 16，常驻库 4，检索槽位 4，检索截止 15 秒。使用独立卷和服务账号，反向代理仅开放给内网受信服务。
- 备份时先停写、等待任务、停服务，完整保留专用卷和隐藏标记。恢复到空卷后按相同模型配置启动，检查 /health、库和任务。INTERRUPTED 用新键重试，清理失败用原键重试删除。源副本完好时可 rebuild 修复损坏的索引代。

## 未验证事项与后续建议

1. 未进行生产部署、真实供应商质量与计费核验、业务应用撤权联调、真实配额压测、整卷灾备演练或断电测试。已测进程中断、重启对账和清理失败。本次专项修复待 NexusFlow 独立复验。
2. 单机版只支持 Chroma。索引有效时，更新或删除会复制未变文档向量并重建库级 BM25，重建会全量调用 Embedding。需预留新旧两代的空间。大库应优先验证写放大、峰值内存、冷启动和尾延迟，再决定是否分片。
3. 临时清理失败时，受影响库暂停检索直到清理重试成功。远程请求超时后同步调用可能继续占用有限的线程槽位。建议给供应商配置更短的网络超时、有限重试和容量告警。
4. 任务、幂等和墓碑记录当前长期保留。后续可增加终态和幂等历史归档，至少覆盖 24 小时并保留修订唯一性及墓碑约束。应用侧必须在每次调用时重新校验当前授权。
