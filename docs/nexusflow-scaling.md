# ragbase 内部服务的性能优化与分布式拆分建议

建议先解决多库检索反复加载快照、逐份导入反复写入向量这两个问题。单机容量不足时，优先按工作空间分片。只有当一个工作空间的负载就能占满单机，或导入持续拖慢在线查询时，再拆分索引任务和检索服务。

评估基线为 `aa5ecff`。范围限于 [NexusFlow 内部服务](nexusflow-internal.md)，保留独立版和现有 HTTP 契约。下列方案尚未实施。

## 两项实测结果

### 五库联合检索

每个库 100 个切片，按固定顺序联合查询五个库。每轮使用新临时卷，预热一次，再连续查询十次。表中的快照加载次数为十次查询合计，耗时为客户端中位数。

| 缓存可容纳的库数 | 快照加载次数 | 查询中位耗时 |
| ---: | ---: | ---: |
| 2 | 50 | 61.8 ms |
| 4 | 50 | 62.2 ms |
| 5 | 0 | 10.3 ms |
| 4，复测 | 50 | 62.0 ms |
| 5，复测 | 0 | 10.0 ms |

[缓存实现](../src/ragbase/internal/index.py)按最近使用顺序淘汰快照。容量为四时，一轮结束只剩 B、C、D、E。下一轮加载 A 会淘汰紧接着要查的 B，随后每次访问都未命中。加载时即使分词缓存命中，[混合检索器](../src/ragbase/retrieval/hybrid.py)仍需读取切片并构建 BM25。

对经常一起查询的五个小库，可先把 `RAG_INTERNAL_CACHE` 从默认的 4 调到 5，观察进程峰值内存和查询 P95。一次最多可查八个库，容量要按常用组合和实际内存确定。多个租户交替访问时，单靠增大缓存仍可能频繁淘汰。建议增加缓存字节预算、命中率和加载耗时统计，避免一次扫描挤掉全部热点库。

### 逐份导入

把相同的 200 个切片分别拆成 1、10、20 份文档，每份等到任务成功后再提交下一份。统计传给 Chroma `upsert` 的向量条数，批量调用按条累加。

| 文档数 | 最终切片数 | 累计写入向量条数 | 快照构建次数 |
| ---: | ---: | ---: | ---: |
| 1 | 200 | 200 | 1 |
| 10 | 200 | 1,100 | 10 |
| 20 | 200 | 2,100 | 20 |

[索引构建代码](../src/ragbase/internal/index.py)为每次发布创建新目录，复制已有文档的向量，再写入新增向量。20 份文档的累计写入量达到最终向量数的 10.5 倍。这个倍数只描述向量条数，不能用来估算模型费用、磁盘写入字节或总耗时。

若上游允许批量提交，可协商一次构建、统一发布，并明确每份文档何时可见。保留当前逐份发布语义时，建议先验证基础索引加增量索引。查询时按生效修订剔除过期切片，再合并候选。后台合并前后要对比召回、全局排名和引用，尤其要检查分段 BM25 词频统计带来的排序偏差。删除成功仍须满足原有物理清理要求。

## 单机上可以先减少哪些开销

| 改动 | 验证方法 |
| --- | --- |
| 给内部服务单独构建镜像，排查 [依赖清单](../pyproject.toml) 中本地模型、Agent、评估工具和独立版前端的依赖关系 | 在干净环境安装并跑内部验收，比较镜像体积和启动时间。完整安装继续跑独立版回归 |
| [精排](../src/ragbase/internal/search.py)只复用 HTTP 连接池，结果缓存和用量统计保持请求隔离 | 用两个空间交替查询相同文本，核对请求数量、用量和连接复用情况 |
| 批量读取库状态，生效任务只取文档标识、修订和切片数 | 对比八库查询的 SQL 次数，保留返回前的版本及墓碑检查 |
| 纯向量模式按需加载 BM25，复用构建时已验证的快照，评估持久化 BM25 索引 | 测冷启动、首次检索和峰值内存，覆盖切片浏览、模式切换及缓存损坏 |
| 缩小召回阶段的全局锁范围，按库和索引代管理读取引用，最后一个读者退出后才释放旧代 | 并发运行跨库查询、同库更新和删除，验证没有提前关闭客户端或返回已删内容 |

先记录快照加载、锁等待、向量召回、BM25 和精排的分段耗时，再决定是否增加检索线程。任务历史归档可等数据库增长影响查询后再做，归档必须保留修订唯一性、幂等回执和删除墓碑。

## 何时拆分服务

[服务初始化与恢复逻辑](../src/ragbase/internal/service.py)包含数据卷排他锁、进程内写锁和启动时中断未完成任务的处理。[数据库实现](../src/ragbase/db/core.py)用一条 SQLite 主连接串行处理请求。部署时继续遵守一卷一进程。直接让多个副本共享卷会破坏任务所有权和索引回收的前提。

| 触发条件 | 建议拆法 | 验收重点 |
| --- | --- | --- |
| 租户总量超过单机容量，单个工作空间仍能放进一台机器 | 持久化工作空间与节点的绑定，每个节点独占 SQLite、Chroma 和源文件卷。同一空间的所有库、任务查询和重试都路由到同一节点 | 扩容时旧绑定不变。节点故障时禁止把请求转给空节点。分片本身不提供高可用 |
| 导入期间检索延迟持续超过业务目标 | 将解析、向量化和索引构建交给独立 Worker，在线进程负责召回与精排。先抽离元数据、任务领取和源文件访问 | 进程崩溃可接管任务，超时的旧 Worker 无权发布。删除过程中不能恢复旧修订 |
| 单个大租户超过单机容量，或需要跨机故障切换 | 评估共享关系库、对象存储、远程向量库及可按版本加载的 BM25 快照。逐项替换，保留工作空间校验 | 注入节点失联、部分发布失败和索引版本不一致，核对全局精排、引用、用量与回滚 |

迁移工作空间时先暂停该空间写入，等待任务结束，复制源文件、当前索引、任务、墓碑及幂等记录。目标节点校验通过后切换路由，只允许一个节点写入。目标节点接收新写入后，回切前必须对账并同步新增数据。

拆出 Worker 时，任务表需要记录领取者、租约截止时间和递增的领取版本。提交新索引时在同一事务中核对领取版本、当前修订及墓碑。启动恢复只能接管租约已过期的任务。先验证数据库领取任务的吞吐量，再决定是否引入消息队列。

## 复跑两项实验

在项目根目录使用已有 Python 3.12 虚拟环境。以下命令使用 [内部测试夹具](../tests/test_internal.py)、真实 Chroma 和回环模型桩，每组使用独立临时卷。基线环境为 macOS ARM。耗时包含本机请求处理，未覆盖真实模型网络延迟、大型 PDF 或生产并发。

```bash
env -i PATH="$PATH" PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 ANONYMIZED_TELEMETRY=False .venv/bin/python - <<'PY'
import os, statistics, sys, tempfile, time
home = tempfile.TemporaryDirectory()
os.environ["HOME"] = home.name
sys.path.insert(0, "tests")
import test_internal as t
from ragbase.vectorstores.chroma import ChromaStore

ids = ["kb_manual"] + [f"kb_demo{i}" for i in range(4)]
for capacity in (2, 4, 5, 4, 5):
    with t.sandbox(internal_cache=capacity) as (c, _):
        for kb in ids:
            if kb != ids[0]:
                r = c.post(t.BASE, headers=t.headers(), json=dict(t.BODY, kb_id=kb))
                assert r.status_code == 201
            text = "".join(f"# 条款{i}\n标准版支持七天退货，保留交易记录 {kb}。\n\n" for i in range(100))
            t.wait(c, t.upload(c, text, kb=t.BASE + "/" + kb))
        assert sum(c.get(t.BASE + "/" + k).json()["chunk_count"] for k in ids) == 500
        def query():
            start = time.perf_counter()
            r = t.retrieve(c, kb_ids=ids)
            assert r.status_code == 200 and r.json()["chunks"]
            return (time.perf_counter() - start) * 1000
        query()
        idx = c.app.state.service.index
        with t.patch.object(idx, "snapshot", wraps=idx.snapshot) as snap:
            times = [query() for _ in range(10)]
            print("cache", capacity, snap.call_count, round(statistics.median(times), 1))

original = ChromaStore.upsert
def counted(self, ids, *args, **kwargs):
    global writes
    writes += len(ids)
    return original(self, ids, *args, **kwargs)

for n in (1, 10, 20):
    writes = 0
    with t.sandbox() as (c, _), t.patch.object(ChromaStore, "upsert", counted):
        idx = c.app.state.service.index
        with t.patch.object(idx, "snapshot", wraps=idx.snapshot) as snap:
            for i in range(n):
                text = "".join(f"# 规则{j}\n标准版七天退货，保留凭证 {j}。\n\n"
                               for j in range(i * 200 // n, (i + 1) * 200 // n))
                t.wait(c, t.upload(c, text, doc=f"doc_d{i}"))
            assert c.get(t.KB).json()["chunk_count"] == 200
            print("ingest", n, writes, snap.call_count)
PY
```

`cache` 行依次输出缓存容量、快照加载次数和查询中位耗时（毫秒）。`ingest` 行依次输出文档数、向量条数和快照构建次数。复测时先比对次数，再在同一机器上比较耗时。
