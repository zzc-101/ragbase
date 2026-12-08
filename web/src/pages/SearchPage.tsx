import { useMutation, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle,
  BookmarkPlus,
  Check,
  CheckCircle2,
  Copy,
  Expand,
  Loader2,
  Save,
  Search,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import { ScopePopover } from '@/components/chat/ScopePopover'
import { KBManageHeader } from '@/components/kb/KBManageHeader'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { Checkbox } from '@/components/ui/checkbox'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Textarea } from '@/components/ui/textarea'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { queryKeys, useHealth } from '@/hooks/queries'
import { useKB } from '@/hooks/useKB'
import {
  ApiError,
  createQuestion,
  getChunkNeighbors,
  searchKnowledge,
  updateKnowledgeBase,
  type NeighborChunk,
  type RetrievalMode,
  type SearchChunk,
  type SearchResponse,
} from '@/lib/api'
import { displayBookName } from '@/lib/books'
import { copyText } from '@/lib/clipboard'
import { cn } from '@/lib/utils'

const MODE_OPTIONS: { value: RetrievalMode; label: string }[] = [
  { value: 'hybrid', label: '混合' },
  { value: 'vector', label: '向量' },
  { value: 'bm25', label: 'BM25' },
]

function rerankBadgeTone(score: number | null | undefined): string {
  if (score == null) return 'bg-muted text-muted-foreground'
  if (score >= 0.85) return 'bg-success/15 text-success'
  if (score >= 0.6) return 'bg-warning/15 text-warning'
  return 'bg-muted text-muted-foreground'
}

function HitCard({ chunk, kbId }: { chunk: SearchChunk; kbId: string }) {
  const [showNeighbors, setShowNeighbors] = useState(false)
  const [loadingNeighbors, setLoadingNeighbors] = useState(false)
  const [neighbors, setNeighbors] = useState<NeighborChunk[] | null>(null)
  const [copiedId, setCopiedId] = useState(false)

  const toggleNeighbors = async () => {
    if (showNeighbors) {
      setShowNeighbors(false)
      return
    }
    if (neighbors !== null) {
      setShowNeighbors(true)
      return
    }
    setLoadingNeighbors(true)
    try {
      const res = await getChunkNeighbors(chunk.chunk_id, 1, 1, kbId)
      setNeighbors(res.chunks)
      setShowNeighbors(true)
    } catch (error) {
      toast.error('无法加载前后文', { description: error instanceof Error ? error.message : undefined })
    } finally {
      setLoadingNeighbors(false)
    }
  }

  const targetIdx = neighbors?.findIndex((c) => c.is_target) ?? -1
  const beforeChunks = targetIdx > 0 ? neighbors!.slice(0, targetIdx) : []
  const afterChunks = targetIdx >= 0 && neighbors ? neighbors.slice(targetIdx + 1) : []
  const { vec_rank, bm25_rank, rrf_score, rerank_score } = chunk.scores

  return (
    <Card className="gap-0 rounded-2xl border-border/75 py-0 shadow-none">
      <CardContent className="space-y-3 p-4">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div className="flex min-w-0 flex-1 items-start gap-2.5">
            <span className="tabular mt-0.5 grid h-6 min-w-6 shrink-0 place-items-center rounded-full bg-foreground text-[11px] font-medium text-background">
              {chunk.rank}
            </span>
            <div className="min-w-0 flex-1 space-y-0.5">
              <Tooltip>
                <TooltipTrigger asChild>
                  <p className="truncate text-sm font-medium">{displayBookName(chunk.source)}</p>
                </TooltipTrigger>
                <TooltipContent className="max-w-sm break-all">{chunk.source}</TooltipContent>
              </Tooltip>
              <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-muted-foreground">
                {chunk.heading_path && <span>{chunk.heading_path.replaceAll(' > ', ' › ')}</span>}
                {chunk.page != null && <span className="tabular">第 {chunk.page} 页</span>}
              </div>
            </div>
          </div>

          {/* 各路得分徽标 */}
          <div className="tabular flex flex-wrap items-center gap-1.5 text-[11px]">
            {rerank_score != null && (
              <span className={cn('rounded-full px-2.5 py-0.5 font-medium', rerankBadgeTone(rerank_score))}>
                精排 {rerank_score.toFixed(4)}
              </span>
            )}
            {rrf_score != null && (
              <span className="rounded-full bg-muted px-2 py-0.5 text-muted-foreground">
                RRF {rrf_score.toFixed(4)}
              </span>
            )}
            <span className="rounded-full bg-muted px-2 py-0.5 text-muted-foreground">
              向量 {vec_rank != null ? `#${vec_rank}` : '—'}
            </span>
            <span className="rounded-full bg-muted px-2 py-0.5 text-muted-foreground">
              BM25 {bm25_rank != null ? `#${bm25_rank}` : '—'}
            </span>
          </div>
        </div>

        {showNeighbors && beforeChunks.length > 0 && (
          <div className="space-y-1.5 border-l-2 border-border pl-3 text-[13px] leading-relaxed whitespace-pre-line text-muted-foreground">
            <p className="text-[11px] font-medium text-muted-foreground/80">上文</p>
            {beforeChunks.map((c) => (
              <p key={c.chunk_id}>{c.text}</p>
            ))}
          </div>
        )}

        <p className="text-[13.5px] leading-relaxed whitespace-pre-line text-foreground/90">{chunk.text}</p>

        {showNeighbors && afterChunks.length > 0 && (
          <div className="space-y-1.5 border-l-2 border-border pl-3 text-[13px] leading-relaxed whitespace-pre-line text-muted-foreground">
            <p className="text-[11px] font-medium text-muted-foreground/80">下文</p>
            {afterChunks.map((c) => (
              <p key={c.chunk_id}>{c.text}</p>
            ))}
          </div>
        )}

        {showNeighbors && beforeChunks.length === 0 && afterChunks.length === 0 && (
          <p className="text-xs text-muted-foreground">该片段前后没有更多相邻内容。</p>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/50 pt-2">
          <div className="flex items-center gap-1">
            {chunk.chunk_id && (
              <Button
                variant="ghost"
                size="xs"
                className="-ml-2 text-muted-foreground"
                disabled={loadingNeighbors}
                onClick={() => void toggleNeighbors()}
              >
                {loadingNeighbors ? <Loader2 className="size-3 animate-spin" /> : <Expand className="size-3" />}
                {showNeighbors ? '隐藏前后文' : '查看前后文'}
              </Button>
            )}
          </div>
          {chunk.chunk_id && (
            <button
              type="button"
              onClick={async () => {
                if (await copyText(chunk.chunk_id)) {
                  setCopiedId(true)
                  setTimeout(() => setCopiedId(false), 1500)
                }
              }}
              className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 font-mono text-[11px] text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
              title="点击复制 chunk_id"
            >
              {copiedId ? <Check className="size-3 text-success" /> : <Copy className="size-3" />}
              <span>{chunk.chunk_id}</span>
            </button>
          )}
        </div>
      </CardContent>
    </Card>
  )
}

export function SearchPage() {
  const queryClient = useQueryClient()
  const { kbId, kb } = useKB()
  const { data: health } = useHealth()

  const [query, setQuery] = useState('')
  const [mode, setMode] = useState<RetrievalMode>('hybrid')
  const [topK, setTopK] = useState('5')
  const [minScore, setMinScore] = useState('')
  const [sources, setSources] = useState<string[]>([])
  const [includeCandidates, setIncludeCandidates] = useState(true)
  const [resultTab, setResultTab] = useState<'reranked' | 'candidates'>('reranked')
  const [lastQuery, setLastQuery] = useState('')
  const [result, setResult] = useState<SearchResponse | null>(null)

  const bm25Unavailable = Boolean(health && !health.bm25_ready)
  const effective = kb?.effective

  // 切换知识库时清空上个库的测试结果与书目过滤
  useEffect(() => {
    setResult(null)
    setSources([])
    setMinScore('')
  }, [kbId])

  // 同步当前知识库生效的默认检索参数（不清空当前结果）
  useEffect(() => {
    if (!effective) return
    const nextMode = bm25Unavailable && effective.retrieval_mode !== 'vector' ? 'vector' : effective.retrieval_mode
    setMode(nextMode)
    setTopK(String(effective.rerank_k))
  }, [kbId, effective?.retrieval_mode, effective?.rerank_k, bm25Unavailable])

  // 存为评测题对话框
  const [saveOpen, setSaveOpen] = useState(false)
  const [saveQuestion, setSaveQuestion] = useState('')
  const [saveReference, setSaveReference] = useState('')
  const [saveTopic, setSaveTopic] = useState('')

  const runSearch = useMutation({
    mutationFn: () => {
      const trimmed = query.trim()
      const parsedTopK = Math.min(50, Math.max(1, Number(topK) || 5))
      const parsedMinScore = minScore.trim() === '' ? undefined : Number(minScore)
      return searchKnowledge(
        {
          query: trimmed,
          mode,
          top_k: parsedTopK,
          min_score: parsedMinScore !== undefined && !Number.isNaN(parsedMinScore) ? parsedMinScore : undefined,
          sources: sources.length > 0 ? sources : undefined,
          include_candidates: includeCandidates,
        },
        kbId,
      )
    },
    onSuccess: (data) => {
      setResult(data)
      setLastQuery(query.trim())
      setResultTab('reranked')
    },
    onError: (error) => {
      toast.error('命中测试失败', { description: error instanceof ApiError ? error.message : '请检查检索服务状态' })
    },
  })

  const saveAsEval = useMutation({
    mutationFn: () =>
      createQuestion(
        {
          question: saveQuestion.trim(),
          reference: saveReference.trim() || null,
          source_topic: saveTopic.trim() || null,
        },
        kbId,
      ),
    onSuccess: () => {
      toast.success('已存入当前知识库的评测题集')
      void queryClient.invalidateQueries({ queryKey: queryKeys.questions(kbId) })
      setSaveOpen(false)
      setSaveReference('')
      setSaveTopic('')
    },
    onError: (error) => {
      toast.error('保存失败', { description: error instanceof ApiError ? error.message : undefined })
    },
  })

  const applyToKB = useMutation({
    mutationFn: () => {
      const parsedTopK = Math.min(20, Math.max(1, Math.round(Number(topK) || 5)))
      const trimmedMin = minScore.trim()
      const parsedMin = trimmedMin === '' ? undefined : Number(trimmedMin)
      if (parsedMin !== undefined && (!Number.isFinite(parsedMin) || parsedMin < 0 || parsedMin > 1)) {
        throw new Error('拒答阈值须在 0~1 之间')
      }
      return updateKnowledgeBase(kbId, {
        retrieval_mode: mode,
        rerank_k: parsedTopK,
        ...(parsedMin !== undefined ? { min_score: parsedMin } : {}),
      })
    },
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: queryKeys.knowledgeBases })
      setMinScore('')
      toast.success(`已将当前检索参数保存为「${kb?.name ?? kbId}」的默认配置`)
    },
    onError: (error) => {
      toast.error('保存参数失败', {
        description: error instanceof Error ? error.message : undefined,
      })
    },
  })

  const activeChunks = resultTab === 'candidates' && result?.candidates ? result.candidates : result?.chunks ?? []
  const paramsChanged = Boolean(
    effective &&
      (mode !== effective.retrieval_mode ||
        Number(topK) !== effective.rerank_k ||
        (minScore.trim() !== '' && Number(minScore) !== effective.min_score)),
  )

  return (
    <div className="flex h-full min-h-0 flex-col">
      <KBManageHeader activeTab="search" />

      <ScrollArea className="min-h-0 flex-1">
        <div className="mx-auto w-full max-w-4xl space-y-6 px-4 pt-6 pb-12 sm:px-6">
          <div className="space-y-1">
            <h2 className="text-2xl font-semibold tracking-tight">命中测试</h2>
            <p className="text-sm text-muted-foreground">
              直接测试当前知识库的向量召回、BM25、RRF 融合与精排得分（不调用大模型），快速排查召回质量与拒答阈值。
            </p>
          </div>

          {/* 检索控制面板 */}
          <Card className="rounded-2xl shadow-none">
            <CardContent className="space-y-4 p-4 sm:p-5">
              <form
                className="flex flex-col gap-2.5 sm:flex-row"
                onSubmit={(event) => {
                  event.preventDefault()
                  if (!query.trim() || runSearch.isPending) return
                  runSearch.mutate()
                }}
              >
                <Input
                  value={query}
                  maxLength={1000}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="输入测试问题，例如：挣值分析中 CPI 小于 1 说明什么？"
                  className="h-10 flex-1 rounded-xl text-[15px]"
                  autoFocus
                />
                <Button type="submit" className="h-10 shrink-0 rounded-xl px-5" disabled={!query.trim() || runSearch.isPending}>
                  {runSearch.isPending ? <Loader2 className="animate-spin" /> : <Search />}
                  开始测试
                </Button>
              </form>

              <div className="flex flex-wrap items-center gap-x-4 gap-y-2.5 text-xs">
                {/* 召回模式 */}
                <div className="flex items-center gap-1.5">
                  <span className="text-muted-foreground">模式</span>
                  <div className="inline-flex rounded-full bg-muted p-0.5">
                    {MODE_OPTIONS.map((opt) => {
                      const disabled = bm25Unavailable && opt.value !== 'vector'
                      const active = mode === opt.value
                      return (
                        <button
                          key={opt.value}
                          type="button"
                          disabled={disabled}
                          onClick={() => setMode(opt.value)}
                          className={cn(
                            'h-7 rounded-full px-3 text-xs font-medium transition-colors',
                            active ? 'bg-background text-foreground shadow-xs' : 'text-muted-foreground hover:text-foreground',
                            disabled && 'opacity-40',
                          )}
                        >
                          {opt.label}
                        </button>
                      )
                    })}
                  </div>
                </div>

                {/* Top K */}
                <label className="flex items-center gap-1.5">
                  <span className="text-muted-foreground">Top K</span>
                  <Input
                    type="number"
                    min={1}
                    max={50}
                    value={topK}
                    onChange={(e) => setTopK(e.target.value)}
                    className="tabular h-8 w-16 rounded-lg text-center text-xs"
                  />
                </label>

                {/* 拒答阈值 */}
                <label className="flex items-center gap-1.5" title="留空使用当前知识库生效阈值；0 表示不拒答">
                  <span className="text-muted-foreground">拒答阈值</span>
                  <Input
                    type="number"
                    step="0.05"
                    min={0}
                    max={1}
                    placeholder={effective ? String(effective.min_score) : '默认'}
                    value={minScore}
                    onChange={(e) => setMinScore(e.target.value)}
                    className="tabular h-8 w-20 rounded-lg text-center text-xs"
                  />
                </label>

                {/* 按书过滤 */}
                <ScopePopover selected={sources} onChange={setSources} />

                {/* 精排前候选 */}
                <label className="inline-flex cursor-pointer items-center gap-1.5 text-muted-foreground">
                  <Checkbox
                    checked={includeCandidates}
                    onCheckedChange={(checked) => setIncludeCandidates(checked === true)}
                  />
                  <span>含精排前候选</span>
                </label>

                {paramsChanged && (
                  <Button
                    type="button"
                    variant="outline"
                    size="xs"
                    className="ml-auto rounded-full"
                    disabled={applyToKB.isPending}
                    onClick={() => applyToKB.mutate()}
                  >
                    {applyToKB.isPending ? <Loader2 className="size-3.5 animate-spin" /> : <Save className="size-3.5" />}
                    设为当前库默认
                  </Button>
                )}
              </div>
            </CardContent>
          </Card>

          {/* 测试结果汇总与列表 */}
          {result && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-border/75 bg-muted/30 px-4 py-3">
                <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs">
                  {result.refused ? (
                    <Badge variant="outline" className="gap-1.5 rounded-full border-warning/40 bg-warning/10 text-warning">
                      <AlertTriangle className="size-3.5" />
                      触发拒答（不调用大模型）
                    </Badge>
                  ) : (
                    <Badge variant="outline" className="gap-1.5 rounded-full border-success/40 bg-success/10 text-success">
                      <CheckCircle2 className="size-3.5" />
                      命中通过
                    </Badge>
                  )}
                  <span className="tabular text-muted-foreground">
                    Top1 精排分：
                    <b className="font-medium text-foreground">
                      {result.top_score != null ? result.top_score.toFixed(4) : '—'}
                    </b>
                  </span>
                  <span className="tabular text-muted-foreground">
                    耗时：<b className="font-medium text-foreground">{result.took_ms} ms</b>
                  </span>
                </div>

                <Button
                  variant="outline"
                  size="xs"
                  className="rounded-full"
                  onClick={() => {
                    setSaveQuestion(lastQuery)
                    setSaveOpen(true)
                  }}
                >
                  <BookmarkPlus className="size-3.5" />
                  存为评测题
                </Button>
              </div>

              {result.candidates && (
                <div className="flex items-center justify-between gap-2">
                  <div role="tablist" aria-label="结果视图" className="inline-flex rounded-full bg-muted p-1">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={resultTab === 'reranked'}
                      onClick={() => setResultTab('reranked')}
                      className={cn(
                        'h-7 rounded-full px-3 text-xs font-medium transition-colors',
                        resultTab === 'reranked' ? 'bg-background text-foreground shadow-xs' : 'text-muted-foreground hover:text-foreground',
                      )}
                    >
                      精排结果 <span className="tabular opacity-75">{result.chunks.length}</span>
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={resultTab === 'candidates'}
                      onClick={() => setResultTab('candidates')}
                      className={cn(
                        'h-7 rounded-full px-3 text-xs font-medium transition-colors',
                        resultTab === 'candidates' ? 'bg-background text-foreground shadow-xs' : 'text-muted-foreground hover:text-foreground',
                      )}
                    >
                      精排前候选（RRF） <span className="tabular opacity-75">{result.candidates.length}</span>
                    </button>
                  </div>
                </div>
              )}

              {activeChunks.length === 0 ? (
                <div className="rounded-2xl border border-dashed px-6 py-10 text-center text-sm text-muted-foreground">
                  没有召回任何片段。可以尝试切换召回模式、放宽限定书目，或确认文档已入库。
                </div>
              ) : (
                <ul className="space-y-3">
                  {activeChunks.map((chunk) => (
                    <li key={`${resultTab}-${chunk.chunk_id}-${chunk.rank}`}>
                      <HitCard chunk={chunk} kbId={kbId} />
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}

          {!result && !runSearch.isPending && (
            <div className="rounded-2xl border border-dashed px-6 py-12 text-center text-sm text-muted-foreground">
              输入问题并点击「开始测试」，即可查看向量路排名、BM25 排名、RRF 融合分与 Reranker 精排得分。
            </div>
          )}
        </div>
      </ScrollArea>

      {/* 存为评测题对话框 */}
      <Dialog open={saveOpen} onOpenChange={setSaveOpen}>
        <DialogContent className="rounded-2xl sm:max-w-md">
          <DialogHeader>
            <DialogTitle>存为评测题</DialogTitle>
            <DialogDescription>将本次测试问题保存到当前知识库「{kb?.name ?? kbId}」的评测题集，用于后续体检与对比。</DialogDescription>
          </DialogHeader>
          <form
            className="space-y-4"
            onSubmit={(event) => {
              event.preventDefault()
              if (!saveQuestion.trim() || saveAsEval.isPending) return
              saveAsEval.mutate()
            }}
          >
            <div className="space-y-1.5">
              <label htmlFor="save-eval-q" className="text-sm font-medium">
                问题
              </label>
              <Textarea
                id="save-eval-q"
                rows={2}
                value={saveQuestion}
                onChange={(e) => setSaveQuestion(e.target.value)}
              />
            </div>
            <div className="space-y-1.5">
              <label htmlFor="save-eval-ref" className="text-sm font-medium">
                参考答案 / 要点 <span className="font-normal text-muted-foreground">（可选，用于体检计算召回率）</span>
              </label>
              <Textarea
                id="save-eval-ref"
                rows={3}
                placeholder="填写期望命中的关键词或核心结论"
                value={saveReference}
                onChange={(e) => setSaveReference(e.target.value)}
              />
            </div>
            <div className="space-y-1.5">
              <label htmlFor="save-eval-topic" className="text-sm font-medium">
                主题 / 出处 <span className="font-normal text-muted-foreground">（可选）</span>
              </label>
              <Input
                id="save-eval-topic"
                placeholder="例如：成本管理 / 挣值分析"
                value={saveTopic}
                onChange={(e) => setSaveTopic(e.target.value)}
              />
            </div>
            <DialogFooter>
              <Button type="button" variant="outline" onClick={() => setSaveOpen(false)}>
                取消
              </Button>
              <Button type="submit" disabled={!saveQuestion.trim() || saveAsEval.isPending}>
                {saveAsEval.isPending && <Loader2 className="animate-spin" />}
                保存题目
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>
    </div>
  )
}
