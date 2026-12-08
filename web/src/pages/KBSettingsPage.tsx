import { useMutation, useQueryClient } from '@tanstack/react-query'
import { AlertTriangle, Eye, FileText, Loader2, RefreshCw, RotateCcw, Save, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import { KBManageHeader } from '@/components/kb/KBManageHeader'
import { JobCard } from '@/components/library/JobCard'
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { NativeSelect } from '@/components/ui/native-select'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Textarea } from '@/components/ui/textarea'
import { queryKeys, useDocuments } from '@/hooks/queries'
import { useIngestJob } from '@/hooks/useIngestJob'
import { useKB } from '@/hooks/useKB'
import {
  ApiError,
  deleteKnowledgeBase,
  previewChunks,
  updateKnowledgeBase,
  type ChunkPreviewResponse,
  type RetrievalMode,
} from '@/lib/api'
import { displayBookName } from '@/lib/books'

const MODE_LABELS: Record<RetrievalMode, string> = {
  hybrid: '混合（向量 + BM25）',
  vector: '纯向量',
  bm25: '纯关键词（BM25）',
}

function parseOptionalInt(raw: string, min: number, max: number): { ok: true; value: number | null } | { ok: false } {
  const trimmed = raw.trim()
  if (!trimmed) return { ok: true, value: null }
  const n = Number(trimmed)
  if (!Number.isInteger(n) || n < min || n > max) return { ok: false }
  return { ok: true, value: n }
}

function parseOptionalScore(raw: string): { ok: true; value: number | null } | { ok: false } {
  const trimmed = raw.trim()
  if (!trimmed) return { ok: true, value: null }
  const n = Number(trimmed)
  if (!Number.isFinite(n) || n < 0 || n > 1) return { ok: false }
  return { ok: true, value: n }
}

export function KBSettingsPage() {
  const queryClient = useQueryClient()
  const { kbId, kb, kbs, switchKB } = useKB()
  const { data: documents } = useDocuments()
  const ingest = useIngestJob()

  // 基本信息与切片参数
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [chunkSize, setChunkSize] = useState('500')
  const [chunkOverlap, setChunkOverlap] = useState('50')
  const [needsRebuild, setNeedsRebuild] = useState(false)

  // 库级检索参数（空串表示继承全局默认）
  const [retrievalMode, setRetrievalMode] = useState<'' | RetrievalMode>('')
  const [rerankK, setRerankK] = useState('')
  const [minScore, setMinScore] = useState('')
  const [contextMinScore, setContextMinScore] = useState('')

  // 自定义对话系统提示词（空串表示使用默认模板）
  const [systemPrompt, setSystemPrompt] = useState('')

  // 切片预览
  const [previewDoc, setPreviewDoc] = useState('')
  const [previewResult, setPreviewResult] = useState<ChunkPreviewResponse | null>(null)

  // 删除确认
  const [deleteDialogOpen, setDeleteDialogOpen] = useState(false)
  const [deleteConfirmText, setDeleteConfirmText] = useState('')

  useEffect(() => {
    if (!kb) return
    setName(kb.name)
    setDescription(kb.description)
    setChunkSize(String(kb.chunk_size))
    setChunkOverlap(String(kb.chunk_overlap))
    setRetrievalMode(kb.retrieval_mode ?? '')
    setRerankK(kb.rerank_k != null ? String(kb.rerank_k) : '')
    setMinScore(kb.min_score != null ? String(kb.min_score) : '')
    setContextMinScore(kb.context_min_score != null ? String(kb.context_min_score) : '')
    setSystemPrompt(kb.system_prompt ?? '')
    setNeedsRebuild(false)
    setPreviewResult(null)
  }, [kb])

  const saveBasic = useMutation({
    mutationFn: () =>
      updateKnowledgeBase(kbId, {
        name: name.trim(),
        description: description.trim(),
        chunk_size: Number(chunkSize),
        chunk_overlap: Number(chunkOverlap),
      }),
    onSuccess: (updated) => {
      void queryClient.invalidateQueries({ queryKey: queryKeys.knowledgeBases })
      if (updated.rebuild_required) {
        setNeedsRebuild(true)
        toast.warning('配置已保存，请重建索引以使新切片参数生效', {
          description: '切片长度变化可能影响拒答阈值，重建后建议运行一次体检。',
        })
      } else {
        toast.success('已保存基本配置')
      }
    },
    onError: (error) => {
      toast.error('保存失败', { description: error instanceof ApiError ? error.message : '请检查输入' })
    },
  })

  const parsedRerankK = parseOptionalInt(rerankK, 1, 20)
  const parsedMinScore = parseOptionalScore(minScore)
  const parsedContextMinScore = parseOptionalScore(contextMinScore)
  const invalidRetrieval = !parsedRerankK.ok || !parsedMinScore.ok || !parsedContextMinScore.ok

  const saveRetrieval = useMutation({
    mutationFn: () => {
      if (!parsedRerankK.ok || !parsedMinScore.ok || !parsedContextMinScore.ok) {
        throw new Error('检索参数格式无效')
      }
      return updateKnowledgeBase(kbId, {
        retrieval_mode: retrievalMode || null,
        rerank_k: parsedRerankK.value,
        min_score: parsedMinScore.value,
        context_min_score: parsedContextMinScore.value,
      })
    },
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: queryKeys.knowledgeBases })
      toast.success('已保存库级检索参数', { description: '新参数已立即生效，无需重建索引。' })
    },
    onError: (error) => {
      toast.error('保存失败', { description: error instanceof ApiError ? error.message : '请检查参数范围' })
    },
  })

  const resetRetrieval = useMutation({
    mutationFn: () =>
      updateKnowledgeBase(kbId, {
        retrieval_mode: null,
        rerank_k: null,
        min_score: null,
        context_min_score: null,
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: queryKeys.knowledgeBases })
      toast.success('已恢复继承全局检索参数')
    },
    onError: (error) => {
      toast.error('重置失败', { description: error instanceof ApiError ? error.message : undefined })
    },
  })

  const savePrompt = useMutation({
    mutationFn: (value: string | null) =>
      updateKnowledgeBase(kbId, {
        system_prompt: value,
      }),
    onSuccess: (updated) => {
      void queryClient.invalidateQueries({ queryKey: queryKeys.knowledgeBases })
      toast.success(updated.system_prompt ? '已保存自定义系统提示词' : '已恢复默认系统提示词', {
        description: '对话助手已刷新，下一轮对话立即生效。',
      })
    },
    onError: (error) => {
      toast.error('保存失败', { description: error instanceof ApiError ? error.message : undefined })
    },
  })

  const preview = useMutation({
    mutationFn: () =>
      previewChunks(kbId, {
        document: previewDoc || null,
        chunk_size: Number(chunkSize),
        chunk_overlap: Number(chunkOverlap),
        sample_limit: 6,
      }),
    onSuccess: (res) => setPreviewResult(res),
    onError: (error) => {
      toast.error('预览失败', { description: error instanceof ApiError ? error.message : '无法解析文档' })
    },
  })

  const remove = useMutation({
    mutationFn: () => deleteKnowledgeBase(kbId, deleteConfirmText.trim()),
    onSuccess: () => {
      toast.success(`已删除知识库「${kb?.name ?? kbId}」`)
      setDeleteDialogOpen(false)
      setDeleteConfirmText('')
      const fallback = kbs.find((item) => item.id !== kbId)?.id ?? 'default'
      void queryClient.invalidateQueries({ queryKey: queryKeys.knowledgeBases })
      switchKB(fallback, '')
    },
    onError: (error) => {
      toast.error('删除失败', { description: error instanceof ApiError ? error.message : undefined })
    },
  })

  const sizeNum = Number(chunkSize)
  const overlapNum = Number(chunkOverlap)
  const invalidChunks =
    !Number.isInteger(sizeNum) ||
    sizeNum < 100 ||
    sizeNum > 2000 ||
    !Number.isInteger(overlapNum) ||
    overlapNum < 0 ||
    overlapNum >= sizeNum

  const hasRetrievalOverride = Boolean(
    kb && (kb.retrieval_mode !== null || kb.rerank_k !== null || kb.min_score !== null || kb.context_min_score !== null),
  )
  const effective = kb?.effective
  const isLastKB = kbs.length <= 1

  return (
    <div className="flex h-full min-h-0 flex-col">
      <KBManageHeader
        activeTab="settings"
        actions={
          kb && (
            <Badge variant="secondary" className="hidden rounded-full font-mono text-[11px] font-normal sm:inline-flex">
              {kb.id}
            </Badge>
          )
        }
      />

      <ScrollArea className="min-h-0 flex-1">
        <div className="mx-auto w-full max-w-4xl space-y-6 px-4 pt-6 pb-12 sm:px-6">
          <div className="space-y-1">
            <h2 className="text-2xl font-semibold tracking-tight">{kb?.name ?? kbId}</h2>
            <p className="text-sm text-muted-foreground">
              配置当前知识库的基本信息、切片粒度、检索参数与对话系统提示词。检索参数和提示词保存后立即生效，切片参数改动需重建索引。
            </p>
          </div>

          {kb?.status === 'error' && kb.last_error && (
            <div role="alert" className="flex items-start gap-2.5 rounded-2xl border border-destructive/30 bg-destructive/5 px-4 py-3 text-sm text-destructive">
              <AlertTriangle className="mt-0.5 size-4 shrink-0" />
              <div>
                <p className="font-medium">当前知识库处于异常状态</p>
                <p className="mt-0.5 text-xs opacity-90">{kb.last_error}</p>
              </div>
            </div>
          )}

          {ingest.job && <JobCard job={ingest.job} onDismiss={ingest.dismiss} />}

          {/* 1. 基本信息与切片参数 */}
          <Card className="rounded-2xl shadow-none">
            <CardHeader>
              <CardTitle className="text-base">基本配置与切片参数</CardTitle>
              <CardDescription>名称与简介会用于默认系统提示词；切片参数决定文档入库时的切分粒度。</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-1.5">
                <label htmlFor="kb-edit-name" className="text-sm font-medium">
                  名称
                </label>
                <Input id="kb-edit-name" value={name} maxLength={64} onChange={(e) => setName(e.target.value)} />
              </div>

              <div className="space-y-1.5">
                <label htmlFor="kb-edit-desc" className="text-sm font-medium">
                  简介
                </label>
                <Textarea
                  id="kb-edit-desc"
                  rows={2}
                  maxLength={500}
                  placeholder="例如：系统架构设计师与项目管理教材"
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                />
              </div>

              <div className="grid gap-4 sm:grid-cols-2">
                <div className="space-y-1.5">
                  <label htmlFor="kb-edit-size" className="text-sm font-medium">
                    切片大小（chunk_size，100~2000 字）
                  </label>
                  <Input
                    id="kb-edit-size"
                    type="number"
                    min={100}
                    max={2000}
                    value={chunkSize}
                    onChange={(e) => setChunkSize(e.target.value)}
                  />
                </div>
                <div className="space-y-1.5">
                  <label htmlFor="kb-edit-overlap" className="text-sm font-medium">
                    切片重叠（chunk_overlap）
                  </label>
                  <Input
                    id="kb-edit-overlap"
                    type="number"
                    min={0}
                    max={1999}
                    value={chunkOverlap}
                    onChange={(e) => setChunkOverlap(e.target.value)}
                  />
                </div>
              </div>

              {invalidChunks && (
                <p className="text-xs text-destructive">切片大小需在 100~2000 之间，且重叠字数必须小于切片大小。</p>
              )}

              <div className="flex flex-wrap items-center gap-2 pt-1">
                <Button
                  disabled={!name.trim() || invalidChunks || saveBasic.isPending}
                  onClick={() => saveBasic.mutate()}
                >
                  {saveBasic.isPending ? <Loader2 className="animate-spin" /> : <Save />}
                  保存配置
                </Button>
                <Button
                  variant={needsRebuild ? 'default' : 'outline'}
                  disabled={ingest.busy || kb?.status === 'rebuilding'}
                  onClick={() => {
                    setNeedsRebuild(false)
                    ingest.rebuild.mutate()
                  }}
                >
                  {ingest.rebuild.isPending ? <Loader2 className="animate-spin" /> : <RefreshCw />}
                  全量重建索引
                </Button>
                {needsRebuild && (
                  <span className="text-xs text-warning">切片参数已更改，请点击“全量重建索引”生效。</span>
                )}
              </div>
            </CardContent>
          </Card>

          {/* 2. 库级检索参数 */}
          <Card className="rounded-2xl shadow-none">
            <CardHeader>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <CardTitle className="text-base">检索参数（库级覆盖）</CardTitle>
                  <CardDescription className="mt-1">
                    留空表示继承全局默认配置；保存后立即作用于当前库的对话、问答、命中测试与 MCP 检索，无需重建索引。
                  </CardDescription>
                </div>
                <Badge variant={hasRetrievalOverride ? 'default' : 'secondary'} className="rounded-full font-normal">
                  {hasRetrievalOverride ? '已启用库级覆盖' : '继承全局默认'}
                </Badge>
              </div>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid gap-4 sm:grid-cols-2">
                <div className="space-y-1.5">
                  <label htmlFor="kb-retrieval-mode" className="text-sm font-medium">
                    默认检索模式
                  </label>
                  <NativeSelect
                    id="kb-retrieval-mode"
                    value={retrievalMode}
                    onChange={(e) => setRetrievalMode(e.target.value as '' | RetrievalMode)}
                  >
                    <option value="">
                      继承全局{effective ? `（当前生效：${MODE_LABELS[effective.retrieval_mode]}）` : ''}
                    </option>
                    <option value="hybrid">{MODE_LABELS.hybrid}</option>
                    <option value="vector">{MODE_LABELS.vector}</option>
                    <option value="bm25">{MODE_LABELS.bm25}</option>
                  </NativeSelect>
                </div>

                <div className="space-y-1.5">
                  <label htmlFor="kb-rerank-k" className="text-sm font-medium">
                    精排返回条数（Top K，1~20）
                  </label>
                  <Input
                    id="kb-rerank-k"
                    type="number"
                    min={1}
                    max={20}
                    placeholder={effective ? `当前生效：${effective.rerank_k}` : '留空继承全局'}
                    value={rerankK}
                    onChange={(e) => setRerankK(e.target.value)}
                    className="tabular"
                  />
                </div>

                <div className="space-y-1.5">
                  <label htmlFor="kb-min-score" className="text-sm font-medium">
                    拒答阈值（min_score，0~1）
                  </label>
                  <Input
                    id="kb-min-score"
                    type="number"
                    step="0.05"
                    min={0}
                    max={1}
                    placeholder={effective ? `当前生效：${effective.min_score}` : '留空继承全局'}
                    value={minScore}
                    onChange={(e) => setMinScore(e.target.value)}
                    className="tabular"
                  />
                  <p className="text-xs text-muted-foreground">
                    最高精排得分低于该值直接拒答、不调大模型；设为 0 表示不按得分拒答。
                  </p>
                </div>

                <div className="space-y-1.5">
                  <label htmlFor="kb-context-min-score" className="text-sm font-medium">
                    上下文过滤阈值（context_min_score，0~1）
                  </label>
                  <Input
                    id="kb-context-min-score"
                    type="number"
                    step="0.05"
                    min={0}
                    max={1}
                    placeholder={effective ? `当前生效：${effective.context_min_score}` : '留空继承全局'}
                    value={contextMinScore}
                    onChange={(e) => setContextMinScore(e.target.value)}
                    className="tabular"
                  />
                  <p className="text-xs text-muted-foreground">
                    只把精排得分不低于该值的片段送给大模型（Top1 始终保留）；0 表示不过滤。
                  </p>
                </div>
              </div>

              {invalidRetrieval && (
                <p className="text-xs text-destructive">
                  请检查输入：Top K 须为 1~20 的整数，拒答阈值与上下文过滤阈值须在 0~1 之间。
                </p>
              )}

              <div className="flex flex-wrap items-center gap-2 pt-1">
                <Button disabled={invalidRetrieval || saveRetrieval.isPending} onClick={() => saveRetrieval.mutate()}>
                  {saveRetrieval.isPending ? <Loader2 className="animate-spin" /> : <Save />}
                  保存检索参数
                </Button>
                <Button
                  variant="outline"
                  disabled={!hasRetrievalOverride || resetRetrieval.isPending}
                  onClick={() => resetRetrieval.mutate()}
                >
                  {resetRetrieval.isPending ? <Loader2 className="animate-spin" /> : <RotateCcw />}
                  恢复全局默认
                </Button>
              </div>
            </CardContent>
          </Card>

          {/* 3. 自定义对话系统提示词 */}
          <Card className="rounded-2xl shadow-none">
            <CardHeader>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <CardTitle className="text-base">对话系统提示词（Custom Prompt）</CardTitle>
                  <CardDescription className="mt-1">
                    用于当前知识库的对话助手（/chat）；留空时按知识库名称和简介自动生成默认提示词。
                  </CardDescription>
                </div>
                <Badge variant={kb?.system_prompt ? 'default' : 'secondary'} className="rounded-full font-normal">
                  {kb?.system_prompt ? '已自定义' : '使用默认模板'}
                </Badge>
              </div>
            </CardHeader>
            <CardContent className="space-y-3">
              <Textarea
                id="kb-system-prompt"
                rows={8}
                maxLength={4000}
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
                placeholder={effective?.default_system_prompt ?? '留空使用默认系统提示词…'}
                className="font-mono text-xs leading-relaxed"
              />
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
                <span>自定义时建议保留调用 search_knowledge 与 [n] 引用标注要求，可先填入默认模板再修改。</span>
                <span className="tabular">{systemPrompt.length} / 4000</span>
              </div>

              <div className="flex flex-wrap items-center gap-2 pt-1">
                <Button
                  disabled={savePrompt.isPending}
                  onClick={() => savePrompt.mutate(systemPrompt.trim() || null)}
                >
                  {savePrompt.isPending ? <Loader2 className="animate-spin" /> : <Save />}
                  保存提示词
                </Button>
                {effective?.default_system_prompt && (
                  <Button
                    variant="outline"
                    type="button"
                    onClick={() => setSystemPrompt(effective.default_system_prompt)}
                  >
                    <FileText />
                    填入默认模板
                  </Button>
                )}
                {(kb?.system_prompt || systemPrompt.trim()) && (
                  <Button
                    variant="outline"
                    type="button"
                    disabled={savePrompt.isPending}
                    onClick={() => {
                      setSystemPrompt('')
                      if (kb?.system_prompt) {
                        savePrompt.mutate(null)
                      }
                    }}
                  >
                    <RotateCcw />
                    清空恢复默认
                  </Button>
                )}
              </div>
            </CardContent>
          </Card>

          {/* 4. 切片预览 */}
          <Card className="rounded-2xl shadow-none">
            <CardHeader>
              <CardTitle className="text-base">切片预览（只读）</CardTitle>
              <CardDescription>
                使用上方填写的切片大小与重叠参数试切一个文档，不向量化、不改动现有索引。
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex flex-wrap items-center gap-3">
                <NativeSelect
                  aria-label="选择预览文档"
                  value={previewDoc}
                  onChange={(e) => setPreviewDoc(e.target.value)}
                  className="max-w-xs"
                >
                  <option value="">默认（首个文档）</option>
                  {documents?.map((doc) => (
                    <option key={doc.name} value={doc.name}>
                      {displayBookName(doc.name)}
                    </option>
                  ))}
                </NativeSelect>
                <Button variant="outline" disabled={invalidChunks || preview.isPending} onClick={() => preview.mutate()}>
                  {preview.isPending ? <Loader2 className="animate-spin" /> : <Eye />}
                  预览切片
                </Button>
              </div>

              {previewResult && (
                <div className="space-y-4 rounded-xl border bg-muted/30 p-4">
                  <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-muted-foreground">
                    <span>
                      文档：<b className="font-medium text-foreground">{displayBookName(previewResult.document)}</b>
                    </span>
                    <span className="tabular">
                      片段数：<b className="font-medium text-foreground">{previewResult.chunk_count}</b>
                    </span>
                    <span className="tabular">
                      长度（min / p50 / p90 / max）：
                      <b className="font-medium text-foreground">
                        {previewResult.length_stats.min} / {previewResult.length_stats.p50} / {previewResult.length_stats.p90} / {previewResult.length_stats.max}
                      </b>
                    </span>
                    <span className="tabular">去重：{previewResult.duplicate_removed}</span>
                  </div>
                  <ul className="space-y-2.5">
                    {previewResult.samples.map((sample) => (
                      <li key={sample.index} className="rounded-xl border bg-card p-3 text-xs">
                        <div className="mb-1.5 flex flex-wrap items-center gap-2 text-muted-foreground">
                          <Badge variant="secondary" className="tabular rounded-full font-normal">
                            #{sample.index + 1}
                          </Badge>
                          <span className="tabular">{sample.length} 字</span>
                          {sample.page != null && <span className="tabular">第 {sample.page} 页</span>}
                          {sample.heading_path && <span className="truncate">{sample.heading_path}</span>}
                        </div>
                        <p className="leading-relaxed whitespace-pre-line text-foreground/90">{sample.text}</p>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </CardContent>
          </Card>

          {/* 5. 危险区：删除知识库 */}
          <Card className="rounded-2xl border-destructive/30 shadow-none">
            <CardHeader>
              <CardTitle className="text-base text-destructive">删除知识库</CardTitle>
              <CardDescription>
                永久删除「{kb?.name ?? kbId}」及其全部源文件、向量索引、会话记录、评测题集与体检报告，不可恢复。
              </CardDescription>
            </CardHeader>
            <CardContent>
              <Button
                variant="destructive"
                disabled={isLastKB || ingest.busy}
                onClick={() => {
                  setDeleteConfirmText('')
                  setDeleteDialogOpen(true)
                }}
              >
                <Trash2 />
                {isLastKB ? '不能删除最后一个知识库' : '删除此知识库'}
              </Button>
            </CardContent>
          </Card>
        </div>
      </ScrollArea>

      <AlertDialog open={deleteDialogOpen} onOpenChange={(open) => !remove.isPending && setDeleteDialogOpen(open)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>确认删除知识库？</AlertDialogTitle>
            <AlertDialogDescription>
              此操作将永久清空「{kb?.name}」的全部数据。请输入知识库名称 <b className="text-foreground">{kb?.name}</b> 以确认：
            </AlertDialogDescription>
          </AlertDialogHeader>
          <Input
            value={deleteConfirmText}
            onChange={(e) => setDeleteConfirmText(e.target.value)}
            placeholder={kb?.name}
            autoFocus
          />
          <AlertDialogFooter>
            <AlertDialogCancel disabled={remove.isPending}>取消</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={remove.isPending || deleteConfirmText.trim() !== kb?.name}
              onClick={(event) => {
                event.preventDefault()
                remove.mutate()
              }}
            >
              {remove.isPending && <Loader2 className="animate-spin" />}
              永久删除
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  )
}
