import { useMutation, useQueryClient } from '@tanstack/react-query'
import { AlertTriangle, Eye, Loader2, RefreshCw, Save, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import { SidebarTrigger } from '@/components/AppShell'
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
} from '@/lib/api'
import { displayBookName } from '@/lib/books'

export function KBSettingsPage() {
  const queryClient = useQueryClient()
  const { kbId, kb, kbs, switchKB } = useKB()
  const { data: documents } = useDocuments()
  const ingest = useIngestJob()

  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [chunkSize, setChunkSize] = useState('500')
  const [chunkOverlap, setChunkOverlap] = useState('50')
  const [needsRebuild, setNeedsRebuild] = useState(false)

  const [previewDoc, setPreviewDoc] = useState('')
  const [previewResult, setPreviewResult] = useState<ChunkPreviewResponse | null>(null)

  const [deleteDialogOpen, setDeleteDialogOpen] = useState(false)
  const [deleteConfirmText, setDeleteConfirmText] = useState('')

  useEffect(() => {
    if (!kb) return
    setName(kb.name)
    setDescription(kb.description)
    setChunkSize(String(kb.chunk_size))
    setChunkOverlap(String(kb.chunk_overlap))
    setNeedsRebuild(false)
    setPreviewResult(null)
  }, [kb])

  const save = useMutation({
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
        toast.success('已保存知识库设置')
      }
    },
    onError: (error) => {
      toast.error('保存失败', { description: error instanceof ApiError ? error.message : '请检查输入' })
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

  const isLastKB = kbs.length <= 1

  return (
    <div className="flex h-full min-h-0 flex-col">
      <header className="flex h-13 shrink-0 items-center justify-between gap-2 px-3 sm:px-4">
        <div className="flex min-w-0 items-center gap-2">
          <SidebarTrigger />
          <h1 className="truncate px-1.5 text-[15px] font-medium text-foreground/90">知识库设置</h1>
        </div>
        {kb && (
          <Badge variant="secondary" className="rounded-full font-normal">
            ID: {kb.id}
          </Badge>
        )}
      </header>

      <ScrollArea className="min-h-0 flex-1">
        <div className="mx-auto w-full max-w-4xl space-y-6 px-4 pt-3 pb-12 sm:px-6">
          <div className="space-y-1">
            <h2 className="text-2xl font-semibold tracking-tight">{kb?.name ?? kbId}</h2>
            <p className="text-sm text-muted-foreground">
              配置当前知识库的名称、对话简介与切片参数；修改切片参数后需手动重建索引才会生效。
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

          {/* 基本信息与切片参数 */}
          <Card className="rounded-2xl shadow-none">
            <CardHeader>
              <CardTitle className="text-base">基本配置与切片参数</CardTitle>
              <CardDescription>简介会注入对话 Agent 的系统提示词；切片参数决定文档切分粒度。</CardDescription>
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
                  disabled={!name.trim() || invalidChunks || save.isPending}
                  onClick={() => save.mutate()}
                >
                  {save.isPending ? <Loader2 className="animate-spin" /> : <Save />}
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

          {/* 切片预览 */}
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

          {/* 危险区：删除知识库 */}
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
