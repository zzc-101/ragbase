import { useMutation, useQueryClient } from '@tanstack/react-query'
import { AlertTriangle, BookOpen, Database, Layers, Loader2, MessageSquare, Plus, Scissors, Stethoscope, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { toast } from 'sonner'
import { SidebarTrigger } from '@/components/AppShell'
import { CreateKBDialog } from '@/components/kb/CreateKBDialog'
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
import { Card, CardContent } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { ScrollArea } from '@/components/ui/scroll-area'
import { queryKeys } from '@/hooks/queries'
import { useKB } from '@/hooks/useKB'
import { ApiError, deleteKnowledgeBase, type KnowledgeBase } from '@/lib/api'
import { cn } from '@/lib/utils'

const STATUS_META: Record<KnowledgeBase['status'], { label: string; dot: string; variant: 'secondary' | 'outline' | 'destructive' }> = {
  ready: { label: '就绪', dot: 'bg-success', variant: 'secondary' },
  rebuilding: { label: '重建中', dot: 'bg-warning', variant: 'outline' },
  error: { label: '异常', dot: 'bg-destructive', variant: 'destructive' },
}

export function KBsPage() {
  const queryClient = useQueryClient()
  const { kbId: activeKbId, kbs, isLoading, switchKB } = useKB()
  const [createOpen, setCreateOpen] = useState(false)
  const [pendingDelete, setPendingDelete] = useState<KnowledgeBase | null>(null)
  const [confirmName, setConfirmName] = useState('')

  const remove = useMutation({
    mutationFn: ({ id, confirm }: { id: string; confirm: string }) => deleteKnowledgeBase(id, confirm),
    onSuccess: (_res, { id }) => {
      toast.success(`已删除知识库「${pendingDelete?.name ?? id}」`)
      setPendingDelete(null)
      setConfirmName('')
      void queryClient.invalidateQueries({ queryKey: queryKeys.knowledgeBases })
      if (id === activeKbId) {
        const next = kbs.find((item) => item.id !== id)?.id ?? 'default'
        switchKB(next, '')
      }
    },
    onError: (error) => {
      toast.error('删除失败', { description: error instanceof ApiError ? error.message : undefined })
    },
  })

  const totalChunks = kbs.reduce((sum, item) => sum + (item.chunk_count ?? 0), 0)
  const isLastKB = kbs.length <= 1

  return (
    <div className="flex h-full min-h-0 flex-col">
      <header className="flex h-13 shrink-0 items-center justify-between gap-2 px-3 sm:px-4">
        <div className="flex min-w-0 items-center gap-2">
          <SidebarTrigger />
          <h1 className="truncate px-1.5 text-[15px] font-medium text-foreground/90">知识库管理</h1>
        </div>
        <Button size="sm" className="rounded-full" onClick={() => setCreateOpen(true)}>
          <Plus className="size-4" />
          新建知识库
        </Button>
      </header>

      <ScrollArea className="min-h-0 flex-1">
        <div className="mx-auto w-full max-w-5xl space-y-6 px-4 pt-3 pb-12 sm:px-6">
          <div className="space-y-1">
            <h2 className="text-2xl font-semibold tracking-tight">全部知识库</h2>
            <p className="tabular text-sm text-muted-foreground">
              {isLoading ? (
                '加载中…'
              ) : (
                <>
                  共 <span className="font-medium text-foreground">{kbs.length}</span> 个知识库，合计{' '}
                  <span className="font-medium text-foreground">{totalChunks.toLocaleString()}</span> 个索引片段；每个库独立隔离文档、会话、题集与切片参数。
                </>
              )}
            </p>
          </div>

          {isLoading ? (
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3" aria-hidden>
              {[0, 1, 2].map((i) => (
                <div key={i} className="h-44 animate-pulse rounded-2xl bg-muted" />
              ))}
            </div>
          ) : (
            <ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {kbs.map((item) => {
                const isCurrent = item.id === activeKbId
                const meta = STATUS_META[item.status]
                return (
                  <li key={item.id}>
                    <Card
                      className={cn(
                        'h-full gap-0 rounded-2xl border-border/75 py-0 shadow-none transition-colors duration-150 hover:border-foreground/25',
                        isCurrent && 'border-foreground/35 ring-1 ring-foreground/10',
                      )}
                    >
                      <CardContent className="flex h-full flex-col gap-4 p-5">
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0 flex-1 space-y-1">
                            <button
                              type="button"
                              onClick={() => switchKB(item.id, '/library')}
                              className="flex max-w-full items-center gap-2 text-left transition-colors hover:text-foreground/75 focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
                            >
                              <Database className="size-4 shrink-0 text-muted-foreground" />
                              <h3 className="truncate text-[15px] font-semibold">{item.name}</h3>
                            </button>
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="rounded-md bg-muted px-1.5 py-0.5 font-mono text-[11px] text-muted-foreground">
                                {item.id}
                              </span>
                              <Badge variant={meta.variant} className="gap-1.5 rounded-full px-2 py-0 text-[11px] font-normal">
                                <span className={cn('size-1.5 rounded-full', meta.dot)} aria-hidden />
                                {meta.label}
                              </Badge>
                              {isCurrent && (
                                <Badge variant="outline" className="rounded-full px-2 py-0 text-[11px] font-normal">
                                  当前
                                </Badge>
                              )}
                            </div>
                          </div>

                          <Button
                            variant="ghost"
                            size="icon-xs"
                            className="-mt-0.5 -mr-1 shrink-0 text-muted-foreground hover:text-destructive"
                            aria-label={`删除知识库 ${item.name}`}
                            disabled={isLastKB || item.status === 'rebuilding'}
                            title={isLastKB ? '不能删除最后一个知识库' : '删除知识库'}
                            onClick={() => {
                              setConfirmName('')
                              setPendingDelete(item)
                            }}
                          >
                            <Trash2 />
                          </Button>
                        </div>

                        <p className="line-clamp-2 min-h-[2.6em] text-[13px] leading-relaxed text-muted-foreground">
                          {item.description || '暂无简介（可在库设置中补充，将自动注入对话提示词）'}
                        </p>

                        {item.status === 'error' && item.last_error && (
                          <div className="flex items-start gap-1.5 rounded-lg bg-destructive/10 px-2.5 py-1.5 text-xs text-destructive">
                            <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                            <span className="line-clamp-2">{item.last_error}</span>
                          </div>
                        )}

                        <div className="mt-auto space-y-3 pt-1">
                          <div className="flex items-center justify-between text-xs text-muted-foreground">
                            <span className="inline-flex items-center gap-1.5">
                              <Layers className="size-3.5" />
                              <span className="tabular font-medium text-foreground">
                                {(item.chunk_count ?? 0).toLocaleString()}
                              </span>{' '}
                              片段
                            </span>
                            <span className="tabular inline-flex items-center gap-1">
                              <Scissors className="size-3" />
                              {item.chunk_size} / {item.chunk_overlap}
                            </span>
                          </div>

                          <div className="grid grid-cols-3 gap-1.5 border-t border-border/60 pt-3">
                            <Button
                              variant={isCurrent ? 'default' : 'outline'}
                              size="xs"
                              className="rounded-lg"
                              onClick={() => switchKB(item.id, '')}
                            >
                              <MessageSquare className="size-3.5" />
                              对话
                            </Button>
                            <Button
                              variant="outline"
                              size="xs"
                              className="rounded-lg"
                              onClick={() => switchKB(item.id, '/library')}
                            >
                              <BookOpen className="size-3.5" />
                              管理
                            </Button>
                            <Button
                              variant="outline"
                              size="xs"
                              className="rounded-lg"
                              onClick={() => switchKB(item.id, '/diagnose')}
                            >
                              <Stethoscope className="size-3.5" />
                              体检
                            </Button>
                          </div>
                        </div>
                      </CardContent>
                    </Card>
                  </li>
                )
              })}
            </ul>
          )}
        </div>
      </ScrollArea>

      <CreateKBDialog open={createOpen} onOpenChange={setCreateOpen} />

      <AlertDialog open={pendingDelete !== null} onOpenChange={(open) => !open && !remove.isPending && setPendingDelete(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>确认删除知识库？</AlertDialogTitle>
            <AlertDialogDescription>
              将永久删除「{pendingDelete?.name}」（{pendingDelete?.id}）的全部文档、索引、会话记录、评测题集与体检报告，无法恢复。请输入名称{' '}
              <b className="text-foreground">{pendingDelete?.name}</b> 以确认：
            </AlertDialogDescription>
          </AlertDialogHeader>
          <Input
            value={confirmName}
            onChange={(e) => setConfirmName(e.target.value)}
            placeholder={pendingDelete?.name}
            autoFocus
          />
          <AlertDialogFooter>
            <AlertDialogCancel disabled={remove.isPending}>取消</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={remove.isPending || confirmName.trim() !== pendingDelete?.name}
              onClick={(event) => {
                event.preventDefault()
                if (pendingDelete) remove.mutate({ id: pendingDelete.id, confirm: confirmName.trim() })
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
