import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Loader2, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { SidebarTrigger } from '@/components/AppShell'
import { QuestionTable } from '@/components/diagnose/QuestionTable'
import { ReportCompare } from '@/components/diagnose/ReportCompare'
import { ReportHistory } from '@/components/diagnose/ReportHistory'
import { ReportView } from '@/components/diagnose/ReportView'
import { RunPanel } from '@/components/diagnose/RunPanel'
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
import { Button } from '@/components/ui/button'
import { ScrollArea } from '@/components/ui/scroll-area'
import { queryKeys, useHealth, useQuestions, useReport, useReports } from '@/hooks/queries'
import { useDiagnoseJob } from '@/hooks/useDiagnoseJob'
import { useKB } from '@/hooks/useKB'
import { ApiError, deleteReport, type ReportSummary } from '@/lib/api'
import { formatDateTime } from '@/lib/time'
import { cn } from '@/lib/utils'

type TabKey = 'report' | 'history' | 'questions'

export function DiagnosePage() {
  const queryClient = useQueryClient()
  const { kbId } = useKB()
  const health = useHealth()
  const questions = useQuestions()
  const reports = useReports()

  const [tab, setTab] = useState<TabKey>('report')
  const [viewId, setViewId] = useState<number | null>(null)
  const [compareIds, setCompareIds] = useState<number[]>([])
  const [pendingDelete, setPendingDelete] = useState<ReportSummary | null>(null)
  const scrollRoot = useRef<HTMLDivElement>(null)
  const compareSection = useRef<HTMLElement>(null)

  const diagnose = useDiagnoseJob((newId) => {
    setViewId(newId)
    setTab('report')
  })

  const list = reports.data
  const effectiveViewId = list ? (list.find((item) => item.id === viewId)?.id ?? list[0]?.id ?? null) : null
  const report = useReport(effectiveViewId)

  const comparePair = list ? compareIds.filter((id) => list.some((item) => item.id === id)).sort((a, b) => a - b) : []
  const leftReport = useReport(comparePair.length === 2 ? comparePair[0] : null)
  const rightReport = useReport(comparePair.length === 2 ? comparePair[1] : null)

  const toggleCompare = (id: number) =>
    setCompareIds((current) => (current.includes(id) ? current.filter((x) => x !== id) : [...current, id].slice(-2)))

  const comparing = comparePair.length === 2
  useEffect(() => {
    if (comparing && tab === 'history') {
      compareSection.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
  }, [comparing, tab])

  const remove = useMutation({
    mutationFn: (id: number) => deleteReport(id, kbId),
    onSuccess: (_result, id) => {
      toast.success(`已删除报告 #${id}`)
      setCompareIds((current) => current.filter((x) => x !== id))
      setViewId((current) => (current === id ? null : current))
      queryClient.removeQueries({ queryKey: queryKeys.report(id) })
      void queryClient.invalidateQueries({ queryKey: queryKeys.reports(kbId) })
    },
    onError: (error, id) => {
      toast.error('删除失败', { description: error instanceof Error ? error.message : undefined })
      if (error instanceof ApiError && error.status === 404) {
        setCompareIds((current) => current.filter((x) => x !== id))
        void queryClient.invalidateQueries({ queryKey: queryKeys.reports(kbId) })
      }
    },
    onSettled: () => setPendingDelete(null),
  })

  const tabs: { key: TabKey; label: string; count?: number }[] = [
    { key: 'report', label: '运行与报告' },
    { key: 'history', label: '历史与对比', count: list?.length },
    { key: 'questions', label: '评测题集', count: questions.data?.length },
  ]

  return (
    <div className="flex h-full min-h-0 flex-col">
      <header className="flex h-13 shrink-0 items-center justify-between gap-2 px-3 sm:px-4">
        <div className="flex min-w-0 items-center gap-2">
          <SidebarTrigger />
          <h1 className="truncate px-1.5 text-[15px] font-medium text-foreground/90">检索体检</h1>
        </div>
      </header>

      <ScrollArea className="min-h-0 flex-1" viewportRef={scrollRoot}>
        <div className="mx-auto w-full max-w-4xl space-y-6 px-4 pt-3 pb-10 sm:px-6">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div className="space-y-1">
              <h2 className="text-2xl font-semibold tracking-tight">体检与评测</h2>
              <p className="text-sm text-muted-foreground">
                用题集测一遍检索的质量和速度，得到参数现状与调整建议；改过参数后重新体检并排对比。
              </p>
            </div>

            <div role="tablist" aria-label="体检分区" className="inline-flex rounded-full bg-muted p-1">
              {tabs.map((item) => {
                const active = tab === item.key
                return (
                  <button
                    key={item.key}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => setTab(item.key)}
                    className={cn(
                      'inline-flex h-8 items-center gap-1.5 rounded-full px-3.5 text-xs font-medium transition-colors focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none',
                      active ? 'bg-background text-foreground shadow-xs' : 'text-muted-foreground hover:text-foreground',
                    )}
                  >
                    <span>{item.label}</span>
                    {item.count != null && item.count > 0 && (
                      <span className="tabular text-[11px] opacity-75">{item.count}</span>
                    )}
                  </button>
                )
              })}
            </div>
          </div>

          {tab === 'report' && (
            <div className="space-y-6">
              <RunPanel
                defaultMode={health.data?.mode}
                questionCount={questions.data?.length}
                job={diagnose.job}
                busy={diagnose.busy}
                starting={diagnose.start.isPending}
                onStart={(body) => diagnose.start.mutate(body)}
                onDismiss={diagnose.dismiss}
                onGoQuestions={() => setTab('questions')}
              />

              <section className="space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-medium text-muted-foreground">
                    {report.data ? `当前查看：报告 #${report.data.id}` : '最新报告'}
                  </h3>
                  {list && list.length > 1 && (
                    <Button variant="ghost" size="xs" onClick={() => setTab('history')}>
                      查看全部 {list.length} 份历史 →
                    </Button>
                  )}
                </div>
                {reports.isLoading && <div className="h-40 animate-pulse rounded-2xl bg-muted" aria-hidden />}
                {reports.isError && (
                  <div className="rounded-2xl border border-dashed px-6 py-8 text-center text-sm text-muted-foreground">
                    {reports.error instanceof Error ? reports.error.message : '加载失败'}
                    <div className="mt-3">
                      <Button variant="outline" size="sm" onClick={() => void reports.refetch()}>
                        重试
                      </Button>
                    </div>
                  </div>
                )}
                {list && list.length === 0 && (
                  <div className="rounded-2xl border border-dashed px-6 py-10 text-center text-sm text-muted-foreground">
                    还没有体检报告。点上面的“开始体检”生成第一份（命令行 ragbase diagnose 的结果也会出现在这里）。
                  </div>
                )}
                {list && list.length > 0 && report.isLoading && (
                  <div className="h-40 animate-pulse rounded-2xl bg-muted" aria-hidden />
                )}
                {report.isError && (
                  <div className="rounded-2xl border border-dashed px-6 py-8 text-center text-sm text-muted-foreground">
                    无法加载报告：{report.error instanceof Error ? report.error.message : '未知错误'}
                    <div className="mt-3">
                      <Button variant="outline" size="sm" onClick={() => void report.refetch()}>
                        重试
                      </Button>
                    </div>
                  </div>
                )}
                {report.data && <ReportView report={report.data} />}
              </section>
            </div>
          )}

          {tab === 'history' && (
            <div className="space-y-6">
              {list && list.length > 0 ? (
                <ReportHistory
                  reports={list}
                  viewingId={effectiveViewId}
                  compareIds={comparePair}
                  onView={(id) => {
                    setViewId(id)
                    setTab('report')
                    scrollRoot.current?.scrollTo({ top: 0, behavior: 'smooth' })
                  }}
                  onToggleCompare={toggleCompare}
                  onDelete={setPendingDelete}
                />
              ) : (
                <div className="rounded-2xl border border-dashed px-6 py-10 text-center text-sm text-muted-foreground">
                  还没有历史体检报告。
                </div>
              )}

              {comparing && (
                <section ref={compareSection} className="scroll-mt-4 space-y-3">
                  <div className="flex items-center justify-between gap-3">
                    <h3 className="text-base font-semibold">报告对比</h3>
                    <Button variant="ghost" size="sm" onClick={() => setCompareIds([])}>
                      <X />
                      退出对比
                    </Button>
                  </div>
                  {leftReport.data && rightReport.data ? (
                    <ReportCompare left={leftReport.data} right={rightReport.data} />
                  ) : leftReport.isError || rightReport.isError ? (
                    <div className="rounded-2xl border border-dashed px-6 py-8 text-center text-sm text-muted-foreground">
                      无法加载报告，请稍后重试。
                    </div>
                  ) : (
                    <div className="flex h-40 items-center justify-center rounded-2xl bg-muted/50 text-sm text-muted-foreground">
                      <Loader2 className="mr-2 size-4 animate-spin" />
                      加载中…
                    </div>
                  )}
                </section>
              )}
            </div>
          )}

          {tab === 'questions' && <QuestionTable />}
        </div>
      </ScrollArea>

      <AlertDialog open={pendingDelete !== null} onOpenChange={(open) => !open && !remove.isPending && setPendingDelete(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>删除这份报告？</AlertDialogTitle>
            <AlertDialogDescription>
              将删除报告 #{pendingDelete?.id}（{pendingDelete && formatDateTime(pendingDelete.created_at)}）。此操作无法撤销。
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={remove.isPending}>取消</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={remove.isPending}
              onClick={(event) => {
                event.preventDefault()
                if (pendingDelete) remove.mutate(pendingDelete.id)
              }}
            >
              {remove.isPending && <Loader2 className="animate-spin" />}
              删除
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  )
}
