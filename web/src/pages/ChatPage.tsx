import { AlertTriangle, BookOpenText, Loader2 } from 'lucide-react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { useNavigate, useParams } from 'react-router'
import { SidebarTrigger } from '@/components/AppShell'
import { Composer } from '@/components/chat/Composer'
import { EmptyState } from '@/components/chat/EmptyState'
import { MessageList } from '@/components/chat/MessageList'
import { ModelSelector } from '@/components/chat/ModelSelector'
import { SourcesPanel } from '@/components/chat/SourcesPanel'
import { KBSelector } from '@/components/kb/KBSelector'
import { Button } from '@/components/ui/button'
import { Sheet, SheetContent, SheetDescription, SheetTitle } from '@/components/ui/sheet'
import { useHealth, useSessions } from '@/hooks/queries'
import { useChat } from '@/hooks/useChat'
import { useKB } from '@/hooks/useKB'
import { useMediaQuery } from '@/hooks/useMediaQuery'
import { cn } from '@/lib/utils'

export function ChatPage() {
  const { sessionId: routeId } = useParams()
  const navigate = useNavigate()
  const { basePath } = useKB()
  const chat = useChat()
  const { data: sessions } = useSessions()
  const { data: health } = useHealth()

  const wideSources = useMediaQuery('(min-width: 1280px)')
  const [panelOpen, setPanelOpen] = useState(false)
  const [sourcesSheet, setSourcesSheet] = useState(false)
  const [selection, setSelection] = useState<{ key: string; messageId: string; n: number | null } | null>(null)

  const { syncRoute } = chat
  useEffect(() => {
    syncRoute(routeId)
  }, [routeId, syncRoute])

  const lastCited = useMemo(
    () => [...chat.messages].reverse().find((m) => m.role === 'assistant' && m.citations.length > 0),
    [chat.messages],
  )
  const selectionKey = `${routeId ?? ''}|${lastCited?.id ?? ''}`
  const activeSelection = selection?.key === selectionKey ? selection : null
  const shown = chat.messages.find((m) => m.id === activeSelection?.messageId) ?? lastCited
  const selectedN = activeSelection?.n ?? null

  const openSources = useCallback(
    (messageId: string, n: number | null) => {
      setSelection({ key: selectionKey, messageId, n })
      if (wideSources) setPanelOpen(true)
      else setSourcesSheet(true)
    },
    [wideSources, selectionKey],
  )
  const onSelectCitation = useCallback((messageId: string, n: number) => openSources(messageId, n), [openSources])
  const onOpenSources = useCallback((messageId: string) => openSources(messageId, null), [openSources])

  const title = sessions?.find((s) => s.session_id === chat.sessionId)?.title
  const empty = chat.messages.length === 0
  const agentDown = health && !(health.status === 'ok' && health.agent_ready)
  const citationCount = shown?.citations.length ?? 0

  const panel = (onClose?: () => void) => (
    <SourcesPanel
      citations={shown?.citations ?? []}
      selectedN={selectedN}
      hasAnswer={shown !== undefined}
      onClose={onClose}
    />
  )

  return (
    <div className="flex h-full min-h-0">
      <section className="flex min-w-0 flex-1 flex-col">
        {/* 单层极简顶栏：ChatGPT 风格左上角知识库切换器 */}
        <header className="flex h-13 shrink-0 items-center justify-between gap-2 px-3 sm:px-4">
          <div className="flex min-w-0 items-center gap-1.5">
            <SidebarTrigger />
            <KBSelector mode="chat" />
            <ModelSelector />
            {title && (
              <>
                <span className="hidden text-muted-foreground/40 sm:inline" aria-hidden>
                  /
                </span>
                <span className="hidden truncate text-sm text-muted-foreground sm:inline">{title}</span>
              </>
            )}
          </div>

          {(citationCount > 0 || panelOpen) && (
            <button
              type="button"
              aria-label={wideSources && panelOpen ? '收起依据面板' : '查看依据'}
              aria-pressed={wideSources ? panelOpen : sourcesSheet}
              onClick={() => (wideSources ? setPanelOpen(!panelOpen) : setSourcesSheet(true))}
              className={cn(
                'inline-flex h-8 items-center gap-1.5 rounded-full border px-3 text-xs font-medium transition-colors focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none',
                wideSources && panelOpen
                  ? 'border-foreground/25 bg-accent text-foreground'
                  : 'border-border/80 text-muted-foreground hover:bg-accent hover:text-foreground',
              )}
            >
              <BookOpenText className="size-3.5" />
              <span>依据</span>
              {citationCount > 0 && <span className="tabular">{citationCount}</span>}
            </button>
          )}
        </header>

        {agentDown && (
          <div role="status" className="mx-auto mb-2 flex w-full max-w-[768px] items-center gap-2 rounded-xl border border-warning/30 bg-warning/10 px-4 py-2 text-xs text-warning">
            <AlertTriangle className="size-4 shrink-0" />
            {health?.status === 'ok' ? '大模型未配置，暂时不能对话（仍可在知识库管理中维护文档）。' : '当前知识库索引尚未就绪，请先在知识库管理中上传文档。'}
          </div>
        )}

        {chat.historyLoading ? (
          <div className="flex flex-1 items-center justify-center text-sm text-muted-foreground">
            <Loader2 className="mr-2 size-4 animate-spin" />
            加载会话…
          </div>
        ) : chat.historyError ? (
          <div className="flex flex-1 flex-col items-center justify-center gap-3 px-6 text-center">
            <p className="max-w-sm text-sm text-muted-foreground">{chat.historyError}</p>
            <Button variant="outline" size="sm" onClick={() => navigate(basePath)}>
              开始新对话
            </Button>
          </div>
        ) : empty ? (
          <EmptyState
            onAsk={(q) => void chat.send(q)}
            disabled={chat.streaming}
            composer={
              <Composer
                centered
                streaming={chat.streaming}
                sources={chat.selectedSources}
                onSourcesChange={chat.setSelectedSources}
                onSend={(text) => void chat.send(text)}
                onStop={chat.stop}
              />
            }
          />
        ) : (
          <>
            <MessageList
              messages={chat.messages}
              streaming={chat.streaming}
              onSelectCitation={onSelectCitation}
              onOpenSources={onOpenSources}
              onRetry={chat.retry}
            />
            <Composer
              streaming={chat.streaming}
              sources={chat.selectedSources}
              onSourcesChange={chat.setSelectedSources}
              onSend={(text) => void chat.send(text)}
              onStop={chat.stop}
            />
          </>
        )}
      </section>

      {wideSources && panelOpen && (
        <aside className="w-[360px] shrink-0 border-l border-border/60" aria-label="依据">
          {panel(() => setPanelOpen(false))}
        </aside>
      )}

      {!wideSources && (
        <Sheet open={sourcesSheet} onOpenChange={setSourcesSheet}>
          <SheetContent side="right" className="w-[min(92vw,380px)] p-0" showCloseButton={false}>
            <SheetTitle className="sr-only">依据</SheetTitle>
            <SheetDescription className="sr-only">本条回答引用的教材片段</SheetDescription>
            {panel(() => setSourcesSheet(false))}
          </SheetContent>
        </Sheet>
      )}
    </div>
  )
}
