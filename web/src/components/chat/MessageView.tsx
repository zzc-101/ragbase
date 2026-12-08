import { AlertCircle, BookOpenText, Check, Copy, RotateCcw } from 'lucide-react'
import { lazy, memo, Suspense, useState } from 'react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import type { ChatMessage } from '@/lib/chat-types'
import { copyText } from '@/lib/clipboard'
import { formatDuration } from '@/lib/time'
import { ThinkingBlock } from './ThinkingBlock'
import { ToolSteps } from './ToolSteps'

const AnswerMarkdown = lazy(() => import('./AnswerMarkdown').then((m) => ({ default: m.AnswerMarkdown })))

interface Props {
  message: ChatMessage
  onSelectCitation: (messageId: string, n: number) => void
  onOpenSources: (messageId: string) => void
  onRetry: (messageId: string) => void
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false)
  return (
    <Button
      variant="ghost"
      size="icon-xs"
      aria-label="复制回答"
      className="text-muted-foreground hover:text-foreground"
      onClick={async () => {
        if (await copyText(text)) {
          setCopied(true)
          setTimeout(() => setCopied(false), 1500)
        } else {
          toast.error('复制失败，请手动选择文字')
        }
      }}
    >
      {copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
    </Button>
  )
}

export const MessageView = memo(function MessageView({ message, onSelectCitation, onOpenSources, onRetry }: Props) {
  if (message.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-[80%] rounded-3xl bg-user-bubble px-5 py-2.5 text-[15px] leading-relaxed whitespace-pre-wrap break-words text-foreground">
          {message.content}
        </div>
      </div>
    )
  }

  const streaming = message.status === 'streaming'
  const hasText = message.content.trim().length > 0
  const hasThinking = Boolean(message.thinking?.trim())
  const hasRunningStep = message.steps.some((step) => step.status === 'running')

  return (
    <article className="min-w-0" aria-busy={streaming}>
      <ToolSteps steps={message.steps} />
      {hasThinking && (
        <ThinkingBlock
          thinking={message.thinking!}
          active={streaming && !hasText && !hasRunningStep}
          thinkingMs={message.thinkingMs}
        />
      )}
      {hasText ? (
        <Suspense fallback={<div className="answer whitespace-pre-wrap">{message.content}</div>}>
          <AnswerMarkdown
            content={message.content}
            citations={message.citations}
            streaming={streaming}
            onSelectCitation={(n) => onSelectCitation(message.id, n)}
          />
        </Suspense>
      ) : (
        streaming &&
        !hasRunningStep &&
        !hasThinking && (
          <p className="inline-flex items-center gap-2 text-sm text-muted-foreground" aria-label="正在思考">
            <span className="size-2 animate-pulse rounded-full bg-foreground/60" aria-hidden />
            <span>正在思考…</span>
          </p>
        )
      )}

      {message.status === 'stopped' && <p className="mt-2 text-xs text-muted-foreground">已停止生成</p>}

      {message.status === 'error' && (
        <div
          role="alert"
          className="mt-3 flex items-start gap-2.5 rounded-2xl border border-destructive/30 bg-destructive/5 px-4 py-3 text-sm"
        >
          <AlertCircle className="mt-0.5 size-4 shrink-0 text-destructive" />
          <div className="min-w-0 flex-1">
            <p className="text-destructive">{message.error}</p>
          </div>
          <Button variant="outline" size="xs" onClick={() => onRetry(message.id)}>
            <RotateCcw />
            重试
          </Button>
        </div>
      )}

      {message.status === 'done' && hasText && (
        <footer className="mt-2.5 flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
          <CopyButton text={message.content} />
          {message.citations.length > 0 && (
            <button
              type="button"
              onClick={() => onOpenSources(message.id)}
              className="inline-flex h-7 items-center gap-1.5 rounded-full border border-border/80 px-2.5 text-xs font-medium text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
            >
              <BookOpenText className="size-3.5" />
              <span>依据</span>
              <span className="tabular">{message.citations.length}</span>
            </button>
          )}
          {message.tookMs != null && <span className="tabular px-1 text-[11px] text-muted-foreground/75">{formatDuration(message.tookMs)}</span>}
        </footer>
      )}
    </article>
  )
})
