import { Brain, ChevronRight } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { cn } from '@/lib/utils'

interface Props {
  thinking: string
  /** 是否仍在思考阶段（尚未开始吐正文且仍在流式生成） */
  active: boolean
  thinkingMs?: number
}

function formatThinkingLabel(active: boolean, thinkingMs?: number): string {
  if (active) return '思考中…'
  if (thinkingMs != null) {
    const seconds = Math.max(1, Math.round(thinkingMs / 1000))
    return `已深度思考 ${seconds} 秒`
  }
  return '思考过程'
}

/** 折叠式流式思考过程（ChatGPT 风格）：思考中自动展开并跟随滚动，正文开始输出后自动收起，随时可手动展开查看。 */
export function ThinkingBlock({ thinking, active, thinkingMs }: Props) {
  const [userToggled, setUserToggled] = useState(false)
  const [open, setOpen] = useState(active)
  const scrollRef = useRef<HTMLDivElement>(null)

  // 未手动干预时：思考中保持展开，正文开始输出 / 结束后自动收起
  useEffect(() => {
    if (!userToggled) setOpen(active)
  }, [active, userToggled])

  // 流式思考展开时自动滚到底部
  useEffect(() => {
    if (active && open && scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight
    }
  }, [thinking, active, open])

  if (!thinking.trim()) return null

  const label = formatThinkingLabel(active, thinkingMs)

  return (
    <Collapsible
      open={open}
      onOpenChange={(next) => {
        setUserToggled(true)
        setOpen(next)
      }}
      className="mb-3 text-[13px] text-muted-foreground"
    >
      <CollapsibleTrigger
        className="group inline-flex max-w-full items-center gap-1.5 rounded-md py-0.5 text-left transition-colors hover:text-foreground focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
        aria-label={open ? '收起思考过程' : '展开思考过程'}
      >
        {active ? (
          <span className="size-2 shrink-0 animate-pulse rounded-full bg-foreground/70" aria-hidden />
        ) : (
          <Brain className="size-3.5 shrink-0" />
        )}
        <span className={cn('font-medium', active && 'text-foreground/85')}>{label}</span>
        <ChevronRight className={cn('size-3.5 shrink-0 transition-transform duration-150', open && 'rotate-90')} />
      </CollapsibleTrigger>
      <CollapsibleContent>
        <div
          ref={scrollRef}
          className="mt-1.5 max-h-64 overflow-y-auto border-l-2 border-border/80 pl-3 text-[13px] leading-relaxed whitespace-pre-wrap break-words text-muted-foreground/90"
        >
          {thinking}
        </div>
      </CollapsibleContent>
    </Collapsible>
  )
}
