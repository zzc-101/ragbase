import { ArrowUp, Square } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { ScopePopover } from './ScopePopover'

const MAX_LENGTH = 2000 // 与后端 ChatRequest.message 的上限一致

interface Props {
  streaming: boolean
  sources: string[]
  onSourcesChange: (sources: string[]) => void
  onSend: (text: string) => void
  onStop: () => void
  /** 空对话居中态：去掉外层底部留白与快捷键提示 */
  centered?: boolean
}

export function Composer({ streaming, sources, onSourcesChange, onSend, onStop, centered = false }: Props) {
  const [value, setValue] = useState('')
  const area = useRef<HTMLTextAreaElement>(null)
  const composing = useRef(false)

  useEffect(() => {
    const el = area.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${el.scrollHeight}px`
  }, [value])

  const canSend = value.trim().length > 0 && !streaming

  const submit = () => {
    if (!canSend) return
    onSend(value)
    setValue('')
  }

  return (
    <div className={cn('w-full shrink-0', centered ? '' : 'bg-background px-3 pt-2 pb-3 sm:px-4 sm:pb-4')}>
      <div className="mx-auto w-full max-w-[768px]">
        <div
          className={cn(
            'rounded-[26px] border border-border/90 bg-composer shadow-[0_2px_12px_rgba(0,0,0,0.05)] transition-[border-color,box-shadow] duration-150',
            'focus-within:border-foreground/25 focus-within:shadow-[0_4px_20px_rgba(0,0,0,0.08)]',
            'dark:border-white/10 dark:shadow-none dark:focus-within:border-white/20',
          )}
        >
          <textarea
            ref={area}
            value={value}
            rows={1}
            maxLength={MAX_LENGTH}
            placeholder="向知识库提问…"
            aria-label="输入问题"
            onChange={(event) => setValue(event.target.value)}
            onCompositionStart={() => (composing.current = true)}
            onCompositionEnd={() => (composing.current = false)}
            onKeyDown={(event) => {
              if (event.key !== 'Enter' || event.shiftKey) return
              if (composing.current || event.nativeEvent.isComposing || event.keyCode === 229) return
              event.preventDefault()
              submit()
            }}
            className="block max-h-48 min-h-[3rem] w-full resize-none bg-transparent px-5 pt-3.5 pb-1.5 text-[15px] leading-relaxed outline-none placeholder:text-muted-foreground"
          />
          <div className="flex items-center justify-between px-3 pb-2.5">
            <ScopePopover selected={sources} onChange={onSourcesChange} />
            <div className="flex items-center gap-2">
              {value.length > MAX_LENGTH * 0.9 && (
                <span className={cn('tabular text-xs', value.length >= MAX_LENGTH ? 'text-destructive' : 'text-muted-foreground')}>
                  {value.length}/{MAX_LENGTH}
                </span>
              )}
              {streaming ? (
                <Button
                  size="icon-sm"
                  className="size-8 rounded-full"
                  onClick={onStop}
                  aria-label="停止生成"
                >
                  <Square className="size-3.5 fill-current" />
                </Button>
              ) : (
                <Button
                  size="icon-sm"
                  className="size-8 rounded-full"
                  onClick={submit}
                  disabled={!canSend}
                  aria-label="发送"
                >
                  <ArrowUp className="size-4" />
                </Button>
              )}
            </div>
          </div>
        </div>
        {!centered && (
          <p className="mt-2 text-center text-[11px] text-muted-foreground/80">
            回答基于知识库检索片段生成，请结合引用原文核对
          </p>
        )}
      </div>
    </div>
  )
}
