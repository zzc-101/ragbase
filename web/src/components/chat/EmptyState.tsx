import type { ReactNode } from 'react'

const EXAMPLES = [
  '挣值分析中 CPI 小于 1 说明什么？',
  'TOGAF 的 ADM 包括哪些阶段？',
  '关键路径法如何计算总浮动时间？',
  '什么是软件架构风格？',
]

interface Props {
  onAsk: (question: string) => void
  disabled?: boolean
  composer: ReactNode
}

export function EmptyState({ onAsk, disabled, composer }: Props) {
  return (
    <div className="flex min-h-0 flex-1 flex-col items-center justify-center overflow-y-auto px-4 pb-16">
      <div className="flex w-full max-w-[768px] flex-col items-center">
        <h1 className="mb-7 text-center text-[28px] font-semibold tracking-tight text-foreground sm:text-[32px]">
          有什么我可以帮你的？
        </h1>
        {composer}
        <div className="mt-5 flex flex-wrap items-center justify-center gap-2">
          {EXAMPLES.map((question) => (
            <button
              key={question}
              type="button"
              disabled={disabled}
              onClick={() => onAsk(question)}
              className="rounded-full border border-border/80 bg-background px-3.5 py-1.5 text-[13px] text-muted-foreground transition-colors duration-150 hover:bg-accent hover:text-foreground focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none disabled:opacity-50"
            >
              {question}
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}
