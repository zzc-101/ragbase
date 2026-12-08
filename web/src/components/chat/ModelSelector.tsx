import { Check, ChevronDown, Cpu, SlidersHorizontal } from 'lucide-react'
import { useEffect } from 'react'
import { useNavigate } from 'react-router'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { useLLMModels } from '@/hooks/queries'
import { useChat } from '@/hooks/useChat'

/** 对话页顶部模型切换器：跟随系统配置页里的多模型列表，实时切换无需重启。 */
export function ModelSelector() {
  const navigate = useNavigate()
  const { data } = useLLMModels()
  const { selectedModelId, setSelectedModelId } = useChat()

  const items = data?.items ?? []
  const defaultId = data?.active_default_id ?? undefined

  // 若本地记住的模型已被删除，自动回退到系统默认
  useEffect(() => {
    if (!data || !selectedModelId) return
    if (!data.items.some((item) => item.id === selectedModelId)) {
      setSelectedModelId(undefined)
    }
  }, [data, selectedModelId, setSelectedModelId])

  if (!data) return null

  const activeId = selectedModelId ?? defaultId
  const current = items.find((item) => item.id === activeId) ?? items[0]

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <button
          type="button"
          aria-label="选择对话模型"
          className="inline-flex h-8 max-w-[200px] items-center gap-1.5 rounded-full border border-border/75 bg-background px-2.5 text-xs font-medium text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
        >
          <Cpu className="size-3.5 shrink-0" />
          <span className="truncate">{current ? current.name : '未配置模型'}</span>
          <ChevronDown className="size-3.5 shrink-0 opacity-70" />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="w-64 rounded-2xl p-1.5">
        <DropdownMenuLabel className="px-2.5 py-1.5 text-xs font-normal text-muted-foreground">
          对话模型
        </DropdownMenuLabel>
        {items.length === 0 ? (
          <div className="px-2.5 py-3 text-xs text-muted-foreground">尚未配置任何对话模型</div>
        ) : (
          items.map((item) => {
            const isSelected = item.id === activeId
            return (
              <DropdownMenuItem
                key={item.id}
                className="rounded-xl px-2.5 py-2"
                onSelect={() => setSelectedModelId(item.id === defaultId ? undefined : item.id)}
              >
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-1.5">
                    <span className="truncate text-sm font-medium">{item.name}</span>
                    {item.is_default && (
                      <span className="shrink-0 rounded-full bg-muted px-1.5 py-0.5 text-[10px] text-muted-foreground">
                        默认
                      </span>
                    )}
                  </div>
                  <p className="truncate font-mono text-[11px] text-muted-foreground">{item.model}</p>
                </div>
                {isSelected && <Check className="size-4 shrink-0" />}
              </DropdownMenuItem>
            )
          })
        )}
        <DropdownMenuSeparator />
        <DropdownMenuItem className="rounded-xl px-2.5 py-2" onSelect={() => navigate('/settings')}>
          <SlidersHorizontal className="size-4" />
          <span>管理模型与系统配置</span>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
