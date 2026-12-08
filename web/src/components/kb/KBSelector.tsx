import { Check, ChevronDown, Database, Plus } from 'lucide-react'
import { useState } from 'react'
import { useNavigate } from 'react-router'
import { CreateKBDialog } from '@/components/kb/CreateKBDialog'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { useKB } from '@/hooks/useKB'
import type { KnowledgeBase } from '@/lib/api'
import { cn } from '@/lib/utils'

const KB_DOT: Record<KnowledgeBase['status'], string> = {
  ready: 'bg-success',
  rebuilding: 'bg-warning',
  error: 'bg-destructive',
}

interface Props {
  /** chat：切换知识库时进入新对话；manage：保持当前管理子页（文档/体检/设置） */
  mode?: 'chat' | 'manage'
}

/** ChatGPT 顶栏风格知识库选择器（类似 ChatGPT 左上角模型下拉）。 */
export function KBSelector({ mode = 'chat' }: Props) {
  const navigate = useNavigate()
  const { kbId, kb, kbs, switchKB } = useKB()
  const [createOpen, setCreateOpen] = useState(false)

  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <button
            type="button"
            aria-label="选择知识库"
            className="inline-flex h-9 max-w-[240px] items-center gap-2 rounded-xl px-2.5 text-[15px] font-medium text-foreground transition-colors hover:bg-accent focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
          >
            <span className={cn('size-2 shrink-0 rounded-full', KB_DOT[kb?.status ?? 'ready'])} aria-hidden />
            <span className="truncate">{kb?.name ?? kbId}</span>
            <ChevronDown className="size-4 shrink-0 text-muted-foreground" />
          </button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="start" className="w-64 rounded-2xl p-1.5">
          <DropdownMenuLabel className="px-2.5 py-1.5 text-xs font-normal text-muted-foreground">
            选择知识库
          </DropdownMenuLabel>
          {kbs.map((item) => (
            <DropdownMenuItem
              key={item.id}
              className="rounded-xl px-2.5 py-2"
              onSelect={() => switchKB(item.id, mode === 'chat' ? '' : undefined)}
            >
              <span className={cn('size-2 shrink-0 rounded-full', KB_DOT[item.status])} aria-hidden />
              <div className="min-w-0 flex-1">
                <p className="truncate text-sm font-medium">{item.name}</p>
                <p className="tabular truncate text-[11px] text-muted-foreground">
                  {(item.chunk_count ?? 0).toLocaleString()} 片段 · 切片 {item.chunk_size}/{item.chunk_overlap}
                </p>
              </div>
              {item.id === kbId && <Check className="size-4 shrink-0" />}
            </DropdownMenuItem>
          ))}
          <DropdownMenuSeparator />
          <DropdownMenuItem className="rounded-xl px-2.5 py-2" onSelect={() => navigate('/kbs')}>
            <Database className="size-4" />
            <span>管理全部知识库</span>
          </DropdownMenuItem>
          <DropdownMenuItem className="rounded-xl px-2.5 py-2" onSelect={() => setCreateOpen(true)}>
            <Plus className="size-4" />
            <span>新建知识库</span>
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>

      <CreateKBDialog open={createOpen} onOpenChange={setCreateOpen} />
    </>
  )
}
