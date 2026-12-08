import { useMutation, useQueryClient } from '@tanstack/react-query'
import { BookOpen, Check, ChevronsUpDown, PanelLeftClose, Plus, Settings, SquarePen, Stethoscope, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router'
import { toast } from 'sonner'
import { CreateKBDialog } from '@/components/kb/CreateKBDialog'
import { StatusPill } from '@/components/StatusPill'
import { ThemeToggle } from '@/components/ThemeToggle'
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
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { queryKeys, useDocuments, useSessions } from '@/hooks/queries'
import { useChat } from '@/hooks/useChat'
import { useKB } from '@/hooks/useKB'
import { ApiError, deleteSession, type KnowledgeBase, type SessionSummary } from '@/lib/api'
import { cn } from '@/lib/utils'

interface Props {
  onNavigate?: () => void
  onCollapse?: () => void
}

const KB_DOT: Record<KnowledgeBase['status'], string> = {
  ready: 'bg-success',
  rebuilding: 'bg-warning',
  error: 'bg-destructive',
}

function BrandMark() {
  return (
    <span className="grid size-7 place-items-center rounded-lg bg-foreground text-background" aria-hidden>
      <span className="grid gap-[2.5px]">
        <span className="block h-[2px] w-3 rounded-full bg-current" />
        <span className="block h-[2px] w-3 rounded-full bg-current opacity-80" />
        <span className="block h-[2px] w-2 rounded-full bg-current opacity-60" />
      </span>
    </span>
  )
}

export function SessionSidebar({ onNavigate, onCollapse }: Props) {
  const { pathname } = useLocation()
  const { kbId, kb, kbs, basePath, switchKB } = useKB()
  const { sessionId: activeChatId, forget } = useChat()
  const { data: sessions, isLoading, isError } = useSessions()
  const { data: documents } = useDocuments()
  const queryClient = useQueryClient()
  const navigate = useNavigate()
  const [pendingDelete, setPendingDelete] = useState<SessionSummary | null>(null)
  const [createOpen, setCreateOpen] = useState(false)

  const inLibrary = pathname.endsWith('/library')
  const inDiagnose = pathname.endsWith('/diagnose')
  const inSettings = pathname.endsWith('/settings')
  const inNewChat = !inLibrary && !inDiagnose && !inSettings && !pathname.includes('/c/')

  const remove = useMutation({
    mutationFn: async (id: string) => {
      try {
        await deleteSession(id)
      } catch (error) {
        if (!(error instanceof ApiError && error.status === 404)) throw error
      }
      return id
    },
    onSuccess: (id) => {
      forget(id)
      void queryClient.invalidateQueries({ queryKey: queryKeys.sessions(kbId) })
      if (id === activeChatId) navigate(basePath)
      toast.success('已删除会话')
    },
    onError: (error) => toast.error('删除失败', { description: error instanceof Error ? error.message : undefined }),
    onSettled: () => setPendingDelete(null),
  })

  const navItemClass = (active: boolean) =>
    cn(
      'flex h-9 items-center gap-2.5 rounded-lg px-2.5 text-sm transition-colors duration-150 focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none',
      active ? 'bg-accent font-medium text-foreground' : 'text-foreground/85 hover:bg-accent/70 hover:text-foreground',
    )

  return (
    <div className="flex h-full min-h-0 flex-col bg-sidebar text-foreground">
      {/* 顶部栏：品牌 + 收起 */}
      <div className="flex h-13 shrink-0 items-center justify-between px-2.5">
        <Link
          to={basePath}
          onClick={onNavigate}
          className="flex items-center gap-2 rounded-lg px-1.5 py-1 transition-colors hover:bg-accent/70 focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
        >
          <BrandMark />
          <span className="text-sm font-semibold tracking-tight">ragbase</span>
        </Link>
        {onCollapse && (
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                size="icon-sm"
                aria-label="收起侧边栏"
                className="text-muted-foreground hover:text-foreground"
                onClick={onCollapse}
              >
                <PanelLeftClose className="size-[18px]" />
              </Button>
            </TooltipTrigger>
            <TooltipContent side="right">收起侧边栏</TooltipContent>
          </Tooltip>
        )}
      </div>

      {/* 知识库切换器 */}
      <div className="shrink-0 px-2 pb-2">
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <button
              type="button"
              aria-label="切换知识库"
              className="flex h-9 w-full items-center gap-2 rounded-lg border border-border/70 bg-background px-2.5 text-left text-sm transition-colors hover:bg-accent/70 focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
            >
              <span className={cn('size-2 shrink-0 rounded-full', KB_DOT[kb?.status ?? 'ready'])} aria-hidden />
              <span className="min-w-0 flex-1 truncate font-medium">{kb?.name ?? kbId}</span>
              <ChevronsUpDown className="size-3.5 shrink-0 text-muted-foreground" />
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="start" className="w-[244px] rounded-xl">
            <DropdownMenuLabel className="text-xs font-normal text-muted-foreground">切换知识库</DropdownMenuLabel>
            {kbs.map((item) => (
              <DropdownMenuItem
                key={item.id}
                onSelect={() => {
                  switchKB(item.id)
                  onNavigate?.()
                }}
              >
                <span className={cn('size-2 shrink-0 rounded-full', KB_DOT[item.status])} aria-hidden />
                <span className="min-w-0 flex-1 truncate">{item.name}</span>
                {item.id === kbId && <Check className="size-3.5 shrink-0" />}
              </DropdownMenuItem>
            ))}
            <DropdownMenuSeparator />
            <DropdownMenuItem onSelect={() => setCreateOpen(true)}>
              <Plus className="size-4" />
              <span>新建知识库</span>
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </div>

      {/* 主功能导航 */}
      <nav aria-label="主导航" className="shrink-0 space-y-0.5 px-2 pb-3">
        <Link to={basePath} onClick={onNavigate} className={navItemClass(inNewChat && !activeChatId)}>
          <SquarePen className="size-4 shrink-0 text-muted-foreground" />
          <span>新对话</span>
        </Link>
        <Link to={`${basePath}/library`} onClick={onNavigate} aria-current={inLibrary ? 'page' : undefined} className={navItemClass(inLibrary)}>
          <BookOpen className="size-4 shrink-0 text-muted-foreground" />
          <span className="flex-1 truncate">知识库</span>
          {documents && documents.length > 0 && (
            <span className="tabular text-xs text-muted-foreground">{documents.length}</span>
          )}
        </Link>
        <Link to={`${basePath}/diagnose`} onClick={onNavigate} aria-current={inDiagnose ? 'page' : undefined} className={navItemClass(inDiagnose)}>
          <Stethoscope className="size-4 shrink-0 text-muted-foreground" />
          <span>体检</span>
        </Link>
        <Link to={`${basePath}/settings`} onClick={onNavigate} aria-current={inSettings ? 'page' : undefined} className={navItemClass(inSettings)}>
          <Settings className="size-4 shrink-0 text-muted-foreground" />
          <span>库设置</span>
        </Link>
      </nav>

      {/* 历史对话 */}
      <div className="flex min-h-0 flex-1 flex-col">
        <div className="px-4 pb-1.5 text-[11px] font-medium text-muted-foreground/80">历史对话</div>
        <ScrollArea className="min-h-0 flex-1">
          <nav aria-label="会话列表" className="px-2 pb-4">
            {isLoading && (
              <div className="space-y-1.5 px-2 pt-1" aria-hidden>
                {[0, 1, 2, 3].map((i) => (
                  <div key={i} className="h-8 animate-pulse rounded-lg bg-accent/60" />
                ))}
              </div>
            )}
            {isError && <p className="px-3 py-6 text-center text-xs text-muted-foreground">无法加载会话列表</p>}
            {sessions && sessions.length === 0 && (
              <p className="px-3 py-6 text-center text-xs text-muted-foreground">还没有历史对话</p>
            )}
            <ul className="space-y-0.5">
              {sessions?.map((session) => {
                const active = !inLibrary && !inDiagnose && !inSettings && session.session_id === activeChatId
                return (
                  <li key={session.session_id} className="group relative">
                    <Link
                      to={`${basePath}/c/${session.session_id}`}
                      onClick={onNavigate}
                      aria-current={active ? 'page' : undefined}
                      className={cn(
                        'flex h-9 items-center rounded-lg px-2.5 pr-8 text-[13.5px] transition-colors duration-150 focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none',
                        active ? 'bg-accent font-medium text-foreground' : 'text-foreground/85 hover:bg-accent/70',
                      )}
                    >
                      <span className="truncate">{session.title}</span>
                    </Link>
                    <Button
                      variant="ghost"
                      size="icon-xs"
                      aria-label={`删除会话：${session.title}`}
                      onClick={() => setPendingDelete(session)}
                      className="absolute top-1/2 right-1 -translate-y-1/2 text-muted-foreground opacity-0 transition-opacity duration-150 group-focus-within:opacity-100 group-hover:opacity-100 hover:bg-transparent hover:text-destructive focus-visible:opacity-100"
                    >
                      <Trash2 className="size-3.5" />
                    </Button>
                  </li>
                )
              })}
            </ul>
          </nav>
        </ScrollArea>
      </div>

      {/* 底部状态与主题 */}
      <div className="flex shrink-0 items-center gap-1 border-t border-border/60 p-2">
        <StatusPill />
        <ThemeToggle />
      </div>

      <CreateKBDialog open={createOpen} onOpenChange={setCreateOpen} onCreated={() => onNavigate?.()} />

      <AlertDialog open={pendingDelete !== null} onOpenChange={(open) => !open && setPendingDelete(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>删除这个会话？</AlertDialogTitle>
            <AlertDialogDescription>「{pendingDelete?.title}」的对话记录会被清空，无法恢复。</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>取消</AlertDialogCancel>
            <AlertDialogAction variant="destructive" onClick={() => pendingDelete && remove.mutate(pendingDelete.session_id)}>
              删除
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  )
}
