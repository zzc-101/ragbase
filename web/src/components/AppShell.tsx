import { PanelLeft, SquarePen } from 'lucide-react'
import { createContext, useCallback, useContext, useState } from 'react'
import { Link, Outlet } from 'react-router'
import { SessionSidebar } from '@/components/chat/SessionSidebar'
import { Button } from '@/components/ui/button'
import { Sheet, SheetContent, SheetDescription, SheetTitle } from '@/components/ui/sheet'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { useKB } from '@/hooks/useKB'
import { useMediaQuery } from '@/hooks/useMediaQuery'
import { safeStorage } from '@/lib/storage'
import { cn } from '@/lib/utils'

const SIDEBAR_COLLAPSED_KEY = 'rag.sidebar.collapsed'

interface ShellContextValue {
  /** 侧边栏当前是否处于隐藏状态（桌面端收起或移动端） */
  sidebarHidden: boolean
  openSidebar: () => void
}

const ShellContext = createContext<ShellContextValue>({
  sidebarHidden: false,
  openSidebar: () => {},
})

export function useShell() {
  return useContext(ShellContext)
}

/** 侧边栏收起或移动端时，在页面左上角展示“展开侧栏 + 新对话”按钮（ChatGPT 风格）。 */
export function SidebarTrigger({ showNewChat = true }: { showNewChat?: boolean }) {
  const { sidebarHidden, openSidebar } = useShell()
  const { basePath } = useKB()
  if (!sidebarHidden) return null
  return (
    <div className="flex items-center gap-0.5">
      <Tooltip>
        <TooltipTrigger asChild>
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label="展开侧边栏"
            className="text-muted-foreground hover:text-foreground"
            onClick={openSidebar}
          >
            <PanelLeft className="size-[18px]" />
          </Button>
        </TooltipTrigger>
        <TooltipContent side="bottom">展开侧边栏</TooltipContent>
      </Tooltip>
      {showNewChat && (
        <Tooltip>
          <TooltipTrigger asChild>
            <Button asChild variant="ghost" size="icon-sm" className="text-muted-foreground hover:text-foreground">
              <Link to={basePath} aria-label="新对话">
                <SquarePen className="size-[18px]" />
              </Link>
            </Button>
          </TooltipTrigger>
          <TooltipContent side="bottom">新对话</TooltipContent>
        </Tooltip>
      )}
    </div>
  )
}

export function AppShell() {
  const desktop = useMediaQuery('(min-width: 768px)')
  const [collapsed, setCollapsed] = useState(() => safeStorage.get('local', SIDEBAR_COLLAPSED_KEY) === '1')
  const [mobileOpen, setMobileOpen] = useState(false)

  const collapseDesktop = useCallback(() => {
    setCollapsed(true)
    safeStorage.set('local', SIDEBAR_COLLAPSED_KEY, '1')
  }, [])

  const openSidebar = useCallback(() => {
    if (desktop) {
      setCollapsed(false)
      safeStorage.set('local', SIDEBAR_COLLAPSED_KEY, null)
    } else {
      setMobileOpen(true)
    }
  }, [desktop])

  const sidebarHidden = !desktop || collapsed

  return (
    <ShellContext.Provider value={{ sidebarHidden, openSidebar }}>
      <div className="flex h-full min-h-0 bg-background text-foreground">
        {desktop && (
          <aside
            aria-label="侧边栏"
            className={cn(
              'relative shrink-0 overflow-hidden transition-[width] duration-200 ease-out',
              collapsed ? 'w-0' : 'w-[260px] border-r border-border/60',
            )}
          >
            <div inert={collapsed} className="h-full w-[260px]">
              <SessionSidebar onCollapse={collapseDesktop} />
            </div>
          </aside>
        )}

        <main className="flex min-h-0 min-w-0 flex-1 flex-col">
          <Outlet />
        </main>

        {!desktop && (
          <Sheet open={mobileOpen} onOpenChange={setMobileOpen}>
            <SheetContent side="left" className="w-[min(84vw,280px)] p-0" showCloseButton={false}>
              <SheetTitle className="sr-only">导航与会话列表</SheetTitle>
              <SheetDescription className="sr-only">切换页面、选择历史会话或开始新对话</SheetDescription>
              <SessionSidebar onNavigate={() => setMobileOpen(false)} />
            </SheetContent>
          </Sheet>
        )}
      </div>
    </ShellContext.Provider>
  )
}
