import { ArrowLeft, BookOpen, Crosshair, MessageSquare, Settings, Stethoscope } from 'lucide-react'
import type { ReactNode } from 'react'
import { Link } from 'react-router'
import { SidebarTrigger } from '@/components/AppShell'
import { KBSelector } from '@/components/kb/KBSelector'
import { Button } from '@/components/ui/button'
import { useKB } from '@/hooks/useKB'
import { cn } from '@/lib/utils'

export type KBManageTab = 'library' | 'search' | 'diagnose' | 'settings'

interface Props {
  activeTab: KBManageTab
  actions?: ReactNode
}

const TABS: { key: KBManageTab; label: string; suffix: string; icon: typeof BookOpen }[] = [
  { key: 'library', label: '文档管理', suffix: '/library', icon: BookOpen },
  { key: 'search', label: '命中测试', suffix: '/search', icon: Crosshair },
  { key: 'diagnose', label: '检索体检', suffix: '/diagnose', icon: Stethoscope },
  { key: 'settings', label: '库设置', suffix: '/settings', icon: Settings },
]

/** 单个知识库详情页（文档 / 体检 / 设置）共用的顶栏与页内 Tab 导航。 */
export function KBManageHeader({ activeTab, actions }: Props) {
  const { basePath } = useKB()

  return (
    <div className="shrink-0 border-b border-border/60 bg-background">
      <header className="flex h-13 items-center justify-between gap-2 px-3 sm:px-4">
        <div className="flex min-w-0 items-center gap-1.5">
          <SidebarTrigger showNewChat={false} />
          <Link
            to="/kbs"
            className="inline-flex h-8 items-center gap-1 rounded-lg px-2 text-xs font-medium text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
          >
            <ArrowLeft className="size-3.5" />
            <span className="hidden sm:inline">知识库</span>
          </Link>
          <span className="text-muted-foreground/40" aria-hidden>
            /
          </span>
          <KBSelector mode="manage" />
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {actions}
          <Button asChild size="sm" className="rounded-full">
            <Link to={basePath}>
              <MessageSquare className="size-3.5" />
              <span className="hidden sm:inline">去对话</span>
            </Link>
          </Button>
        </div>
      </header>

      <nav aria-label="知识库管理分区" className="mx-auto flex w-full max-w-4xl items-center gap-1 px-4 pb-2.5 sm:px-6">
        {TABS.map(({ key, label, suffix, icon: Icon }) => {
          const active = activeTab === key
          return (
            <Link
              key={key}
              to={`${basePath}${suffix}`}
              aria-current={active ? 'page' : undefined}
              className={cn(
                'inline-flex h-8 items-center gap-1.5 rounded-full px-3.5 text-xs font-medium transition-colors focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none',
                active
                  ? 'bg-foreground text-background'
                  : 'text-muted-foreground hover:bg-accent hover:text-foreground',
              )}
            >
              <Icon className="size-3.5" />
              <span>{label}</span>
            </Link>
          )
        })}
      </nav>
    </div>
  )
}
