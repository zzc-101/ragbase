import { useQuery } from '@tanstack/react-query'
import { createContext, useCallback, useContext, useEffect, useMemo, type ReactNode } from 'react'
import { useLocation, useNavigate } from 'react-router'
import { listKnowledgeBases, type KnowledgeBase } from '@/lib/api'
import { safeStorage } from '@/lib/storage'

const ACTIVE_KB_KEY = 'rag.active_kb'

export const kbQueryKey = ['knowledge-bases'] as const

interface KBContextValue {
  kbId: string
  kb: KnowledgeBase | undefined
  kbs: KnowledgeBase[]
  isLoading: boolean
  /** 当前知识库的路由前缀：/kb/<kbId> */
  basePath: string
  /** 切换到指定知识库（保持在同类子页面或回到对话页） */
  switchKB: (nextId: string, subPath?: '' | '/library' | '/search' | '/diagnose' | '/settings') => void
}

const KBContext = createContext<KBContextValue>({
  kbId: 'default',
  kb: undefined,
  kbs: [],
  isLoading: false,
  basePath: '/kb/default',
  switchKB: () => {},
})

function extractKbFromPath(pathname: string): string | null {
  const match = pathname.match(/^\/kb\/([^/]+)/)
  return match ? decodeURIComponent(match[1]) : null
}

export function KBProvider({ children }: { children: ReactNode }) {
  const { pathname } = useLocation()
  const navigate = useNavigate()
  const { data: kbs = [], isLoading } = useQuery({
    queryKey: kbQueryKey,
    queryFn: listKnowledgeBases,
    staleTime: 10_000,
  })

  const routeKb = extractKbFromPath(pathname)
  const storedKb = safeStorage.get('local', ACTIVE_KB_KEY)
  const kbId = useMemo(() => {
    if (routeKb) return routeKb
    if (storedKb && (!kbs.length || kbs.some((item) => item.id === storedKb))) return storedKb
    return kbs[0]?.id ?? 'default'
  }, [routeKb, storedKb, kbs])

  useEffect(() => {
    if (kbId) safeStorage.set('local', ACTIVE_KB_KEY, kbId)
  }, [kbId])

  const kb = useMemo(() => kbs.find((item) => item.id === kbId), [kbs, kbId])

  const switchKB = useCallback(
    (nextId: string, subPath?: '' | '/library' | '/search' | '/diagnose' | '/settings') => {
      safeStorage.set('local', ACTIVE_KB_KEY, nextId)
      if (subPath !== undefined) {
        navigate(`/kb/${encodeURIComponent(nextId)}${subPath}`)
        return
      }
      // 保留当前所处的功能页（知识库 / 命中测试 / 体检 / 设置），对话页切库后进入新对话
      if (pathname.endsWith('/library')) navigate(`/kb/${encodeURIComponent(nextId)}/library`)
      else if (pathname.endsWith('/search')) navigate(`/kb/${encodeURIComponent(nextId)}/search`)
      else if (pathname.endsWith('/diagnose')) navigate(`/kb/${encodeURIComponent(nextId)}/diagnose`)
      else if (pathname.endsWith('/settings')) navigate(`/kb/${encodeURIComponent(nextId)}/settings`)
      else navigate(`/kb/${encodeURIComponent(nextId)}`)
    },
    [navigate, pathname],
  )

  const value = useMemo(
    () => ({
      kbId,
      kb,
      kbs,
      isLoading,
      basePath: `/kb/${encodeURIComponent(kbId)}`,
      switchKB,
    }),
    [kbId, kb, kbs, isLoading, switchKB],
  )

  return <KBContext.Provider value={value}>{children}</KBContext.Provider>
}

export function useKB() {
  return useContext(KBContext)
}
