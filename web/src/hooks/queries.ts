import { useQuery } from '@tanstack/react-query'
import { getDocuments, getHealth, getReport, listKnowledgeBases, listQuestions, listReports, listSessions } from '@/lib/api'
import { kbQueryKey, useKB } from './useKB'

export const queryKeys = {
  knowledgeBases: kbQueryKey,
  health: (kb?: string) => (kb ? (['health', kb] as const) : (['health'] as const)),
  documents: (kb?: string) => (kb ? (['documents', kb] as const) : (['documents'] as const)),
  sessions: (kb?: string) => (kb ? (['sessions', kb] as const) : (['sessions'] as const)),
  job: (id: string) => ['job', id] as const,
  questions: (kb?: string) => (kb ? (['questions', kb] as const) : (['questions'] as const)),
  reports: (kb?: string) => (kb ? (['reports', kb] as const) : (['reports'] as const)),
  report: (id: number) => ['report', id] as const,
  diagnoseJob: (id: string) => ['diagnose-job', id] as const,
}

export function useKnowledgeBases() {
  return useQuery({ queryKey: queryKeys.knowledgeBases, queryFn: listKnowledgeBases })
}

/** 服务状态：每 15 秒轮询一次；失败（服务离线）不重试，交给下一次轮询。 */
export function useHealth() {
  const { kbId } = useKB()
  return useQuery({
    queryKey: queryKeys.health(kbId),
    queryFn: () => getHealth(kbId),
    refetchInterval: 15_000,
    retry: false,
  })
}

export function useDocuments() {
  const { kbId } = useKB()
  return useQuery({ queryKey: queryKeys.documents(kbId), queryFn: () => getDocuments(kbId) })
}

export function useSessions() {
  const { kbId } = useKB()
  return useQuery({ queryKey: queryKeys.sessions(kbId), queryFn: () => listSessions(kbId) })
}

export function useQuestions() {
  const { kbId } = useKB()
  return useQuery({ queryKey: queryKeys.questions(kbId), queryFn: () => listQuestions(kbId) })
}

export function useReports() {
  const { kbId } = useKB()
  return useQuery({ queryKey: queryKeys.reports(kbId), queryFn: () => listReports(kbId) })
}

/** 单份完整报告：报告生成后不会再变，缓存时间设长；id 为 null 时不请求。 */
export function useReport(id: number | null) {
  const { kbId } = useKB()
  return useQuery({
    queryKey: queryKeys.report(id ?? -1),
    queryFn: () => getReport(id!, kbId),
    enabled: id !== null,
    staleTime: 5 * 60_000,
  })
}
