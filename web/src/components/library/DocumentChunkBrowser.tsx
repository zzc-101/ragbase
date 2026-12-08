import { useQuery } from '@tanstack/react-query'
import { ArrowLeft, Check, ChevronLeft, ChevronRight, Code2, Copy, Search, Table2, X } from 'lucide-react'
import { Fragment, useEffect, useState } from 'react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { NativeSelect } from '@/components/ui/native-select'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { useKB } from '@/hooks/useKB'
import { ApiError, getDocumentChunks, type DocumentChunkItem } from '@/lib/api'
import { displayBookName } from '@/lib/books'
import { copyText } from '@/lib/clipboard'

const TABLE_SEP_RE = /^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/m
const CODE_FENCE_RE = /^\s*```/m

function highlightText(text: string, keyword: string) {
  const q = keyword.trim()
  if (!q) return text
  const escaped = q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const parts = text.split(new RegExp(`(${escaped})`, 'gi'))
  if (parts.length === 1) return text
  return parts.map((part, idx) =>
    part.toLowerCase() === q.toLowerCase() ? (
      <mark key={idx} className="rounded bg-warning/25 px-0.5 text-foreground">
        {part}
      </mark>
    ) : (
      <Fragment key={idx}>{part}</Fragment>
    ),
  )
}

function ChunkCard({ chunk, keyword }: { chunk: DocumentChunkItem; keyword: string }) {
  const [copied, setCopied] = useState(false)
  const hasTable = TABLE_SEP_RE.test(chunk.text)
  const hasCode = CODE_FENCE_RE.test(chunk.text)
  const order = chunk.chunk_index != null ? chunk.chunk_index + 1 : null

  return (
    <Card className="gap-0 rounded-2xl border-border/75 py-0 shadow-none">
      <CardContent className="space-y-2.5 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            {order != null && (
              <Badge variant="secondary" className="tabular rounded-full font-mono text-[11px] font-medium">
                #{order}
              </Badge>
            )}
            <span className="tabular">{chunk.length} 字</span>
            {chunk.page != null && <span className="tabular">第 {chunk.page} 页</span>}
            {hasTable && (
              <Badge variant="outline" className="gap-1 rounded-full px-2 py-0 text-[11px] font-normal">
                <Table2 className="size-3" />
                表格
              </Badge>
            )}
            {hasCode && (
              <Badge variant="outline" className="gap-1 rounded-full px-2 py-0 text-[11px] font-normal">
                <Code2 className="size-3" />
                代码
              </Badge>
            )}
            {chunk.heading_path && (
              <span className="truncate text-foreground/80">{chunk.heading_path.replaceAll(' > ', ' › ')}</span>
            )}
          </div>

          {chunk.chunk_id && (
            <button
              type="button"
              onClick={async () => {
                if (await copyText(chunk.chunk_id)) {
                  setCopied(true)
                  setTimeout(() => setCopied(false), 1500)
                }
              }}
              className="inline-flex shrink-0 items-center gap-1 rounded-md px-1.5 py-0.5 font-mono text-[11px] text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
              title="点击复制 chunk_id"
            >
              {copied ? <Check className="size-3 text-success" /> : <Copy className="size-3" />}
              <span>{chunk.chunk_id}</span>
            </button>
          )}
        </div>

        <div className="rounded-xl bg-muted/30 px-3.5 py-2.5 text-[13.5px] leading-relaxed whitespace-pre-wrap break-words text-foreground/95">
          {highlightText(chunk.text, keyword)}
        </div>
      </CardContent>
    </Card>
  )
}

export function DocumentChunkBrowser({ name, onBack }: { name: string; onBack: () => void }) {
  const { kbId } = useKB()
  const [searchInput, setSearchInput] = useState('')
  const [appliedQuery, setAppliedQuery] = useState('')
  const [heading, setHeading] = useState('')
  const [pageInput, setPageInput] = useState('')
  const [limit, setLimit] = useState(20)
  const [offset, setOffset] = useState(0)

  // 文档切换时重置筛选
  useEffect(() => {
    setSearchInput('')
    setAppliedQuery('')
    setHeading('')
    setPageInput('')
    setOffset(0)
  }, [name, kbId])

  const parsedPage = pageInput.trim() ? Number(pageInput.trim()) : undefined
  const validPage = parsedPage != null && Number.isInteger(parsedPage) && parsedPage >= 1 ? parsedPage : undefined

  const chunksQuery = useQuery({
    queryKey: ['doc-chunks', kbId, name, appliedQuery, heading, validPage ?? null, offset, limit],
    queryFn: () =>
      getDocumentChunks(
        name,
        {
          q: appliedQuery || undefined,
          heading: heading || undefined,
          page: validPage,
          offset,
          limit,
        },
        kbId,
      ),
    placeholderData: (prev) => prev,
  })

  const data = chunksQuery.data
  const totalPages = data ? Math.max(1, Math.ceil(data.filtered_total / limit)) : 1
  const currentPage = Math.floor(offset / limit) + 1
  const hasFilters = Boolean(appliedQuery || heading || validPage)

  const clearFilters = () => {
    setSearchInput('')
    setAppliedQuery('')
    setHeading('')
    setPageInput('')
    setOffset(0)
  }

  return (
    <ScrollArea className="min-h-0 flex-1">
      <div className="mx-auto w-full max-w-4xl space-y-5 px-4 pt-5 pb-12 sm:px-6">
        {/* 顶栏：返回 + 文档名 + 统计 */}
        <div className="space-y-2">
          <Button variant="ghost" size="sm" className="-ml-2 rounded-full text-muted-foreground" onClick={onBack}>
            <ArrowLeft className="size-4" />
            返回文档列表
          </Button>
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <Tooltip>
              <TooltipTrigger asChild>
                <h2 className="text-2xl font-semibold tracking-tight">{displayBookName(name)}</h2>
              </TooltipTrigger>
              <TooltipContent className="max-w-sm break-all">{name}</TooltipContent>
            </Tooltip>
            {data && (
              <p className="tabular text-xs text-muted-foreground">
                {hasFilters ? (
                  <>
                    筛选出 <b className="font-medium text-foreground">{data.filtered_total}</b> / {data.total} 个片段
                  </>
                ) : (
                  <>
                    共 <b className="font-medium text-foreground">{data.total.toLocaleString()}</b> 个索引片段
                  </>
                )}
              </p>
            )}
          </div>
        </div>

        {/* 筛选栏 */}
        <Card className="rounded-2xl shadow-none">
          <CardContent className="space-y-3 p-4">
            <form
              className="flex flex-col gap-2 sm:flex-row"
              onSubmit={(e) => {
                e.preventDefault()
                setAppliedQuery(searchInput.trim())
                setOffset(0)
              }}
            >
              <div className="relative flex-1">
                <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground" />
                <Input
                  value={searchInput}
                  onChange={(e) => setSearchInput(e.target.value)}
                  placeholder="在片段正文或章节中搜索关键字…"
                  className="h-9 rounded-xl pl-9 text-sm"
                />
              </div>
              <Button type="submit" size="sm" className="h-9 rounded-xl px-4">
                搜索
              </Button>
              {hasFilters && (
                <Button type="button" variant="outline" size="sm" className="h-9 rounded-xl" onClick={clearFilters}>
                  <X className="size-3.5" />
                  清除筛选
                </Button>
              )}
            </form>

            <div className="flex flex-wrap items-center gap-3 text-xs">
              {data && data.toc.length > 0 && (
                <div className="flex min-w-0 flex-1 items-center gap-1.5 sm:max-w-sm">
                  <span className="shrink-0 text-muted-foreground">章节</span>
                  <NativeSelect
                    aria-label="按章节筛选"
                    value={heading}
                    onChange={(e) => {
                      setHeading(e.target.value)
                      setOffset(0)
                    }}
                    className="h-8 text-xs"
                  >
                    <option value="">全部章节（{data.toc.length}）</option>
                    {data.toc.map((h) => (
                      <option key={h} value={h}>
                        {h.replaceAll(' > ', ' › ')}
                      </option>
                    ))}
                  </NativeSelect>
                </div>
              )}

              {name.toLowerCase().endsWith('.pdf') && (
                <label className="flex items-center gap-1.5">
                  <span className="text-muted-foreground">页码</span>
                  <Input
                    type="number"
                    min={1}
                    placeholder="全部"
                    value={pageInput}
                    onChange={(e) => {
                      setPageInput(e.target.value)
                      setOffset(0)
                    }}
                    className="tabular h-8 w-20 rounded-lg text-center text-xs"
                  />
                </label>
              )}

              <label className="ml-auto flex items-center gap-1.5">
                <span className="text-muted-foreground">每页</span>
                <NativeSelect
                  aria-label="每页条数"
                  value={String(limit)}
                  onChange={(e) => {
                    setLimit(Number(e.target.value))
                    setOffset(0)
                  }}
                  className="h-8 w-20 text-xs"
                >
                  <option value="20">20 条</option>
                  <option value="50">50 条</option>
                  <option value="100">100 条</option>
                </NativeSelect>
              </label>
            </div>
          </CardContent>
        </Card>

        {/* 加载 / 错误 / 列表 */}
        {chunksQuery.isLoading && (
          <div className="space-y-3" aria-hidden>
            {[0, 1, 2, 3].map((i) => (
              <div key={i} className="h-28 animate-pulse rounded-2xl bg-muted" />
            ))}
          </div>
        )}

        {chunksQuery.isError && (
          <div className="rounded-2xl border border-dashed px-6 py-10 text-center text-sm text-muted-foreground">
            {chunksQuery.error instanceof ApiError ? chunksQuery.error.message : '无法加载文档片段'}
            <div className="mt-3">
              <Button variant="outline" size="sm" onClick={() => void chunksQuery.refetch()}>
                重试
              </Button>
            </div>
          </div>
        )}

        {data && data.chunks.length === 0 && (
          <div className="rounded-2xl border border-dashed px-6 py-10 text-center text-sm text-muted-foreground">
            {hasFilters ? '没有符合筛选条件的片段。' : '该文档暂无索引片段。'}
          </div>
        )}

        {data && data.chunks.length > 0 && (
          <>
            <div className="space-y-3">
              {data.chunks.map((chunk) => (
                <ChunkCard key={chunk.chunk_id || `${chunk.chunk_index}`} chunk={chunk} keyword={appliedQuery} />
              ))}
            </div>

            {totalPages > 1 && (
              <div className="flex items-center justify-between pt-2 text-xs text-muted-foreground">
                <span className="tabular">
                  第 {offset + 1}–{Math.min(offset + limit, data.filtered_total)} 条，共 {data.filtered_total} 条
                </span>
                <div className="flex items-center gap-2">
                  <Button
                    variant="outline"
                    size="sm"
                    className="h-8 rounded-full px-3 text-xs"
                    disabled={offset === 0}
                    onClick={() => setOffset(Math.max(0, offset - limit))}
                  >
                    <ChevronLeft className="size-3.5" />
                    上一页
                  </Button>
                  <span className="tabular px-1 text-foreground">
                    {currentPage} / {totalPages}
                  </span>
                  <Button
                    variant="outline"
                    size="sm"
                    className="h-8 rounded-full px-3 text-xs"
                    disabled={offset + limit >= data.filtered_total}
                    onClick={() => setOffset(offset + limit)}
                  >
                    下一页
                    <ChevronRight className="size-3.5" />
                  </Button>
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </ScrollArea>
  )
}
