import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Loader2, RefreshCw } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router'
import { toast } from 'sonner'
import { KBManageHeader } from '@/components/kb/KBManageHeader'
import { BookCard } from '@/components/library/BookCard'
import { DocumentChunkBrowser } from '@/components/library/DocumentChunkBrowser'
import { JobCard } from '@/components/library/JobCard'
import { UploadDropzone } from '@/components/library/UploadDropzone'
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
import { ScrollArea } from '@/components/ui/scroll-area'
import { queryKeys, useDocuments } from '@/hooks/queries'
import { useIngestJob } from '@/hooks/useIngestJob'
import { useKB } from '@/hooks/useKB'
import { ApiError, deleteDocument, type DocumentInfo } from '@/lib/api'
import { displayBookName } from '@/lib/books'

export function LibraryPage() {
  const queryClient = useQueryClient()
  const { kbId } = useKB()
  const [searchParams, setSearchParams] = useSearchParams()
  const selectedDoc = searchParams.get('doc')
  const documents = useDocuments()
  const ingest = useIngestJob()
  const [pendingDelete, setPendingDelete] = useState<DocumentInfo | null>(null)
  const [confirmRescan, setConfirmRescan] = useState(false)

  // 切换知识库时退出上一个库的文档片段浏览
  useEffect(() => {
    if (selectedDoc) {
      setSearchParams({}, { replace: true })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kbId])

  const remove = useMutation({
    mutationFn: (name: string) => deleteDocument(name, kbId),
    onSuccess: (result) => {
      toast.success(`已删除 ${displayBookName(result.name)}`, { description: `清除 ${result.chunks_deleted} 个片段` })
      void queryClient.invalidateQueries({ queryKey: queryKeys.documents(kbId) })
      void queryClient.invalidateQueries({ queryKey: queryKeys.health(kbId) })
      void queryClient.invalidateQueries({ queryKey: queryKeys.knowledgeBases })
    },
    onError: (error) => {
      if (error instanceof ApiError && error.status === 409) {
        toast.warning('已有入库任务在运行', { description: error.message })
      } else {
        toast.error('删除失败', { description: error instanceof Error ? error.message : undefined })
      }
    },
    onSettled: () => setPendingDelete(null),
  })

  const docs = documents.data
  const totalChunks = docs?.reduce((sum, doc) => sum + doc.chunk_count, 0) ?? 0

  return (
    <div className="flex h-full min-h-0 flex-col">
      <KBManageHeader
        activeTab="library"
        actions={
          <Button
            variant="outline"
            size="sm"
            className="rounded-full"
            disabled={ingest.busy}
            onClick={() => setConfirmRescan(true)}
          >
            {ingest.rescan.isPending ? <Loader2 className="animate-spin" /> : <RefreshCw />}
            重新扫描
          </Button>
        }
      />

      {selectedDoc ? (
        <DocumentChunkBrowser name={selectedDoc} onBack={() => setSearchParams({})} />
      ) : (
        <ScrollArea className="min-h-0 flex-1">
          <div className="mx-auto w-full max-w-4xl space-y-6 px-4 pt-6 pb-10 sm:px-6">
            <div className="space-y-1">
              <h2 className="text-2xl font-semibold tracking-tight">文档管理</h2>
              <p className="tabular text-sm text-muted-foreground">
                {docs ? (
                  <>
                    共 <span className="font-medium text-foreground">{docs.length}</span> 份文档，
                    <span className="font-medium text-foreground">{totalChunks.toLocaleString()}</span> 个索引片段
                    {docs.length > 0 && <span className="ml-2 text-xs">· 点击任意文档卡片可浏览切片</span>}
                  </>
                ) : documents.isError ? (
                  '无法加载书目'
                ) : (
                  '加载中…'
                )}
              </p>
            </div>

            <UploadDropzone
              disabled={ingest.busy}
              uploading={ingest.upload.isPending}
              progress={ingest.uploadProgress}
              onFile={(file) => ingest.upload.mutate(file)}
            />

            {ingest.job && <JobCard job={ingest.job} onDismiss={ingest.dismiss} />}

            {documents.isLoading && (
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3" aria-hidden>
                {[0, 1, 2].map((i) => (
                  <div key={i} className="h-32 animate-pulse rounded-2xl bg-muted" />
                ))}
              </div>
            )}
            {documents.isError && (
              <div className="rounded-2xl border border-dashed px-6 py-10 text-center text-sm text-muted-foreground">
                {documents.error instanceof ApiError && documents.error.status === 503
                  ? '索引不存在或为空：请先运行 ragbase ingest 建立索引，再重启服务。'
                  : documents.error instanceof Error
                    ? documents.error.message
                    : '加载失败'}
                <div className="mt-3">
                  <Button variant="outline" size="sm" onClick={() => void documents.refetch()}>
                    重试
                  </Button>
                </div>
              </div>
            )}
            {docs && docs.length === 0 && (
              <div className="rounded-2xl border border-dashed px-6 py-10 text-center text-sm text-muted-foreground">
                还没有文档。上传一份 PDF / Word / Markdown，或把文件放进数据目录后点击“重新扫描”。
              </div>
            )}
            {docs && docs.length > 0 && (
              <ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                {docs.map((doc) => (
                  <li key={doc.name}>
                    <BookCard
                      doc={doc}
                      deleting={remove.isPending && remove.variables === doc.name}
                      onInspect={() => setSearchParams({ doc: doc.name })}
                      onDelete={() => setPendingDelete(doc)}
                    />
                  </li>
                ))}
              </ul>
            )}
          </div>
        </ScrollArea>
      )}

      <AlertDialog open={confirmRescan} onOpenChange={setConfirmRescan}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>重新扫描数据目录？</AlertDialogTitle>
            <AlertDialogDescription>
              将对比数据目录与索引：新增或修改的文件重新入库，已删除的文件移出索引。
              如果索引是旧版本或入库规则有更新，会清空后全量重建，可能需要十几分钟，期间检索结果不完整。
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>取消</AlertDialogCancel>
            <AlertDialogAction onClick={() => ingest.rescan.mutate()}>开始扫描</AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>

      <AlertDialog open={pendingDelete !== null} onOpenChange={(open) => !open && !remove.isPending && setPendingDelete(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>删除这本书？</AlertDialogTitle>
            <AlertDialogDescription>
              将删除《{pendingDelete && displayBookName(pendingDelete.name)}》的源文件和索引中的 {pendingDelete?.chunk_count} 个片段，
              并重建 BM25 索引（可能需要几十秒）。此操作无法撤销。
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={remove.isPending}>取消</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={remove.isPending}
              onClick={(event) => {
                event.preventDefault()
                if (pendingDelete) remove.mutate(pendingDelete.name)
              }}
            >
              {remove.isPending && <Loader2 className="animate-spin" />}
              {remove.isPending ? '删除中…' : '删除'}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  )
}
