import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Loader2 } from 'lucide-react'
import { useState } from 'react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { queryKeys } from '@/hooks/queries'
import { useKB } from '@/hooks/useKB'
import { ApiError, createKnowledgeBase } from '@/lib/api'

interface Props {
  open: boolean
  onOpenChange: (open: boolean) => void
  onCreated?: (kbId: string) => void
}

export function CreateKBDialog({ open, onOpenChange, onCreated }: Props) {
  const queryClient = useQueryClient()
  const { switchKB } = useKB()
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [chunkSize, setChunkSize] = useState('500')
  const [chunkOverlap, setChunkOverlap] = useState('50')

  const create = useMutation({
    mutationFn: () =>
      createKnowledgeBase({
        name: name.trim(),
        description: description.trim(),
        chunk_size: Number(chunkSize) || 500,
        chunk_overlap: Number(chunkOverlap) || 0,
      }),
    onSuccess: (created) => {
      toast.success(`已创建知识库「${created.name}」`)
      void queryClient.invalidateQueries({ queryKey: queryKeys.knowledgeBases })
      setName('')
      setDescription('')
      setChunkSize('500')
      setChunkOverlap('50')
      onOpenChange(false)
      onCreated?.(created.id)
      switchKB(created.id, '/library')
    },
    onError: (error) => {
      toast.error('创建失败', { description: error instanceof ApiError ? error.message : '请检查输入参数' })
    },
  })

  const sizeNum = Number(chunkSize)
  const overlapNum = Number(chunkOverlap)
  const invalidChunks =
    !Number.isInteger(sizeNum) ||
    sizeNum < 100 ||
    sizeNum > 2000 ||
    !Number.isInteger(overlapNum) ||
    overlapNum < 0 ||
    overlapNum >= sizeNum

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="rounded-2xl sm:max-w-md">
        <DialogHeader>
          <DialogTitle>新建知识库</DialogTitle>
          <DialogDescription>每个知识库拥有独立的文档目录、向量索引、会话历史与切片参数。</DialogDescription>
        </DialogHeader>
        <form
          className="space-y-4"
          onSubmit={(event) => {
            event.preventDefault()
            if (!name.trim() || invalidChunks) return
            create.mutate()
          }}
        >
          <div className="space-y-1.5">
            <label htmlFor="kb-create-name" className="text-sm font-medium">
              名称
            </label>
            <Input
              id="kb-create-name"
              placeholder="例如：公司架构规范、个人笔记"
              value={name}
              maxLength={64}
              onChange={(e) => setName(e.target.value)}
              autoFocus
            />
          </div>
          <div className="space-y-1.5">
            <label htmlFor="kb-create-desc" className="text-sm font-medium">
              简介 <span className="font-normal text-muted-foreground">（可选，会注入对话 Agent 提示词）</span>
            </label>
            <Textarea
              id="kb-create-desc"
              rows={2}
              maxLength={500}
              placeholder="简要说明这个知识库收录了什么资料"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
            />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <label htmlFor="kb-create-size" className="text-sm font-medium">
                切片大小（字）
              </label>
              <Input
                id="kb-create-size"
                type="number"
                min={100}
                max={2000}
                value={chunkSize}
                onChange={(e) => setChunkSize(e.target.value)}
              />
            </div>
            <div className="space-y-1.5">
              <label htmlFor="kb-create-overlap" className="text-sm font-medium">
                切片重叠（字）
              </label>
              <Input
                id="kb-create-overlap"
                type="number"
                min={0}
                max={1999}
                value={chunkOverlap}
                onChange={(e) => setChunkOverlap(e.target.value)}
              />
            </div>
          </div>
          {invalidChunks && (
            <p className="text-xs text-destructive">切片大小需在 100~2000 之间，且重叠字数必须小于切片大小。</p>
          )}
          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => onOpenChange(false)}>
              取消
            </Button>
            <Button type="submit" disabled={!name.trim() || invalidChunks || create.isPending}>
              {create.isPending && <Loader2 className="animate-spin" />}
              创建并前往上传
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
