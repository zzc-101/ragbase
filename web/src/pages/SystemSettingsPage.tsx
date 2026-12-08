import { useMutation, useQueryClient } from '@tanstack/react-query'
import {
  CheckCircle2,
  Cpu,
  Database,
  Layers,
  Loader2,
  Pencil,
  PlugZap,
  Plus,
  Shield,
  SlidersHorizontal,
  Star,
  Trash2,
  XCircle,
} from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'
import { toast } from 'sonner'
import { SidebarTrigger } from '@/components/AppShell'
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
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Checkbox } from '@/components/ui/checkbox'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { ScrollArea } from '@/components/ui/scroll-area'
import { queryKeys, useSystemConfig } from '@/hooks/queries'
import {
  ApiError,
  createLLMModel,
  deleteLLMModel,
  setDefaultLLMModel,
  testLLMModel,
  updateLLMModel,
  type LLMModelInfo,
  type LLMModelTestResponse,
  type RetrievalMode,
} from '@/lib/api'

const MODE_LABELS: Record<RetrievalMode, string> = {
  hybrid: '混合（向量 + BM25）',
  vector: '纯向量',
  bm25: '纯关键词（BM25）',
}

interface ModelFormState {
  name: string
  baseUrl: string
  model: string
  apiKey: string
  temperature: string
  timeout: string
  isDefault: boolean
}

const EMPTY_FORM: ModelFormState = {
  name: '',
  baseUrl: '',
  model: '',
  apiKey: '',
  temperature: '',
  timeout: '',
  isDefault: false,
}

export function SystemSettingsPage() {
  const queryClient = useQueryClient()
  const { data: config, isLoading, isError, error, refetch } = useSystemConfig()

  const [dialogOpen, setDialogOpen] = useState(false)
  const [editing, setEditing] = useState<LLMModelInfo | null>(null)
  const [form, setForm] = useState<ModelFormState>(EMPTY_FORM)
  const [pendingDelete, setPendingDelete] = useState<LLMModelInfo | null>(null)
  const [testResults, setTestResults] = useState<Record<string, LLMModelTestResponse>>({})

  const refreshModels = () => {
    void queryClient.invalidateQueries({ queryKey: queryKeys.systemConfig })
    void queryClient.invalidateQueries({ queryKey: queryKeys.llmModels })
    void queryClient.invalidateQueries({ queryKey: ['health'] })
  }

  const openCreate = () => {
    setEditing(null)
    setForm({ ...EMPTY_FORM, isDefault: !config?.llm_models.length })
    setDialogOpen(true)
  }

  const openEdit = (item: LLMModelInfo) => {
    setEditing(item)
    setForm({
      name: item.name,
      baseUrl: item.base_url,
      model: item.model,
      apiKey: '',
      temperature: item.temperature != null ? String(item.temperature) : '',
      timeout: item.timeout != null ? String(item.timeout) : '',
      isDefault: item.is_default,
    })
    setDialogOpen(true)
  }

  const saveModel = useMutation({
    mutationFn: () => {
      const tempTrim = form.temperature.trim()
      const timeoutTrim = form.timeout.trim()
      const temperature = tempTrim === '' ? null : Number(tempTrim)
      const timeout = timeoutTrim === '' ? null : Number(timeoutTrim)
      if (temperature !== null && (!Number.isFinite(temperature) || temperature < 0 || temperature > 2)) {
        throw new Error('温度须在 0 ~ 2 之间')
      }
      if (timeout !== null && (!Number.isFinite(timeout) || timeout < 1 || timeout > 600)) {
        throw new Error('超时须在 1 ~ 600 秒之间')
      }

      if (editing) {
        return updateLLMModel(editing.id, {
          name: form.name.trim(),
          base_url: form.baseUrl.trim(),
          model: form.model.trim(),
          ...(form.apiKey.trim() ? { api_key: form.apiKey.trim() } : {}),
          temperature,
          timeout,
          is_default: form.isDefault,
        })
      }
      return createLLMModel({
        name: form.name.trim(),
        base_url: form.baseUrl.trim(),
        model: form.model.trim(),
        api_key: form.apiKey.trim(),
        temperature,
        timeout,
        is_default: form.isDefault,
      })
    },
    onSuccess: () => {
      refreshModels()
      setDialogOpen(false)
      toast.success(editing ? '已更新模型配置' : '已添加对话模型', {
        description: '对话页可立即切换使用，无需重启服务。',
      })
    },
    onError: (err) => {
      toast.error('保存失败', { description: err instanceof Error ? err.message : undefined })
    },
  })

  const makeDefault = useMutation({
    mutationFn: (id: string) => setDefaultLLMModel(id),
    onSuccess: () => {
      refreshModels()
      toast.success('已切换系统默认对话模型')
    },
    onError: (err) => {
      toast.error('设置默认失败', { description: err instanceof ApiError ? err.message : undefined })
    },
  })

  const removeModel = useMutation({
    mutationFn: (id: string) => deleteLLMModel(id),
    onSuccess: () => {
      refreshModels()
      toast.success(`已删除模型「${pendingDelete?.name ?? ''}」`)
      setPendingDelete(null)
    },
    onError: (err) => {
      toast.error('删除失败', { description: err instanceof ApiError ? err.message : undefined })
    },
  })

  const runTest = useMutation({
    mutationFn: (id: string) => testLLMModel(id).then((res) => ({ id, res })),
    onSuccess: ({ id, res }) => {
      setTestResults((prev) => ({ ...prev, [id]: res }))
      if (res.ok) {
        toast.success(`连通性测试通过（${res.latency_ms} ms）`)
      } else {
        toast.error('连通性测试失败', { description: res.error ?? undefined })
      }
    },
    onError: (err) => {
      toast.error('测试请求失败', { description: err instanceof ApiError ? err.message : undefined })
    },
  })

  const formInvalid =
    !form.name.trim() ||
    !form.baseUrl.trim() ||
    !form.model.trim() ||
    (!editing && !form.apiKey.trim())

  return (
    <div className="flex h-full min-h-0 flex-col">
      <header className="flex h-13 shrink-0 items-center justify-between gap-2 border-b border-border/60 px-3 sm:px-4">
        <div className="flex min-w-0 items-center gap-2">
          <SidebarTrigger />
          <SlidersHorizontal className="size-4 text-muted-foreground" />
          <h1 className="truncate text-[15px] font-medium">系统配置</h1>
        </div>
        <Button size="sm" className="rounded-full" onClick={openCreate}>
          <Plus className="size-4" />
          新增对话模型
        </Button>
      </header>

      <ScrollArea className="min-h-0 flex-1">
        <div className="mx-auto w-full max-w-4xl space-y-6 px-4 pt-6 pb-12 sm:px-6">
          <div className="space-y-1">
            <h2 className="text-2xl font-semibold tracking-tight">系统配置</h2>
            <p className="text-sm text-muted-foreground">
              管理全局共享的对话模型，以及当前生效的 Embedding、Reranker 与默认检索参数；单个知识库的切片、检索覆盖和提示词请在{' '}
              <Link to="/kbs" className="underline underline-offset-4 hover:text-foreground">
                知识库管理
              </Link>{' '}
              中分别设置。
            </p>
          </div>

          {isLoading && (
            <div className="space-y-4" aria-hidden>
              <div className="h-44 animate-pulse rounded-2xl bg-muted" />
              <div className="h-36 animate-pulse rounded-2xl bg-muted" />
            </div>
          )}

          {isError && (
            <div className="rounded-2xl border border-dashed px-6 py-10 text-center text-sm text-muted-foreground">
              {error instanceof Error ? error.message : '无法加载系统配置'}
              <div className="mt-3">
                <Button variant="outline" size="sm" onClick={() => void refetch()}>
                  重试
                </Button>
              </div>
            </div>
          )}

          {config && (
            <>
              {/* 1. 对话模型管理 */}
              <Card className="rounded-2xl shadow-none">
                <CardHeader>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <CardTitle className="flex items-center gap-2 text-base">
                        <Cpu className="size-4 text-muted-foreground" />
                        对话模型（LLM）
                      </CardTitle>
                      <CardDescription className="mt-1">
                        支持添加多个 OpenAI 兼容服务（DeepSeek、豆包、通义、OpenAI、本地 Ollama 等），保存后对话页顶部可直接切换，无需重启。
                      </CardDescription>
                    </div>
                    <Button variant="outline" size="sm" className="rounded-full" onClick={openCreate}>
                      <Plus className="size-3.5" />
                      新增模型
                    </Button>
                  </div>
                </CardHeader>
                <CardContent className="space-y-3">
                  {config.llm_models.length === 0 ? (
                    <div className="rounded-xl border border-dashed px-4 py-8 text-center text-sm text-muted-foreground">
                      还没有配置任何对话模型。点击右上角「新增模型」或在 <code>.env</code> 中配置 <code>RAG_LLM_*</code>。
                    </div>
                  ) : (
                    config.llm_models.map((item) => {
                      const testRes = testResults[item.id]
                      const testingThis = runTest.isPending && runTest.variables === item.id
                      return (
                        <div
                          key={item.id}
                          className="flex flex-col gap-3 rounded-xl border border-border/75 bg-card p-4 sm:flex-row sm:items-start sm:justify-between"
                        >
                          <div className="min-w-0 flex-1 space-y-1.5">
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="text-sm font-medium">{item.name}</span>
                              {item.is_default && (
                                <Badge className="rounded-full px-2 py-0 text-[11px] font-normal">默认</Badge>
                              )}
                              <Badge variant="secondary" className="rounded-full px-2 py-0 text-[11px] font-normal">
                                {item.source === 'env' ? '.env 环境变量' : '自定义'}
                              </Badge>
                            </div>
                            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-xs text-muted-foreground">
                              <span>模型：{item.model}</span>
                              <span className="truncate">地址：{item.base_url}</span>
                              {item.api_key_hint && <span>Key：{item.api_key_hint}</span>}
                            </div>
                            {(item.temperature != null || item.timeout != null) && (
                              <div className="tabular flex flex-wrap items-center gap-x-3 text-[11px] text-muted-foreground">
                                {item.temperature != null && <span>温度：{item.temperature}</span>}
                                {item.timeout != null && <span>超时：{item.timeout}s</span>}
                              </div>
                            )}
                            {testRes && (
                              <div className="pt-0.5 text-xs">
                                {testRes.ok ? (
                                  <span className="inline-flex items-center gap-1.5 text-success">
                                    <CheckCircle2 className="size-3.5" />
                                    连接正常（{testRes.latency_ms} ms）
                                    {testRes.reply && <span className="text-muted-foreground">· 回复：{testRes.reply}</span>}
                                  </span>
                                ) : (
                                  <span className="inline-flex items-center gap-1.5 text-destructive">
                                    <XCircle className="size-3.5 shrink-0" />
                                    <span>测试失败（{testRes.latency_ms} ms）：{testRes.error}</span>
                                  </span>
                                )}
                              </div>
                            )}
                          </div>

                          <div className="flex shrink-0 flex-wrap items-center gap-1.5">
                            <Button
                              variant="outline"
                              size="xs"
                              className="rounded-full"
                              disabled={testingThis}
                              onClick={() => runTest.mutate(item.id)}
                            >
                              {testingThis ? <Loader2 className="size-3.5 animate-spin" /> : <PlugZap className="size-3.5" />}
                              测试
                            </Button>
                            {!item.is_default && (
                              <Button
                                variant="outline"
                                size="xs"
                                className="rounded-full"
                                disabled={makeDefault.isPending}
                                onClick={() => makeDefault.mutate(item.id)}
                              >
                                <Star className="size-3.5" />
                                设为默认
                              </Button>
                            )}
                            {item.source === 'db' && (
                              <>
                                <Button
                                  variant="ghost"
                                  size="icon-xs"
                                  aria-label={`编辑 ${item.name}`}
                                  onClick={() => openEdit(item)}
                                >
                                  <Pencil className="size-3.5" />
                                </Button>
                                <Button
                                  variant="ghost"
                                  size="icon-xs"
                                  aria-label={`删除 ${item.name}`}
                                  className="text-muted-foreground hover:text-destructive"
                                  onClick={() => setPendingDelete(item)}
                                >
                                  <Trash2 className="size-3.5" />
                                </Button>
                              </>
                            )}
                          </div>
                        </div>
                      )
                    })
                  )}
                </CardContent>
              </Card>

              {/* 2. 向量化、精排与存储引擎（系统专有，.env 控制） */}
              <Card className="rounded-2xl shadow-none">
                <CardHeader>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <CardTitle className="flex items-center gap-2 text-base">
                        <Layers className="size-4 text-muted-foreground" />
                        向量化、精排与解析引擎
                      </CardTitle>
                      <CardDescription className="mt-1">
                        由 <code>.env</code> 环境变量控制、全系统知识库共用；修改后需重启服务生效。
                      </CardDescription>
                    </div>
                    <Badge variant="outline" className="rounded-full font-mono text-[11px] font-normal">
                      device: {config.device}
                    </Badge>
                  </div>
                </CardHeader>
                <CardContent>
                  <div className="grid gap-3 sm:grid-cols-3">
                    <div className="rounded-xl border border-border/75 bg-muted/20 p-3.5">
                      <p className="text-xs text-muted-foreground">Embedding 模型</p>
                      <p className="mt-1 truncate font-mono text-sm font-medium">{config.embedding.model ?? '—'}</p>
                      <p className="mt-1 text-[11px] text-muted-foreground">
                        提供方：{config.embedding.provider} · 更换需重建所有库索引
                      </p>
                    </div>
                    <div className="rounded-xl border border-border/75 bg-muted/20 p-3.5">
                      <p className="text-xs text-muted-foreground">Reranker 精排模型</p>
                      <p className="mt-1 truncate font-mono text-sm font-medium">
                        {config.reranker.provider === 'none' ? '未启用' : (config.reranker.model ?? '—')}
                      </p>
                      <p className="mt-1 text-[11px] text-muted-foreground">
                        提供方：{config.reranker.provider} · 更换建议重新校准拒答阈值
                      </p>
                    </div>
                    <div className="rounded-xl border border-border/75 bg-muted/20 p-3.5">
                      <p className="flex items-center gap-1 text-xs text-muted-foreground">
                        <Database className="size-3" />
                        向量库与解析
                      </p>
                      <p className="mt-1 font-mono text-sm font-medium">{config.vector_store}</p>
                      <p className="mt-1 text-[11px] text-muted-foreground">
                        PDF 表格 Markdown 提取 · 表格/代码块切分保护
                      </p>
                    </div>
                  </div>
                </CardContent>
              </Card>

              {/* 3. 全局默认检索与安全状态 */}
              <Card className="rounded-2xl shadow-none">
                <CardHeader>
                  <CardTitle className="flex items-center gap-2 text-base">
                    <Shield className="size-4 text-muted-foreground" />
                    全局默认参数与安全状态
                  </CardTitle>
                  <CardDescription>
                    未配置库级覆盖的知识库将继承下方默认值；如需按库单独调整，请进入对应知识库的「库设置」。
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  <dl className="grid gap-3 text-sm sm:grid-cols-3">
                    <div className="rounded-xl border border-border/60 px-3.5 py-2.5">
                      <dt className="text-xs text-muted-foreground">默认检索模式（可按库覆盖）</dt>
                      <dd className="mt-0.5 font-medium">{MODE_LABELS[config.retrieval_defaults.mode]}</dd>
                    </div>
                    <div className="rounded-xl border border-border/60 px-3.5 py-2.5">
                      <dt className="text-xs text-muted-foreground">精排 Top K（可按库覆盖）</dt>
                      <dd className="tabular mt-0.5 font-medium">{config.retrieval_defaults.rerank_k}</dd>
                    </div>
                    <div className="rounded-xl border border-border/60 px-3.5 py-2.5">
                      <dt className="text-xs text-muted-foreground">拒答阈值 / 上下文阈值（可按库覆盖）</dt>
                      <dd className="tabular mt-0.5 font-medium">
                        {config.retrieval_defaults.min_score} / {config.retrieval_defaults.context_min_score}
                      </dd>
                    </div>
                    <div className="rounded-xl border border-border/60 px-3.5 py-2.5">
                      <dt className="text-xs text-muted-foreground">对话历史窗口</dt>
                      <dd className="tabular mt-0.5 font-medium">最近 {config.retrieval_defaults.chat_history_turns} 轮</dd>
                    </div>
                    <div className="rounded-xl border border-border/60 px-3.5 py-2.5">
                      <dt className="text-xs text-muted-foreground">Agent 单轮工具调用上限</dt>
                      <dd className="tabular mt-0.5 font-medium">{config.retrieval_defaults.agent_max_tool_calls} 次</dd>
                    </div>
                    <div className="rounded-xl border border-border/60 px-3.5 py-2.5">
                      <dt className="text-xs text-muted-foreground">API Key 鉴权（RAG_API_KEY）</dt>
                      <dd className="mt-0.5 font-medium">
                        {config.auth_required ? '已开启' : '未开启（仅建议本机使用）'}
                      </dd>
                    </div>
                  </dl>
                </CardContent>
              </Card>
            </>
          )}
        </div>
      </ScrollArea>

      {/* 新增 / 编辑对话模型弹窗 */}
      <Dialog open={dialogOpen} onOpenChange={(open) => !saveModel.isPending && setDialogOpen(open)}>
        <DialogContent className="sm:max-w-lg">
          <DialogHeader>
            <DialogTitle>{editing ? '编辑对话模型' : '新增对话模型'}</DialogTitle>
            <DialogDescription>
              填写任意 OpenAI 兼容接口地址、模型 ID 与 API Key。密钥仅保存在本地 SQLite，不会明文回传前端。
            </DialogDescription>
          </DialogHeader>
          <div className="space-y-3.5 py-1">
            <div className="space-y-1.5">
              <label htmlFor="llm-name" className="text-sm font-medium">
                显示名称
              </label>
              <Input
                id="llm-name"
                value={form.name}
                maxLength={64}
                placeholder="例如：DeepSeek-R1 / 豆包思考模型 / 本地 Ollama"
                onChange={(e) => setForm((f) => ({ ...f, name: e.target.value }))}
              />
            </div>

            <div className="space-y-1.5">
              <label htmlFor="llm-base-url" className="text-sm font-medium">
                Base URL（OpenAI 兼容）
              </label>
              <Input
                id="llm-base-url"
                value={form.baseUrl}
                placeholder="https://api.deepseek.com/v1"
                onChange={(e) => setForm((f) => ({ ...f, baseUrl: e.target.value }))}
              />
            </div>

            <div className="space-y-1.5">
              <label htmlFor="llm-model" className="text-sm font-medium">
                模型 ID
              </label>
              <Input
                id="llm-model"
                value={form.model}
                placeholder="例如：deepseek-chat / doubao-seed-2-0-lite-260428"
                onChange={(e) => setForm((f) => ({ ...f, model: e.target.value }))}
                className="font-mono text-sm"
              />
            </div>

            <div className="space-y-1.5">
              <label htmlFor="llm-api-key" className="text-sm font-medium">
                API Key
              </label>
              <Input
                id="llm-api-key"
                type="password"
                autoComplete="new-password"
                value={form.apiKey}
                placeholder={editing ? `留空则保留原密钥（当前 ${editing.api_key_hint || '已配置'}）` : 'sk-...（本地 Ollama 可填 ollama）'}
                onChange={(e) => setForm((f) => ({ ...f, apiKey: e.target.value }))}
              />
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <div className="space-y-1.5">
                <label htmlFor="llm-temp" className="text-sm font-medium">
                  温度（可选，0~2）
                </label>
                <Input
                  id="llm-temp"
                  type="number"
                  step="0.1"
                  min={0}
                  max={2}
                  placeholder="留空沿用全局"
                  value={form.temperature}
                  onChange={(e) => setForm((f) => ({ ...f, temperature: e.target.value }))}
                />
              </div>
              <div className="space-y-1.5">
                <label htmlFor="llm-timeout" className="text-sm font-medium">
                  超时秒数（可选）
                </label>
                <Input
                  id="llm-timeout"
                  type="number"
                  min={1}
                  max={600}
                  placeholder="留空沿用全局"
                  value={form.timeout}
                  onChange={(e) => setForm((f) => ({ ...f, timeout: e.target.value }))}
                />
              </div>
            </div>

            <label className="inline-flex cursor-pointer items-center gap-2 pt-1 text-sm">
              <Checkbox
                checked={form.isDefault}
                onCheckedChange={(checked) => setForm((f) => ({ ...f, isDefault: checked === true }))}
              />
              <span>设为系统默认对话模型</span>
            </label>
          </div>
          <DialogFooter>
            <Button variant="outline" disabled={saveModel.isPending} onClick={() => setDialogOpen(false)}>
              取消
            </Button>
            <Button disabled={formInvalid || saveModel.isPending} onClick={() => saveModel.mutate()}>
              {saveModel.isPending && <Loader2 className="animate-spin" />}
              {editing ? '保存修改' : '添加模型'}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* 删除确认 */}
      <AlertDialog open={pendingDelete !== null} onOpenChange={(open) => !open && !removeModel.isPending && setPendingDelete(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>删除这个对话模型？</AlertDialogTitle>
            <AlertDialogDescription>
              将移除「{pendingDelete?.name}」（{pendingDelete?.model}），已有历史会话记录不会受影响。
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={removeModel.isPending}>取消</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={removeModel.isPending}
              onClick={(e) => {
                e.preventDefault()
                if (pendingDelete) removeModel.mutate(pendingDelete.id)
              }}
            >
              {removeModel.isPending && <Loader2 className="animate-spin" />}
              删除
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  )
}
