"""大模型工厂：按 Settings 创建聊天模型，是项目里唯一构造 ChatOpenAI / AsyncOpenAI 的地方。

- create_chat_model：LangChain 聊天模型（回答链、评测里的中文裁判）。
- create_ragas_llm：ragas 评测用的 LLM 包装（与上面同一套配置，仅在评测时才 import ragas）。
- purpose="answer" 用回答模型配置；purpose="eval" 用 eval_llm_* 覆盖项（未设置的项沿用回答模型）。

新增协议（如 anthropic）：config.Settings.llm_protocol 加一个字面量，再在下面各工厂函数里加一个分支即可，
调用方都不用改。协议无法识别时在构造阶段（服务启动）就抛 ValueError，而不是等到第一次请求。
"""
from langchain_core.language_models import BaseChatModel

from ragbase.config import LLMConfig, LlmPurpose, Settings

SUPPORTED_PROTOCOLS = ("openai",)


def _check_protocol(config: LLMConfig) -> None:
    if config.protocol not in SUPPORTED_PROTOCOLS:
        raise ValueError(f"不支持的大模型协议 {config.protocol!r}（RAG_LLM_PROTOCOL），目前支持：{'、'.join(SUPPORTED_PROTOCOLS)}")


def create_chat_model_from_config(config: LLMConfig) -> BaseChatModel | None:
    """直接按 LLMConfig 创建聊天模型（供多对话模型切换与连通性测试复用）。"""
    _check_protocol(config)
    if not config.configured:
        return None
    if config.protocol == "openai":
        return _create_reasoning_chat_openai(config)
    raise ValueError(f"未实现的大模型协议：{config.protocol!r}")


def create_chat_model(settings: Settings, purpose: LlmPurpose = "answer") -> BaseChatModel | None:
    """按配置创建聊天模型；模型名 / 地址 / 密钥没配齐返回 None（服务仍可只检索）；协议不支持抛 ValueError。

    超时与重试由底层客户端处理：llm_timeout 是单次请求超时，llm_max_retries 是超时 / 连接错误 / 429 / 5xx 的
    自动重试次数（指数退避），所以最坏等待约 llm_timeout * (llm_max_retries + 1) 再加退避间隔。
    """
    return create_chat_model_from_config(settings.llm_config(purpose))


def _extract_raw_reasoning(mapping: dict | None) -> str:
    if not isinstance(mapping, dict):
        return ""
    value = mapping.get("reasoning_content") or mapping.get("reasoning")
    return value if isinstance(value, str) else ""


def _create_reasoning_chat_openai(config: LLMConfig) -> BaseChatModel:
    """ChatOpenAI 的轻量扩展：保留 OpenAI 兼容思考模型（豆包 / DeepSeek R1 / Qwen3 等）返回的
    reasoning_content / reasoning 字段到 additional_kwargs['reasoning_content']，
    非思考模型行为与原生 ChatOpenAI 完全一致。
    """
    from langchain_openai import ChatOpenAI

    class ReasoningChatOpenAI(ChatOpenAI):
        def _convert_chunk_to_generation_chunk(self, chunk: dict, default_chunk_class: type, base_generation_info: dict | None):
            gen = super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
            if gen is None:
                return None
            choices = chunk.get("choices") or (chunk.get("chunk") or {}).get("choices") or []
            if choices:
                reasoning = _extract_raw_reasoning(choices[0].get("delta"))
                if reasoning:
                    gen.message.additional_kwargs["reasoning_content"] = reasoning
            return gen

        def _create_chat_result(self, response, generation_info: dict | None = None):
            result = super()._create_chat_result(response, generation_info)
            response_dict = (
                response
                if isinstance(response, dict)
                else response.model_dump(exclude={"choices": {"__all__": {"message": {"parsed"}}}}, warnings=False)
            )
            for gen, choice in zip(result.generations, response_dict.get("choices") or []):
                reasoning = _extract_raw_reasoning((choice or {}).get("message"))
                if reasoning:
                    gen.message.additional_kwargs["reasoning_content"] = reasoning
            return result

    return ReasoningChatOpenAI(
        model=config.model,
        api_key=config.api_key,
        base_url=config.base_url,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        timeout=config.timeout,
        max_retries=config.max_retries,
    )


def create_ragas_llm(settings: Settings, cache=None):
    """创建 ragas 用的 LLM 包装；配置不全返回 None。cache 为 ragas 的缓存后端（可选）。"""
    config = settings.llm_config("eval")
    _check_protocol(config)
    if not config.configured:
        return None
    if config.protocol == "openai":
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory

        client = AsyncOpenAI(
            api_key=config.api_key.get_secret_value(),
            base_url=config.base_url,
            timeout=config.timeout,
            max_retries=config.max_retries,
        )
        options = {"max_tokens": config.max_tokens} if config.max_tokens else {}
        return llm_factory(
            model=config.model,
            provider="openai",
            client=client,
            cache=cache,
            temperature=config.temperature,
            **options,
        )
    raise ValueError(f"未实现的大模型协议：{config.protocol!r}")
