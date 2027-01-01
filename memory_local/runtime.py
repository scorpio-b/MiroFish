"""Wire one isolated Graphiti instance to the B2 local service."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path

os.environ.update(EMBEDDING_DIM="768", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false", GRAPHITI_TELEMETRY_ENABLED="false")

import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI
from graphiti_core import Graphiti
from graphiti_core.prompts.dedupe_edges import EdgeDuplicate
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.llm_client import LLMRuntime, LLMTransport
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient

from .encoders import Gemma, LocalBGE
from .ingest import GraphitiWriter
from .reader import GraphReader
from .service import serve

logger = logging.getLogger(__name__)
MEMORY_TIMEOUT = 90
MAX_MODEL_READ_SECONDS = 240


def _model_timeout(limit: int) -> httpx.Timeout:
    # 长输出沿用 develop 的每秒 96 Token 估算，只放宽读取，不改变连接和写入超时。
    read = min(MAX_MODEL_READ_SECONDS, max(MEMORY_TIMEOUT, limit / 96))
    return httpx.Timeout(MEMORY_TIMEOUT, read=read)


def memory_model_client(*, api_key: str, base_url: str) -> AsyncOpenAI:
    """Use the same transport and no implicit retries in service and acceptance runs."""
    return AsyncOpenAI(
        api_key=api_key, base_url=base_url, max_retries=0, timeout=MEMORY_TIMEOUT,
        http_client=httpx.AsyncClient(timeout=MEMORY_TIMEOUT, trust_env=False, follow_redirects=False),
    )


def _expanded_limit(limit, usage):
    inputs = getattr(usage, "prompt_tokens", None)
    used = getattr(usage, "completion_tokens", None)
    total = getattr(usage, "total_tokens", None)
    if (not all(type(n) is int and n > 0 for n in (limit, inputs, used, total))
            or used != limit or inputs + used != total):
        return None
    # Match develop: grow by 25-100% according to the input size.
    return limit + min(limit, max(1, limit // 4, inputs // 2))


class GraphJSONClient(OpenAIGenericClient):
    """Adapt a schema-shaped result only when it is an unambiguous, valid instance."""

    async def _generate_response_with_retry(self, messages, response_model, max_tokens, model_size, *, model):
        """Do not replay an ambiguous failure through the SDK's retry loop."""
        prompt = [{"role": m.role, "content": self._clean_input(m.content)}
                  for m in messages if m.role in ("system", "user")]
        limit = max_tokens
        for attempt in (1, 2):
            result = await self.client.chat.completions.create(
                model=model or self.model, messages=prompt, temperature=self.temperature,
                response_format=self._build_response_format(response_model), max_tokens=limit,
                timeout=_model_timeout(limit))
            choice = result.choices[0]
            if getattr(choice.message, "refusal", None):
                raise ValueError("Graph response refused")
            if choice.finish_reason == "stop" and choice.message.content:
                return json.loads(self._strip_code_fences(choice.message.content))
            if choice.finish_reason != "length":
                raise ValueError("Incomplete graph response")

            # A length receipt, not a parse error, can justify one larger request.
            usage = getattr(result, "usage", None)
            target = _expanded_limit(limit, usage) if attempt == 1 else None
            logger.warning("graph_truncated schema=%s attempt=%s limit=%s used=%s next_limit=%s",
                           getattr(response_model, "__name__", "unknown"), attempt, limit,
                           getattr(usage, "completion_tokens", None), target)
            if target is None:
                raise ValueError("Graph response truncated")
            limit = target

    async def generate_response(self, messages, response_model=None, *args, **kwargs):
        data = await super().generate_response(messages, response_model, *args, **kwargs)
        if (response_model is EdgeDuplicate and isinstance(data, dict)
                and (set(data) == {"properties"} or (
                    set(data) == {"title", "type", "properties"}
                    and data["title"] == "EdgeDuplicate" and data["type"] == "object"))
                and isinstance(data["properties"], dict)
                and set(data["properties"]) == set(EdgeDuplicate.model_fields)):
            return EdgeDuplicate.model_validate(data["properties"], strict=True).model_dump()
        return data


@asynccontextmanager
async def connect(uri, auth, client, embed, ranker, model):
    adapter = GraphJSONClient(
        config=LLMConfig(model=model, small_model=model, temperature=0),
        client=client, structured_output_mode="json_object", max_tokens=4096)
    runtime = LLMRuntime(model=LLMTransport(adapter).model(model))
    graph = Graphiti(graph_driver=Neo4jDriver(uri, *auth), embedder=embed, cross_encoder=ranker,
                     llm_runtime=runtime, max_coroutines=1)
    try:
        await graph.build_indices_and_constraints()
        await graph.driver.client.execute_query("CALL db.awaitIndexes(60)", database_="neo4j")
        yield graph
    finally:
        await graph.close()


def validate_runtime(env):
    port = int(env["MIROFISH_MEMORY_PORT"])
    token = env["MIROFISH_MEMORY_TOKEN"]
    if not 1 <= port <= 65535 or len(token) < 32 or not token.isascii() or token.strip() != token:
        raise ValueError("Invalid local connection")
    bolt = env.get("MIROFISH_NEO4J_PORT", "")
    if not bolt.isdecimal() or len(bolt) > 5 or not 1 <= int(bolt) <= 65535 or int(bolt) == port:
        raise ValueError("MIROFISH_NEO4J_PORT 无效或与记忆服务端口冲突")
    for key in ("MIROFISH_NEO4J_USER", "MIROFISH_NEO4J_PASSWORD", "LLM_API_KEY"):
        if not env.get(key, "").strip():
            raise ValueError(f"{key} 未配置")
    for key, child in (("MIROFISH_GEMMA_PATH", ""), ("MIROFISH_MODEL_DIR", "bge")):
        root = Path(env.get(key, "")) / child
        if not root.is_absolute() or not (root / "config.json").is_file():
            raise ValueError(f"{key} 须为绝对路径，请检查 {child}/config.json")
        if not any(p.stat().st_size for p in root.glob("*.safetensors") if p.is_file()):
            raise ValueError(f"{key} 未找到非空 safetensors 权重")
    if env.get("MIROFISH_ENCODER_DEVICE", "mps") not in ("mps", "cpu"):
        raise ValueError("MIROFISH_ENCODER_DEVICE 无效")
    return port, token


async def main(*, check_only=False):
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)
    env = os.environ
    port, token = validate_runtime(env)
    if check_only:
        print("本地记忆静态检查通过；未加载权重、连接数据库或启动队列")
        return
    uri = "bolt://127.0.0.1:" + str(int(env["MIROFISH_NEO4J_PORT"]))
    auth = env["MIROFISH_NEO4J_USER"], env["MIROFISH_NEO4J_PASSWORD"]
    embed = Gemma(Path(env["MIROFISH_GEMMA_PATH"]))
    ranker = LocalBGE(Path(env["MIROFISH_MODEL_DIR"]))
    model = env.get("LLM_MODEL_NAME", "gpt-4o-mini")
    url = env.get("LLM_BASE_URL", "https://api.openai.com/v1")
    async with memory_model_client(api_key=env["LLM_API_KEY"], base_url=url) as client:
        async with connect(uri, auth, client, embed, ranker, model) as graph:
            async with serve(graph.driver.client, token, port, writer=GraphitiWriter(graph, embed),
                             reader=GraphReader(graph, embed)):
                await asyncio.Event().wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="仅检查配置、依赖及模型目录")
    asyncio.run(main(check_only=parser.parse_args().check))
