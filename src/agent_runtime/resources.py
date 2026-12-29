from contextlib import asynccontextmanager
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import PaginatedRequestParams
import asyncio, httpx2, re, hashlib, json
from urllib.parse import urlsplit
from agent_runtime.providers import Problem
from .registry import CatalogMap

from contextvars import ContextVar
active_data = ContextVar("case", default="A")
servers = CatalogMap("servers")
tools = CatalogMap("tools")
skills = CatalogMap("skills")


def mcp_result(receipt,name):
    """Text/JSON model adapter. Never infer a business schema from a text block."""
    if receipt.is_error:raise Problem('MCP 工具 '+name+' 执行失败。')
    if any(block.type!='text' for block in receipt.content):
        raise Problem('MCP 工具 '+name+' 返回非文本内容。当前模型连接支持文本与结构化数据。')
    blocks=[{'type':'text','text':block.text} for block in receipt.content]
    structured=receipt.structured_content
    if structured is None:
        value=blocks[0]['text'] if len(blocks)==1 else blocks
    else:
        # MCP allows a backwards-compatible text copy. Compare only when both exist.
        if len(blocks)==1:
            try:
                mirror=json.loads(blocks[0]['text'])
                if json.dumps(mirror,sort_keys=True)==json.dumps(structured,sort_keys=True):blocks=[]
            except (ValueError,RecursionError):pass
        value={'structuredContent':structured,'content':blocks} if blocks else structured
    if len(json.dumps(value,ensure_ascii=False))>16000:raise Problem('工具结果过大，请缩小查询范围后重试。')
    return value

def check_url(url):
    u=urlsplit(url)
    if not u.hostname or u.username or u.password or u.fragment or u.query or (u.scheme!="https" and not(u.scheme=="http" and u.hostname in ["127.0.0.1","localhost","::1"])):
        raise Problem("请使用 HTTPS 或本机 HTTP 地址，凭据只填在密钥栏。")
    return url.rstrip("/")


async def _reject_redirect(response: httpx2.Response):
    # The SDK follows same-origin redirects independently of the HTTP client's setting.
    if response.has_redirect_location:
        raise Problem("MCP 地址不能重定向。")


@asynccontextmanager
async def session(server, *, timeout=20):
    if not server["url"]:
        params = server.get("stdio")
        if not isinstance(params, StdioServerParameters):
            raise Problem("MCP stdio transport requires explicit parameters.")
        async with stdio_client(params) as (receive,send):
            async with ClientSession(receive,send) as s:
                await s.initialize()
                yield s
    else:
        headers={"Authorization":"Bearer "+server['token']} if server["token"] else {}
        async with httpx2.AsyncClient(
            headers=headers, timeout=timeout, trust_env=False, follow_redirects=False,
            event_hooks={"response": [_reject_redirect]},
        ) as cli:
            async with streamable_http_client(server["url"],http_client=cli) as (receive,send):
                async with ClientSession(receive,send) as s:
                    await s.initialize()
                    yield s

async def connect(key,config):
    staged={}
    try:
        async with asyncio.timeout(25):
            async with session(config) as s:
                cursor=None
                for _ in range(6):
                    params=PaginatedRequestParams(cursor=cursor) if cursor else None
                    page=await s.list_tools(params=params)
                    for t in page.tools:
                        raw=t.name
                        rules=config.get('access')
                        if rules is None:
                            if not (t.annotations and t.annotations.read_only_hint is True):
                                continue
                            access='read'
                        else:
                            access=rules.get(raw,rules.get('*','deny'))
                            if access=='deny':continue
                            if access not in ('read','approve','allow'):raise Problem('未知的宿主工具授权。')
                        safe=key+"_"+re.sub(r'[^a-zA-Z0-9_-]','_',raw)[:38]+"_"+hashlib.sha256(raw.encode()).hexdigest()[:5]
                        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,59}",safe) or len(staged)>=256:continue
                        staged[safe]={"access":access,"parallelSafe":bool(access=='read' and config.get("parallelSafe") and (rules is not None or (t.annotations and t.annotations.read_only_hint))),"name":raw,"server":key,"description":(t.description or raw)[:550],"schema":t.input_schema}
                    cursor=page.next_cursor
                    if not cursor:break
    except Exception as exc:raise Problem("MCP 连接失败，请检查服务配置与授权。") from exc
    if not staged:raise Problem("没有匹配宿主授权的工具。默认只登记带 readOnlyHint 的工具。")
    for n in list(tools):
        if tools[n]["server"]==key:del tools[n]
    servers[key]=config
    tools.update(staged)
    return len(staged)
