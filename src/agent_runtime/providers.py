"""Model transports registered by the host application."""
from pathlib import Path
from time import monotonic
import asyncio, hashlib, os
import httpx
from contextvars import ContextVar
from .registry import CatalogMap, notify
from . import tracing

# Optional in-process test observer. Only the host running an isolated evaluation installs it.
evaluation_observer=ContextVar("evaluation_observer",default=None)

ROOT=Path(__file__).resolve().parent
CUSTOM=CatalogMap("providers")
class Problem(Exception):pass
class ContextOverflow(Problem):pass
class AccessDenied(Problem):pass


class MissingEvidence(Problem):
    """Stop this turn without asking the model to invent a missing observation."""

class ModelBlocked(Problem):
    """A provider rejection is terminal. Keep the reason, not the rejected text."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__("模型服务过滤了本次输出。" if reason == "content_filter" else "模型拒绝了本次请求。")


def check_choice(choice):
    reason = choice.get("finish_reason")
    if reason == "content_filter":
        raise ModelBlocked("content_filter")
    if (choice.get("message") or {}).get("refusal"):
        raise ModelBlocked("refusal")
    if reason == "length":
        raise Problem("模型输出达到上限，请缩小本次修改范围。")
    if reason in ("abort", "server_interrupted", "aborted", "insufficient_system_resource"):
        raise Problem("模型服务中断了本次生成。")


def check_context_error(data):
    error = data.get('error') if isinstance(data,dict) else None
    if isinstance(error,dict) and (error.get('code') in ('context_length_exceeded','context_window_exceeded') or error.get('type')=='context_length_exceeded'):
        raise ContextOverflow('输入超过模型上下文窗口。')

def models():
    return {key: provider["model"] for key, provider in CUSTOM.items()}

def cache_stats(calls):
    valid=[c for c in calls if c["read"] is not None and c["input"] is not None]
    known=sum(c["input"] for c in valid)
    hit=sum(c["read"] for c in valid)
    return {"count":len(calls),"measured":len(valid),"input":sum(c['input'] or 0 for c in calls),"output":sum(c['output'] or 0 for c in calls),"read":hit if valid else None,"knownInput":known,"ratio":round(hit/known,5) if known else None,"calls":calls}

def visible_answer(text):
    """Some chat gateways put the reasoning boundary inside the public field."""
    import re
    if not isinstance(text,str):return text
    tail=re.split(r'</(?:think|reasoning|analysis)\s*>',text,flags=re.I)[-1]
    if re.search(r'<(?:think|reasoning|analysis)\b',tail,re.I):
        raise Problem("模型未返回完整的公开答复，请重试。")
    return tail.strip() if tail!=text else text

async def completion(key,body,calls,stage,*,prepare=None):
    from .execution import current
    run = current.get()

    async def attempt():
        start_time = monotonic()
        with tracing.step("model", provider=key, stage=stage) as trace:
            notify("before_model_call", provider=key, stage=stage)
            try:
                return await _completion(key, body, calls, stage, trace)
            except BaseException as exc:
                trace.meta["error"] = type(exc).__name__
                raise
            finally:
                trace.meta["ms"] = round(1000 * (monotonic() - start_time), 3)
                notify("after_model_call", **trace.meta)

    if run:
        return await run.model(attempt, stage, prepare=prepare)
    if prepare:
        prepare(None)
    return await attempt()


async def _completion(key,body,calls,stage,trace):
    if key not in models():raise Problem("所选模型未连接，请先配置连接。")
    model=models()[key]
    start=monotonic()
    observer=evaluation_observer.get()
    if observer:
        from copy import deepcopy
        observer(deepcopy(body),stage,calls)
    if "send" in CUSTOM[key]:
        import inspect
        from copy import deepcopy
        send = CUSTOM[key]["send"]
        request = {**deepcopy(body), "model":model, "stream":False}
        trace.capture(request=request)
        data = send(request) if inspect.iscoroutinefunction(send) else await asyncio.to_thread(send,request)
        if inspect.isawaitable(data):
            data = await data
    else:
        conf=CUSTOM[key]
        req={**body,"model":model,"stream":False}
        if conf["gpt"]:
            if "max_tokens" in req:req["max_completion_tokens"]=req.pop("max_tokens")
            req.pop("temperature",None)
        trace.capture(request=req)
        try:
            from .execution import current
            run = current.get()
            timeout = run.options.model.timeout_s if run else 95
            async with httpx.AsyncClient(trust_env=False,timeout=timeout) as cli:
                res=await cli.post(conf["url"]+"/chat/completions",headers={"Authorization":"Bearer "+conf["token"]} if conf["token"] else {},json=req)
            if res.status_code in (400,413,422):
                try:check_context_error(res.json())
                except ValueError:pass
            if not res.is_success:raise Problem("连接返回 HTTP "+str(res.status_code)+"。请检查模型 ID、密钥及 Chat Completions 支持情况。")
            data=res.json()
        except (httpx.HTTPError, ValueError) as error:
            if run and isinstance(error, httpx.TransportError):
                raise
            raise Problem("模型接口不可达或响应格式无效。") from error
    trace.meta["provider_response_id"] = data.get("id")
    check_context_error(data)
    if data.get("error"):raise Problem("模型服务返回错误。")
    if not data.get("choices"):raise Problem("模型未返回结果")
    u=data.get('usage') or {}
    def norm(n):return n if type(n) is int and n>=0 else None
    i,o=norm(u.get('prompt_tokens')),norm(u.get('completion_tokens'))
    read=norm((u.get('prompt_tokens_details') or {}).get('cached_tokens'))
    if read is not None and (i is None or read>i):read=None
    calls.append(dict(stage=stage,responseKey=hashlib.sha256(data['id'].encode()).hexdigest()[:16] if data.get('id') else None,model=data.get("model") or model,input=i,output=o,read=read,ms=round(1000*(monotonic()-start))))
    trace.meta.update(response_key=calls[-1]["responseKey"], input=i, output=o, read=read,
                      finish_reason=data["choices"][0].get("finish_reason"))
    # Only actual provider responses pass here. Replaying a checkpoint never does.
    from .checkpoints import active
    journal = active.get()
    if journal is not None:
        journal.usage.append(calls[-1])
    check_choice(data["choices"][0])
    for choice in data["choices"]:
        m=choice.get("message") or {}
        if 'content' in m:m['content']=visible_answer(m['content'])
    message = data["choices"][0].get("message") or {}
    if trace.payload is not None:
        trace.capture(response={k: message[k] for k in ("content", "tool_calls", "role", "refusal") if k in message})
    return data

if os.environ.get("OPENAI_API_KEY"):
    CUSTOM["gpt"]={"token":os.environ["OPENAI_API_KEY"],"model":os.environ.get("OPENAI_MODEL","gpt-4.1-mini"),"url":"https://api.openai.com/v1","gpt":True}
