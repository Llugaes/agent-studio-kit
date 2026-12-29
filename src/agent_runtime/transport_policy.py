"""Bound the wire projection only. The archive and Pydantic AI history stay intact."""
from agent_runtime.history_budget import estimate
from agent_runtime.providers import ContextOverflow, Problem

def fit(body, budget, *, retry=False, projections=None):
    messages = body['messages']
    before = estimate(body)
    if not retry and (not budget or before <= budget):
        return 0
    last_user = max((i for i,m in enumerate(messages) if m['role']=='user'), default=-1)
    # Keep the latest evidence intact. Never discard system instructions, questions,
    # arguments or tool IDs. Prefer old returns, then earlier results within this turn.
    last_call = max((i for i,m in enumerate(messages) if m.get('tool_calls')), default=-1)
    changed = 0
    for i, message in enumerate(messages):
        if message['role'] != 'tool' or i >= max(last_user, last_call):
            continue
        if estimate(message.get('content')) < 96:
            continue
        messages[i] = {**message, 'content':'[旧工具正文已从工作上下文移除。不要据此推断结果。]'}
        changed += 1
        if not retry and estimate(body) <= budget:
            break
    # Only adaptive results without a remaining field-read opportunity qualify.
    if projections and (retry or (budget and estimate(body) > budget)):
        for i in range(max(last_user, last_call) + 1, len(messages)):
            message = messages[i]
            key = message.get("tool_call_id")
            if message['role'] != 'tool' or key not in projections:
                continue
            content = projections[key]()
            if content is None or estimate(content) >= estimate(message.get("content")):
                continue
            messages[i] = {**message, "content": content}
            changed += 1
            if not retry and estimate(body) <= budget:
                break
    if budget and estimate(body) > budget:
        raise Problem('本轮输入仍超过宿主配置的窗口，请缩小范围。')
    if retry and not changed:
        raise ContextOverflow('当前问题或最新结果过大，没有可安全精简的旧工具内容。')
    return changed

async def model_step(body, send, budget=None, projections=None):
    before = estimate(body)
    changed = fit(body, budget, projections=projections)
    retried = False
    try:
        response = await send()
    except ContextOverflow:
        changed += fit(body, budget, retry=True, projections=projections)
        retried = True
        response = await send()
    return response, dict(before=before, after=estimate(body), pruned=changed, retried=retried)
