"""Internal replay of model decisions and external actions. No business payload protocol."""
import asyncio
import hashlib
import json
from contextvars import ContextVar
from uuid import uuid4
from agent_runtime.providers import Problem, check_choice

active = ContextVar('active_checkpoint', default=None)
# For hosts that already support idempotency. Never inject parameters into MCP.
operation_key = ContextVar('operation_key', default=None)

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def model_usage(run):
    if "modelUsage" in run:
        return run["modelUsage"]
    # Older checkpoints recorded one receipt per saved decision.
    models = run["models"]
    return [models[key]["usage"] for key in sorted(models, key=int)]


class Journal:
    def __init__(self, run, save, modes, limit):
        self.run, self.save, self.modes, self.limit = run, save, modes, limit
        self.usage = model_usage(run)
        run["modelUsage"] = self.usage
        self.lock = asyncio.Lock()
        self.paused = False

    async def decision(self, number, obj, calls, send, prepare):
        from .execution import current
        execution = current.get()
        prior = self.run['models'].get(str(number))
        if prior:
            # Earlier records projected once per decision, before connection retries.
            attempt = prior.get("projectedAttempt", max(number, execution.attempts + 1) if execution else number)
            budget = prior["budget"]
            signature, _ = prepare(attempt, budget["retried"] and not budget.get("reduced"))
            if prior['signature'] != signature or ("sent" in prior and prior["sent"] != digest(obj)):
                raise Problem('恢复时模型输入已变化，停止重放。')
            if execution:
                execution.attempts = prior.get("attempts", number)
            calls.append(prior['usage'])
            check_choice(prior["response"]["choices"][0])
            return prior['response'], prior['budget']
        response, budget, signature = await send()
        # Keep only the public assistant decision, not provider reasoning or opaque metadata.
        choice = response['choices'][0]
        message = choice['message']
        replay = {k: response[k] for k in ('id','model','created','object','usage') if k in response}
        replay['choices'] = [dict(index=0, finish_reason=choice.get('finish_reason'),
                                 message={k: message[k] for k in ('content','tool_calls','role','refusal') if k in message})]
        self.run['models'][str(number)] = dict(
            signature=signature, sent=digest(obj), response=replay, usage=calls[-1], budget=budget,
            projectedAttempt=execution.attempts if execution else number,
        )
        if execution:
            self.run["models"][str(number)]["attempts"] = execution.attempts
        await self.save()
        return replay, budget

    async def tool(self, number, call_id, op, args, invoke, children, nested):
        if not call_id:
            raise Problem('缺少工具调用标识，无法安全恢复。')
        key = str(number)+'/'+call_id
        mode = self.modes[op]
        if mode == 'deny':
            raise Problem('宿主禁止此工具。')
        async with self.lock:
            if self.paused:
                raise Problem('本轮正在等待处理。')
            item = self.run['tools'].get(key)
            if item and digest([op,args,mode]) != item['signature']:
                raise Problem('待执行的工具或参数发生变化。')
            if not item:
                item = dict(op=op, args=args, mode=mode, signature=digest([op,args,mode]),
                            action=uuid4().hex, state='pending' if mode == 'approve' else 'ready')
                self.run['tools'][key] = item
            if item['state'] == 'done':
                children.extend(item.get('children', []))
                nested.extend(item.get('nested', []))
                return item['value']
            if item['state'] == 'running' and mode != 'read':
                item['state'] = 'unknown'
            if item['state'] in ('pending','unknown'):
                self.paused = True
                self.run.update(status=item['state'], waiting=key)
                await self.save()
                raise Problem('等待业务确认。')
            if item['state'] != 'ready' and mode != 'read':
                raise Problem('不能再次执行该操作。')
            from .execution import current
            execution = current.get()
            if (mode != "read" and execution and "reserve_final_answer" in execution.options.tools.rules
                    and max(execution.attempts, self.run.get("modelAttempts", 0)) >= execution.max_calls):
                raise Problem("没有剩余的模型答复机会，未执行写入。")
            item['state'] = 'running'
            # Fence the worker and commit intent before dispatch.
            await self.save()
        token = operation_key.set(item['action'])
        try:
            result = await invoke()
        except Exception:
            if mode != 'read':
                async with self.lock:
                    self.paused = True
                    item['state'] = 'unknown'
                    self.run.update(status='unknown', waiting=key)
                    await self.save()
            raise
        finally:
            operation_key.reset(token)
        async with self.lock:
            item.update(state='done', value=result, children=children, nested=nested)
            await self.save()
        return result
