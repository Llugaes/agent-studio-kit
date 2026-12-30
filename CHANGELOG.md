# 更新日志

## 3.1.0 · 2026-12-30

### 新功能

- **对话历史**　已有会话数据库的应用可以用 `SegmentQueue` 在后台生成摘要。请求直接读取通过校验的摘要，尚未完成的部分继续用原答。应用可以沿用自己的缓存键和任务认领逻辑。
- **用量统计**　每次摘要尝试都会记录覆盖轮次、耗时、用量和采纳结果，方便把后台压缩成本与前台对话分开核算。

### 改进

- **长对话**　某段摘要因输出过长而截断时，队列会先处理其他段。等待期结束后，队列把截断段拆小重试，已经完成的段可继续复用。

### 升级方式

将依赖更新到 `leap-agent-studio-runtime==3.1.0` 并刷新锁文件。原有分段接口可继续使用。要接入自有缓存，从 `agent_runtime.segment_cache` 导入 `CachedBlock` 和 `SegmentQueue`，提供认领、保存和计量回调。[接入示例](https://github.com/Llugaes/agent-studio-kit/blob/v3.1.0/docs/context.md)

## 3.0.0

- **首次公开发布**　可通过 PyPI 安装 `leap-agent-studio-runtime`，在 Python 应用中注册模型和工具，配置调用预算、会话存储与异步摘要。
- **迁移**　旧发行包 `agent-studio-runtime` 使用相同的 `agent_runtime` 导入目录。升级时请替换依赖、更新锁文件，并在干净环境中安装。[3.0.0 版本页](https://pypi.org/project/leap-agent-studio-runtime/3.0.0/)
