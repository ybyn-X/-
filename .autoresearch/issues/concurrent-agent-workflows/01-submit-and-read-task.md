# 从 Python 提交单节点任务，并从独立读取器取回结果

## Description

交付最短可用路径：调用方用 `open_runtime(definitions, data_dir, limits, policies)` 打开运行库，向一个已注册的单节点主题提交 JSON 输入。节点必须调用 `AgentFactory` 组装的 Agent；一次受理分配一个 `task_id`，不是等模型答完才发号。沿用已有 Builder 注入点，不改旧单 Agent CLI。

以 SQLite WAL 为唯一数据源。任务、节点执行与有序事件分别有记录；状态转换与相应事件在同一写事务提交。`get` 查已提交状态，`wait` 等收尾，`open_reader` 从独立连接读取。程序和后续中间件复用 `journal.emit(context, event)`；本卡只交付单节点的程序事件。暂不做分支、池限流、模型视图或崩溃接管。

开工条件：工作树里已有 `LangChainBuilder` 注入点，但设计核验时它不在提交 `92b6b48` 中。新工作树缺它时应确认可检出的基线，不另造工厂，也不替所有者提交未审改动。

## Demo path

用临时数据库和可阻塞的离线脚本模型运行本地 Python 示例。不释放模型，先取得 `TaskHandle` 并用另一个连接查任务；放行后 `wait` 取回声明产物。创建本卡时已实查公共运行库不可导入；验收终点是该示例通过，而不只是包可导入。

## Acceptance Criteria

- [ ] `submit(topic, inputs, workspace_root=...)` 在模型放行前返回 `{task_id, topic}`；只读连接此时能看到已提交的受理事件。等模型结束才返回、或只在内存可查均失败。
- [ ] 放行后 `wait` 与重新打开的读取器得到相同的成功终态和声明产物。任务与节点的起止记录关联到同一任务；不能把整段聊天历史当作默认产物。
- [ ] 对同主题同输入提交两次，ID 不同。查未知 ID 返回 `TASK_NOT_FOUND`；未知主题、非法输入或需要工作区却未提供有效目录，在受理前拒绝，不留伪任务。
- [ ] `events(task_id, view="program", after_seq=..., limit=...)` 只返回本任务、序号严格大于游标的事件；分页不丢不重，默认 100，拒绝超出 1 至 500 的页长。
- [ ] 注入写事务提交失败：调用方得到 `STORE_UNAVAILABLE`，不得确认未落库的受理或成功；独立读者不可能看到新状态却缺少同一事务的状态事件。

## Blocked by

None

## Priority

high

## SPEC Reference

SPEC §2 复用边界、§3 持久化、§4 公共接口、§6 存储错误、§9 测试映射。FR-1、FR-2、FR-5、FR-7、FR-16、FR-17。验收：US-001a、US-001b、US-001c（正常状态及未知 ID）、US-007a（任务和节点起止）。
