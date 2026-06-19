#!/usr/bin/env python3
"""
s06：Subagent —— 使用全新的 messages[] 启动子 Agent，实现上下文隔离。

  Parent Agent                           Subagent
  +------------------+                  +------------------+
  | messages=[...]   |                  | messages=[task]  | <-- fresh
  |                  |   分发任务       |                  |
  | tool: task       | ---------------> | own while loop   |
  |   prompt="..."   |                  |   bash/read/...  |
  |                  |   只返回摘要   |   (max 30 turns) |
  | result = "..."   | <--------------- | return last text |
  +------------------+                  +------------------+
        ^                                      |
        |       中间过程结果会被丢弃  |
        +--------------------------------------+

  Subagent tools: bash、read、write、edit、glob（没有 task —— 防止递归）

相较于 s05 的变化：
  + 新增 task 工具 + spawn_subagent()，并为子 Agent 使用全新的 messages[]
  + 安全限制：每个子 Agent 最多执行 30 轮
  + 新增 extract_text() 辅助函数
  子 Agent 不能再启动子子 Agent（因为 sub_tools 中没有 task 工具）。
  主循环保持不变：task 会通过 TOOL_HANDLERS 自动分发。

运行：python s06_subagent/code.py
依赖：pip install anthropic python-dotenv，并在 .env 中配置 ANTHROPIC_API_KEY
"""

import ast, json, os, subprocess
from pathlib import Path

# readline 只改善命令行交互体验；没有它时，程序依然可以正常运行。
try:
    import readline
    readline.parse_and_bind('set bind-tty-special-chars off')
except ImportError:
    pass

from anthropic import Anthropic
from dotenv import load_dotenv

# 加载 .env 中的 API Key、模型 ID、自定义 Base URL 等配置。
load_dotenv(override=True)

# 如果使用 Anthropic 兼容代理，移除可能冲突的旧鉴权变量。
if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

# 所有文件工具都以当前目录作为工作区根目录，safe_path 会防止越界访问。
WORKDIR = Path.cwd()
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]

# 从 s05 继承的内存 todo 状态。这里只保存在当前 Python 进程中。
CURRENT_TODOS: list[dict] = []

# 父 Agent 的系统提示词：遇到复杂子问题时，可以使用 task 工具启动子 Agent。
SYSTEM = (
    f"You are a coding agent at {WORKDIR}. "
    "For complex sub-problems, use the task tool to spawn a subagent."
)

# s06：子 Agent 有自己的系统提示词。
# 重点是“完成分配任务后返回简洁摘要”，并且“不要继续委托”，避免子 Agent 再开子 Agent。
SUB_SYSTEM = (
    f"You are a coding agent at {WORKDIR}. "
    "Complete the task you were given, then return a concise summary. "
    "Do not delegate further."
)


# ═══════════════════════════════════════════════════════════
#  来自 s02-s05（基本未改变）：基础工具实现
# ═══════════════════════════════════════════════════════════


def safe_path(p: str) -> Path:
    """把模型给出的路径解析到 WORKDIR 内，并阻止 ../ 等逃出工作区的路径。"""
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path


def run_bash(command: str) -> str:
    """在工作区内执行 shell 命令，返回 stdout + stderr。"""
    try:
        r = subprocess.run(command, shell=True, cwd=WORKDIR,
                           capture_output=True, text=True, timeout=120)
        out = (r.stdout + r.stderr).strip()
        # 工具输出会进入模型上下文，截断可以避免超长日志撑爆上下文。
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"


def run_read(path: str, limit: int | None = None) -> str:
    """读取工作区内文件；limit 用于只读取前 N 行。"""
    try:
        lines = safe_path(path).read_text().splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


def run_write(path: str, content: str) -> str:
    """写入文件，父目录不存在时自动创建。"""
    try:
        file_path = safe_path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"


def run_edit(path: str, old_text: str, new_text: str) -> str:
    """在文件中把 old_text 精确替换为 new_text，只替换第一次出现的位置。"""
    try:
        file_path = safe_path(path)
        text = file_path.read_text()
        if old_text not in text:
            return f"Error: text not found in {path}"
        file_path.write_text(text.replace(old_text, new_text, 1))
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"


def run_glob(pattern: str) -> str:
    """按 glob 模式搜索工作区内的文件。"""
    import glob as g
    try:
        results = []
        for match in g.glob(pattern, root_dir=WORKDIR):
            # glob 结果也要做工作区边界检查，保持安全模型一致。
            if (WORKDIR / match).resolve().is_relative_to(WORKDIR):
                results.append(match)
        return "\n".join(results) if results else "(no matches)"
    except Exception as e:
        return f"Error: {e}"


def _normalize_todos(todos):
    """校验并规范化 todo_write 的入参。"""
    if isinstance(todos, str):
        # 兼容手动测试时传入 JSON 字符串或 Python 字面量字符串。
        try:
            todos = json.loads(todos)
        except json.JSONDecodeError:
            try:
                todos = ast.literal_eval(todos)
            except (SyntaxError, ValueError):
                return None, "Error: todos must be a list or JSON array string"
    if not isinstance(todos, list):
        return None, "Error: todos must be a list"

    # 每个 todo 必须是带 content/status 的对象，并且 status 只能是三种固定状态。
    for i, t in enumerate(todos):
        if not isinstance(t, dict):
            return None, f"Error: todos[{i}] must be an object"
        if "content" not in t or "status" not in t:
            return None, f"Error: todos[{i}] missing 'content' or 'status'"
        if t["status"] not in ("pending", "in_progress", "completed"):
            return None, f"Error: todos[{i}] has invalid status '{t['status']}'"
    return todos, None


def run_todo_write(todos: list) -> str:
    """更新父 Agent 的当前任务清单，并打印到终端。"""
    global CURRENT_TODOS
    todos, error = _normalize_todos(todos)
    if error:
        return error
    CURRENT_TODOS = todos
    lines = ["\n\033[33m## Current Tasks\033[0m"]
    for t in CURRENT_TODOS:
        icon = {"pending": " ", "in_progress": "\033[36m▸\033[0m", "completed": "\033[32m✓\033[0m"}[t["status"]]
        lines.append(f"  [{icon}] {t['content']}")
    print("\n".join(lines))
    return f"Updated {len(CURRENT_TODOS)} tasks"


# 父 Agent 可见的工具列表。模型会根据这些 schema 决定是否发起工具调用。
TOOLS = [
    {"name": "bash", "description": "Run a shell command.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "read_file", "description": "Read file contents.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Write content to a file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "edit_file", "description": "Replace exact text in a file once.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}},
    {"name": "glob", "description": "Find files matching a glob pattern.",
     "input_schema": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}},
    {"name": "todo_write", "description": "Create and manage a task list for your current coding session.",
     "input_schema": {"type": "object", "properties": {"todos": {"type": "array", "items": {"type": "object", "properties": {"content": {"type": "string"}, "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}}, "required": ["content", "status"]}}}, "required": ["todos"]}},
]

# 父 Agent 工具分发表：模型返回 block.name 后，主循环用这个表找到真正的 Python 函数。
TOOL_HANDLERS = {
    "bash": run_bash, "read_file": run_read, "write_file": run_write,
    "edit_file": run_edit, "glob": run_glob, "todo_write": run_todo_write,
}


# ═══════════════════════════════════════════════════════════
#  s06 新增：Subagent —— 新 messages[]、只返回摘要
# ═══════════════════════════════════════════════════════════

# 子 Agent 可用的工具列表。它能读写文件和运行命令，但故意不给 task 工具。
SUB_TOOLS = [
    {"name": "bash", "description": "Run a shell command.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "read_file", "description": "Read file contents.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Write content to a file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "edit_file", "description": "Replace exact text in a file once.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}},
    {"name": "glob", "description": "Find files matching a glob pattern.",
     "input_schema": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}},
]
# 没有 "task" 工具：这是防止子 Agent 递归创建子子 Agent 的关键设计。

# 子 Agent 的工具分发表，与 SUB_TOOLS 保持一致。
SUB_HANDLERS = {
    "bash": run_bash, "read_file": run_read, "write_file": run_write,
    "edit_file": run_edit, "glob": run_glob,
}


def extract_text(content) -> str:
    """从 Anthropic 消息 content blocks 中提取所有 text 文本。"""
    if not isinstance(content, list):
        return str(content)
    return "\n".join(getattr(b, "text", "") for b in content if getattr(b, "type", None) == "text")


def spawn_subagent(description: str) -> str:
    """启动一个拥有全新上下文的子 Agent，最后只把摘要返回给父 Agent。"""
    print(f"\n\033[35m[Subagent spawned]\033[0m")

    # 关键点：这里没有复用父 Agent 的 messages，而是只把任务描述作为子 Agent 的第一条用户消息。
    # 这样子 Agent 看不到父 Agent 的完整历史，实现上下文隔离。
    messages = [{"role": "user", "content": description}]

    # 安全上限：最多 30 轮，避免子 Agent 因为反复工具调用而无限循环。
    for _ in range(30):
        response = client.messages.create(
            model=MODEL, system=SUB_SYSTEM,
            messages=messages, tools=SUB_TOOLS, max_tokens=8000,
        )
        # assistant 文本块：Anthropic 模型返回的 assistant 消息里，类型为 text 的内容块。
        messages.append({"role": "assistant", "content": response.content})

        # 子 Agent 不再请求工具时，说明它已经给出最终文本，可以退出子循环。
        if response.stop_reason != "tool_use":
            break

        results = []
        for block in response.content:
            if block.type == "tool_use":
                # 子 Agent 也会走同一套 PreToolUse hook，因此危险命令仍会被权限钩子拦截。
                blocked = trigger_hooks("PreToolUse", block)
                if blocked:
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": str(blocked)})
                    continue

                # 只能从 SUB_HANDLERS 中取工具
                handler = SUB_HANDLERS.get(block.name)
                # 即使模型想调用 task，也找不到对应工具。
                output = handler(**block.input) if handler else f"Unknown: {block.name}"
                trigger_hooks("PostToolUse", block, output)

                # 打印一小段子 Agent 工具输出，方便观察它在后台做了什么，但不刷屏。
                print(f"  \033[90m[sub] {block.name}: {str(output)[:100]}\033[0m")
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": output})

        # 工具结果回传给子 Agent，让它继续推理或生成最终摘要。
        messages.append({"role": "user", "content": results})

    # 如果 30 轮上限刚好卡在 tool_use 后，最后一条可能是 tool_result，不是最终文本。
    # 因此先尝试读最后一条；读不到再向前找最近的 assistant 文本。
    result = extract_text(messages[-1]["content"])
    if not result:
        for msg in reversed(messages):
            if msg["role"] == "assistant":
                result = extract_text(msg["content"]) # 避免因为最后一条是 tool_result 而返回空。
                if result:
                    break
        if not result:
            result = "Subagent stopped after 30 turns without final answer."
    print(f"\033[35m[Subagent done]\033[0m")

    # 只返回摘要给父 Agent；子 Agent 的完整 messages 历史会随函数结束而丢弃。
    return result


# 把 task 工具追加到父 Agent 的工具列表中。
# 注意：只有父 Agent 的 TOOLS 有 task；SUB_TOOLS 没有 task。
TOOLS.append({
    "name": "task",
    "description": "Launch a subagent to handle a complex subtask. Returns only the final conclusion.",
    "input_schema": {"type": "object", "properties": {"description": {"type": "string"}}, "required": ["description"]},
})
TOOL_HANDLERS["task"] = spawn_subagent # 定义task工具是创建子agent


# ═══════════════════════════════════════════════════════════
#  来自 s04（未改变）：Hook 系统
# ═══════════════════════════════════════════════════════════

# Hook 用于在固定生命周期点插入横切逻辑，比如权限检查、日志、统计。
HOOKS = {"UserPromptSubmit": [], "PreToolUse": [], "PostToolUse": [], "Stop": []}


def register_hook(event: str, callback):
    """注册一个 hook 回调。"""
    HOOKS[event].append(callback)


def trigger_hooks(event: str, *args):
    """按顺序触发 hook；第一个非 None 返回值会中断后续 hook。"""
    for callback in HOOKS[event]:
        result = callback(*args)
        if result is not None:
            return result
    return None


DENY_LIST = ["rm -rf /", "sudo", "shutdown", "reboot", "mkfs", "dd if="]


def permission_hook(block):
    """PreToolUse：检查 bash 命令是否命中危险命令黑名单。"""
    if block.name == "bash":
        for p in DENY_LIST:
            if p in block.input.get("command", ""):
                print(f"\n\033[31m⛔ Blocked: '{p}'\033[0m")
                return "Permission denied"
    return None


def log_hook(block):
    """PreToolUse：打印工具调用名称，便于观察父/子 Agent 的工具行为。"""
    print(f"\033[90m[HOOK] {block.name}\033[0m")
    return None


def context_inject_hook(query: str):
    """UserPromptSubmit：用户提交输入时，打印当前工作目录。"""
    print(f"\033[90m[HOOK] UserPromptSubmit: working in {WORKDIR}\033[0m")
    return None


def summary_hook(messages: list):
    """Stop：父 Agent 停止时统计本会话中 tool_result 的数量。"""
    tool_count = sum(1 for m in messages
                     for b in (m.get("content") if isinstance(m.get("content"), list) else [])
                     if isinstance(b, dict) and b.get("type") == "tool_result")
    print(f"\033[90m[HOOK] Stop: session used {tool_count} tool calls\033[0m")
    return None


register_hook("UserPromptSubmit", context_inject_hook)
register_hook("PreToolUse", permission_hook)
register_hook("PreToolUse", log_hook)
register_hook("Stop", summary_hook)


# ═══════════════════════════════════════════════════════════
#  agent_loop —— s05 主循环 + todo 提醒 + task 自动分发
# ═══════════════════════════════════════════════════════════

# 记录父 Agent 距离上一次 todo_write 经过了多少轮工具调用。
rounds_since_todo = 0


def agent_loop(messages: list):
    """父 Agent 主循环：请求模型、执行工具、回传结果，直到模型生成最终文本。"""
    global rounds_since_todo
    while True:
        # 从 s05 继承的提醒机制：连续 3 轮工具调用都没更新 todo，就提醒模型更新计划。
        if rounds_since_todo >= 3 and messages:
            messages.append({"role": "user",
                             "content": "<reminder>Update your todos.</reminder>"})
            rounds_since_todo = 0

        # 父 Agent 使用完整 TOOLS，其中包含 s06 追加的 task 工具。
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=TOOLS, max_tokens=8000,
        )
        messages.append({"role": "assistant", "content": response.content})

        # 没有 tool_use 表示模型给出了最终回答；触发 Stop hook 后结束本轮。
        if response.stop_reason != "tool_use":
            force = trigger_hooks("Stop", messages)
            if force:
                messages.append({"role": "user", "content": force})
                continue
            return

        rounds_since_todo += 1
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue

            # 父 Agent 的所有工具调用都先经过 PreToolUse hook。
            blocked = trigger_hooks("PreToolUse", block)
            if blocked:
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": str(blocked)})
                continue

            # task 和普通工具没有特殊分支：都通过 TOOL_HANDLERS 自动分发。
            # 当 block.name == "task" 时，这里实际调用的是 spawn_subagent(description=...)。
            handler = TOOL_HANDLERS.get(block.name)
            output = handler(**block.input) if handler else f"Unknown: {block.name}"

            trigger_hooks("PostToolUse", block, output)

            # 只有父 Agent 调用 todo_write 时重置提醒计数。
            if block.name == "todo_write":
                rounds_since_todo = 0

            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": output})

        # 把工具结果作为 user 消息回传给父 Agent，进入下一轮模型推理。
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print("s06: Subagent — spawn sub-agents with fresh context, summary only")
    print("Type a question, press Enter. Type q to quit.\n")

    # history 保存父 Agent 的完整会话历史；子 Agent 历史不会放进这里，只返回摘要。
    history = []
    while True:
        try:
            query = input("\033[36ms06 >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", ""):
            break
        trigger_hooks("UserPromptSubmit", query)
        history.append({"role": "user", "content": query})
        agent_loop(history)

        # 只打印最终 assistant 文本块，跳过可能存在的工具调用块。
        for block in history[-1]["content"]:
            if getattr(block, "type", None) == "text":
                print(block.text)
        print()
