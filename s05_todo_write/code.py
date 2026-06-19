#!/usr/bin/env python3
"""
s05: TodoWrite —— 在 s04 hooks 的基础上添加一个规划工具。

  +---------+      +-------+      +------------------+
  |  User   | ---> |  LLM  | ---> | TOOL_HANDLERS    |
  | prompt  |      |       |      |  bash            |
  +---------+      +---+---+      |  read_file       |
                        ^         |  write_file      |
                        | result  |  edit_file       |
                        +---------+  glob            |
                                      todo_write ← NEW
                                   +------------------+
                                        |
                         内存中的 current_todos
                                        |
                        if rounds_since_todo >= 3:
                          inject <reminder>

相较于 s04 的变化：
  + 新增 todo_write 工具 + run_todo_write() 实现
  + 催促提醒机制（连续 3 轮没有更新 todo 后注入提醒）
  + SYSTEM prompt 包含“先规划再执行”的指导
  + agent_loop 中新增 rounds_since_todo 计数器
  循环逻辑保持不变：新工具会通过 TOOL_HANDLERS 自动分发。

运行：python s05_todo_write/code.py
依赖：pip install anthropic python-dotenv，并在 .env 中配置 ANTHROPIC_API_KEY
"""

import ast, json, os, subprocess
from pathlib import Path

# ==========
# readline 只影响命令行输入体验：关闭部分终端特殊字符绑定，避免交互时按键被本地终端抢占。
try:
    import readline
    readline.parse_and_bind('set bind-tty-special-chars off')
except ImportError:
    # Windows 或极简 Python 环境可能没有 readline；缺失时不影响 Agent 主流程。
    pass
# ==========

from anthropic import Anthropic
from dotenv import load_dotenv

# 读取 .env 中的 ANTHROPIC_API_KEY、MODEL_ID、ANTHROPIC_BASE_URL 等配置。
# override=True 允许 .env 覆盖当前 shell 环境变量，便于课程示例稳定复现。
load_dotenv(override=True)

# 使用自定义 Anthropic 兼容网关时，避免旧的 ANTHROPIC_AUTH_TOKEN 干扰 SDK 鉴权。
if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

# WORKDIR 是工具允许操作的工作区根目录。后续文件读写都会被限制在这个目录内。
WORKDIR = Path.cwd()
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]

# 当前任务清单只保存在进程内存里；程序退出后不会持久化。
CURRENT_TODOS: list[dict] = []

# s05 变化：系统提示词要求模型在多步骤任务开始前先调用 todo_write 规划步骤，执行中持续更新状态。
SYSTEM = (
    f"You are a coding agent at {WORKDIR}. "
    "Before starting any multi-step task, use todo_write to plan your steps. " # 告诉了模型在执行多步动作的时候要执行todo_write
    "Update status as you go."
)


# ═══════════════════════════════════════════════════════════
#  来自 s02-s04（未改变）：工具实现
# ═══════════════════════════════════════════════════════════


def safe_path(p: str) -> Path:
    """把模型传入的相对路径解析成工作区内的绝对路径，并阻止越权访问。"""
    path = (WORKDIR / p).resolve()

    # is_relative_to 是关键安全检查：禁止 ../、绝对路径等逃出 WORKDIR 的访问方式。
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path


def run_bash(command: str) -> str:
    """执行 shell 命令，并把 stdout/stderr 合并后返回给模型。"""
    try:
        r = subprocess.run(command, shell=True, cwd=WORKDIR,
                           capture_output=True, text=True, timeout=120)
        out = (r.stdout + r.stderr).strip()

        # 工具结果最终会进入下一轮上下文；截断超长输出可以避免上下文被日志刷爆。
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"


def run_read(path: str, limit: int | None = None) -> str:
    """读取工作区内文件；可用 limit 只返回前 N 行。"""
    try:
        lines = safe_path(path).read_text().splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)
    except Exception as e:
        # 教学版工具把异常转成字符串返回，方便模型在下一轮自行修正调用参数。
        return f"Error: {e}"


def run_write(path: str, content: str) -> str:
    """写入文件；父目录不存在时自动创建。"""
    try:
        file_path = safe_path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"


def run_edit(path: str, old_text: str, new_text: str) -> str:
    """在文件中只替换第一次出现的精确文本。"""
    try:
        file_path = safe_path(path)
        text = file_path.read_text()
        if old_text not in text:
            return f"Error: text not found in {path}"

        # 只替换 1 次，避免同一片段在文件中出现多次时被误改。
        file_path.write_text(text.replace(old_text, new_text, 1))
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"


def run_glob(pattern: str) -> str:
    """按 glob 表达式搜索工作区内文件。"""
    import glob as g
    try:
        results = []
        for match in g.glob(pattern, root_dir=WORKDIR):
            # glob 结果也要再次做路径边界检查，保持所有文件工具的安全模型一致。
            if (WORKDIR / match).resolve().is_relative_to(WORKDIR):
                results.append(match)
        return "\n".join(results) if results else "(no matches)"
    except Exception as e:
        return f"Error: {e}"


# ═══════════════════════════════════════════════════════════
#  s05 新增：todo_write 工具 —— 只负责规划，不直接执行任务
# 实现了一个给用户可视化看到的todo任务执行清单，每一个规划的任务完成后，会自动更新清单。
# ═══════════════════════════════════════════════════════════


def _normalize_todos(todos):
    """把模型传入的 todos 规范化为 list[dict]，并校验必要字段。"""
    if isinstance(todos, str):
        # Anthropic 工具调用通常会按 schema 给出数组；这里额外兼容字符串，方便手写测试。
        try:
            todos = json.loads(todos)
        except json.JSONDecodeError:
            try:
                # ast.literal_eval 支持 Python 字面量格式，比如 "[{'content': 'x', ...}]"。
                todos = ast.literal_eval(todos)
            except (SyntaxError, ValueError):
                return None, "Error: todos must be a list or JSON array string"

    if not isinstance(todos, list):
        return None, "Error: todos must be a list"

    # 逐个检查任务项，确保每个 todo 都符合工具约定的数据结构。
    for i, t in enumerate(todos):
        # 每个任务必须是对象/dict，不能是字符串、数字或其他类型。
        if not isinstance(t, dict):
            return None, f"Error: todos[{i}] must be an object"

        # 每个任务都必须包含任务内容 content 和任务状态 status 两个核心字段。
        if "content" not in t or "status" not in t:
            return None, f"Error: todos[{i}] missing 'content' or 'status'"

        # status 只允许三种状态，避免模型传入任意字符串导致后续展示逻辑出错。
        if t["status"] not in ("pending", "in_progress", "completed"):
            return None, f"Error: todos[{i}] has invalid status '{t['status']}'"

    return todos, None


def run_todo_write(todos: list) -> str:
    """更新当前任务清单，并在终端打印一份带颜色的任务状态。"""
    global CURRENT_TODOS

    todos, error = _normalize_todos(todos)
    if error:
        return error

    # 教学示例采用“整体替换”的方式：每次 todo_write 都提交完整任务列表。
    CURRENT_TODOS = todos

    lines = ["\n\033[33m## Current Tasks\033[0m"]
    for t in CURRENT_TODOS:
        # ANSI 转义码只影响终端展示，不会改变返回给模型的语义。
        icon = {"pending": " ", "in_progress": "\033[36m▸\033[0m", "completed": "\033[32m✓\033[0m"}[t["status"]]
        lines.append(f"  [{icon}] {t['content']}")

    print("\n".join(lines))
    return f"Updated {len(CURRENT_TODOS)} tasks"


# 工具描述会直接传给模型。模型根据 name、description 和 input_schema 决定是否以及如何调用工具。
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
    # s05：新增工具。它只维护任务状态，不读写业务文件，也不执行 shell。
    {"name": "todo_write", "description": "Create and manage a task list for your current coding session.",
     "input_schema": {"type": "object", "properties": {"todos": {"type": "array", "items": {"type": "object", "properties": {"content": {"type": "string"}, "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}}, "required": ["content", "status"]}}}, "required": ["todos"]}},
]

# 工具名到 Python 函数的分发表。新增工具时，只要同时补充 TOOLS 和 TOOL_HANDLERS 即可被主循环自动调用。
TOOL_HANDLERS = {
    "bash": run_bash, "read_file": run_read, "write_file": run_write,
    "edit_file": run_edit, "glob": run_glob, "todo_write": run_todo_write,
}


# ═══════════════════════════════════════════════════════════
#  来自 s04（未改变）：Hook 系统
# ═══════════════════════════════════════════════════════════

# 每个事件维护一组回调。主循环在固定时机触发这些回调，从而把权限、日志、统计等横切逻辑解耦出来。
HOOKS = {"UserPromptSubmit": [], "PreToolUse": [], "PostToolUse": [], "Stop": []}


def register_hook(event: str, callback):
    """把 callback 注册到指定事件。"""
    HOOKS[event].append(callback)


def trigger_hooks(event: str, *args):
    """按注册顺序触发事件回调；第一个非 None 返回值会中断后续回调。"""
    for callback in HOOKS[event]:
        result = callback(*args)
        if result is not None:
            return result
    return None


# s04 hooks preserved
DENY_LIST = ["rm -rf /", "sudo", "shutdown", "reboot", "mkfs", "dd if="]


def permission_hook(block):
    """PreToolUse：在工具执行前检查危险命令。"""
    if block.name == "bash":
        for p in DENY_LIST:
            if p in block.input.get("command", ""):
                print(f"\n\033[31m⛔ Blocked: '{p}'\033[0m")
                return "Permission denied"
    return None


def log_hook(block):
    """PreToolUse：打印即将调用的工具名，方便观察 Agent 行为。"""
    print(f"\033[90m[HOOK] {block.name}\033[0m")
    return None


def context_inject_hook(query: str):
    """UserPromptSubmit：收到用户输入时打印当前工作目录。"""
    print(f"\033[90m[HOOK] UserPromptSubmit: working in {WORKDIR}\033[0m")
    return None


def summary_hook(messages: list):
    """Stop：模型结束本轮回答时，统计本会话累计工具结果数量。"""
    tool_count = sum(1 for m in messages
                     for b in (m.get("content") if isinstance(m.get("content"), list) else [])
                     if isinstance(b, dict) and b.get("type") == "tool_result")
    print(f"\033[90m[HOOK] Stop: session used {tool_count} tool calls\033[0m")
    return None


# 注册顺序会影响执行顺序：权限检查先于日志打印，可以让被拦截的危险命令不进入真实执行阶段。
register_hook("UserPromptSubmit", context_inject_hook)
register_hook("PreToolUse", permission_hook)
register_hook("PreToolUse", log_hook)
register_hook("Stop", summary_hook)


# ═══════════════════════════════════════════════════════════
#  agent_loop —— s04 主循环 + s05 催促提醒计数器
# ═══════════════════════════════════════════════════════════

# 记录距离上一次 todo_write 已经过了多少轮工具调用。
rounds_since_todo = 0


def agent_loop(messages: list):
    """驱动一次多轮工具调用：请求模型、执行工具、把工具结果送回模型，直到模型停止。"""
    global rounds_since_todo

    while True:
        # s05：催促提醒。如果模型连续 3 轮工具调用都没有更新 todo，就插入一条用户侧提醒。
        # 这条提醒会进入模型上下文，但不会直接执行任何工具。
        if rounds_since_todo >= 3 and messages:
            messages.append({"role": "user",
                             "content": "<reminder>Update your todos.</reminder>"})
            rounds_since_todo = 0

        # 向 Anthropic Messages API 发起请求，并把工具 schema 一起传给模型。
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=TOOLS, max_tokens=8000,
        )
        messages.append({"role": "assistant", "content": response.content})

        # stop_reason 不是 tool_use，说明模型已经给出最终文本，当前 agent_loop 可以结束。
        if response.stop_reason != "tool_use":
            force = trigger_hooks("Stop", messages)
            if force:
                # Stop hook 也可以强制追加一条用户消息，让模型继续回答。
                messages.append({"role": "user", "content": force})
                continue
            return

        # 只要模型进入工具调用轮，就先增加计数；如果本轮调用了 todo_write，后面会重置。
        rounds_since_todo += 1
        results = []

        for block in response.content:
            if block.type != "tool_use":
                continue

            # PreToolUse hook 可以返回字符串来拦截工具调用；拦截结果仍作为 tool_result 返回给模型。
            blocked = trigger_hooks("PreToolUse", block)
            if blocked:
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": str(blocked)})
                continue

            # 根据工具名找到对应 Python 函数，并用模型生成的 input 字段作为关键字参数调用。
            handler = TOOL_HANDLERS.get(block.name)
            output = handler(**block.input) if handler else f"Unknown: {block.name}"

            trigger_hooks("PostToolUse", block, output)

            # s05：模型只要主动维护了 todo，就认为规划状态已刷新，催促计数清零。
            if block.name == "todo_write":
                rounds_since_todo = 0

            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": output})

        # Anthropic 协议要求 tool_result 以 user 消息形式回传，供模型继续推理或生成最终回答。
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print("s05: TodoWrite — plan before execute, nag if you forget")
    print("Type a question, press Enter. Type q to quit.\n")

    # history 保存完整对话上下文；每次用户输入都会继续沿用同一个会话历史。
    history = []
    while True:
        try:
            query = input("\033[36ms05 >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break

        if query.strip().lower() in ("q", "exit", ""):
            break

        trigger_hooks("UserPromptSubmit", query)
        history.append({"role": "user", "content": query})
        agent_loop(history)

        # agent_loop 结束后，history 最后一条通常是 assistant 消息；这里只打印其中的文本块，跳过工具块。
        for block in history[-1]["content"]:
            if getattr(block, "type", None) == "text":
                print(block.text)
        print()
