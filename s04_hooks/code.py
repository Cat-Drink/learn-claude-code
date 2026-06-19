#!/usr/bin/env python3
"""
s04：Hooks —— 把扩展逻辑从主循环中移出，挂到 hooks 上。

  用户输入问题
       │
       ▼
  ┌──────────────────┐
  │ UserPromptSubmit │ ── 在调用 LLM 前执行 trigger_hooks()
  └────────┬─────────┘
           ▼
  ┌────────────┐     ┌─────────────────────────────┐
  │  messages  │────▶│  LLM（stop_reason=tool_use?）│
  └────────────┘     │   否 ──▶ Stop hooks ──▶ 退出 │
                     │   是 ──▶ tool_use block ──┐ │
                     └────────────────────────────┘ │
                                                    ▼
                                          ┌──────────────────┐
                                          │ trigger_hooks()   │
                                          │  PreToolUse:      │
                                          │   permission_hook │
                                          │   log_hook        │
                                          └───────┬──────────┘
                                                  │（未被阻止）
                                          ┌───────▼──────────┐
                                          │ TOOL_HANDLERS[x]  │
                                          └───────┬──────────┘
                                                  │
                                          ┌───────▼──────────┐
                                          │ trigger_hooks()   │
                                          │  PostToolUse:     │
                                          │   large_output    │
                                          └───────┬──────────┘
                                                  │
                                          results ──▶ 回写到 messages

相比 s03 的变化：
  + HOOKS 注册表（事件 -> 回调函数列表）
  + register_hook() / trigger_hooks()
  + context_inject_hook（UserPromptSubmit）
  + permission_hook、log_hook（PreToolUse）
  + large_output_hook（PostToolUse）
  + summary_hook（Stop）
  - 从循环主体中移除 check_permission()
    （逻辑移入 permission_hook，并通过 PreToolUse 触发）

运行：python s04_hooks/code.py
依赖：pip install anthropic python-dotenv，并在 .env 中配置 ANTHROPIC_API_KEY
"""

import os, subprocess
from pathlib import Path

# ---
try:
    import readline
    readline.parse_and_bind('set bind-tty-special-chars off')
    readline.parse_and_bind('set input-meta on')
    readline.parse_and_bind('set output-meta on')
    readline.parse_and_bind('set convert-meta off')
except ImportError:
    pass
# ---

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv(override=True)
if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

WORKDIR = Path.cwd()
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]

SYSTEM = f"You are a coding agent at {WORKDIR}. Use tools to solve tasks. Act, don't explain."


# ═══════════════════════════════════════════════════════════
#  FROM s02-s03 (unchanged): Tool Implementations
# ═══════════════════════════════════════════════════════════

def safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path

def run_bash(command: str) -> str:
    try:
        r = subprocess.run(command, shell=True, cwd=WORKDIR,
                           capture_output=True, text=True, timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"

def run_read(path: str, limit: int | None = None) -> str:
    try:
        lines = safe_path(path).read_text().splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"

def run_write(path: str, content: str) -> str:
    try:
        file_path = safe_path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"

def run_edit(path: str, old_text: str, new_text: str) -> str:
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
    import glob as g
    try:
        results = []
        for match in g.glob(pattern, root_dir=WORKDIR):
            if (WORKDIR / match).resolve().is_relative_to(WORKDIR):
                results.append(match)
        return "\n".join(results) if results else "(no matches)"
    except Exception as e:
        return f"Error: {e}"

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
]

TOOL_HANDLERS = {
    "bash": run_bash, "read_file": run_read, "write_file": run_write,
    "edit_file": run_edit, "glob": run_glob,
}


# ═══════════════════════════════════════════════════════════
#  NEW in s04: Hook System (s03 permission logic now via hooks)
# ═══════════════════════════════════════════════════════════
# Hook 的目的：把“额外扩展逻辑”从 agent_loop 主流程里拆出去。
# 主循环只负责在关键时机触发事件；权限检查、日志、输出检查等能力都挂到 hook 上。
# 这样新增功能时不用反复修改主循环，只需要注册新的回调函数。

# 每个事件对应一个回调列表；同一个事件可以挂多个 hook，按注册顺序依次执行。
HOOKS = {"UserPromptSubmit": [], "PreToolUse": [], "PostToolUse": [], "Stop": []}

def register_hook(event: str, callback):
    """把一个回调函数注册到指定事件上。"""
    HOOKS[event].append(callback)

def trigger_hooks(event: str, *args):
    """触发某个事件上的所有 hook；任意 hook 返回非 None 时提前停止。"""
    for callback in HOOKS[event]:
        result = callback(*args)
        if result is not None:  # teaching shortcut: block this tool call
            return result
    return None


# s03 permission check logic, now wrapped as a hook
# DENY_LIST：硬性拒绝列表，命中后直接阻止，不再进入用户审批。
DENY_LIST = ["rm -rf /", "sudo", "shutdown", "reboot", "mkfs", "dd if="]
# DESTRUCTIVE：潜在危险片段，命中后需要用户确认是否继续执行。
DESTRUCTIVE = ["rm ", "> /etc/", "chmod 777"]

def permission_hook(block):
    """PreToolUse: s03 check_permission() logic moved here."""
    # 将用户许可迁移为一个hook，方便后续扩展。
    # 这个 hook 挂在 PreToolUse 事件上，因此会在每次工具真正执行前运行。
    if block.name == "bash":
        # 第一层：检查 bash 命令是否包含绝对禁止的片段。
        for pattern in DENY_LIST:
            if pattern in block.input.get("command", ""):
                print(f"\n\033[31m⛔ Blocked: '{pattern}'\033[0m")
                return "Permission denied by deny list"

        # 第二层：检查 bash 命令是否包含潜在危险片段，命中后询问用户。
        for kw in DESTRUCTIVE:
            if kw in block.input.get("command", ""):
                print(f"\n\033[33m⚠  Potentially destructive command\033[0m")
                print(f"   Tool: {block.name}({block.input})")
                choice = input("   Allow? [y/N] ").strip().lower()
                if choice not in ("y", "yes"):
                    return "Permission denied by user"

    # 第三层：写文件和编辑文件不能悄悄写到工作区之外。
    if block.name in ("write_file", "edit_file"):
        path = block.input.get("path", "")
        if not (WORKDIR / path).resolve().is_relative_to(WORKDIR):
            print(f"\n\033[33m⚠  Writing outside workspace\033[0m")
            print(f"   Tool: {block.name}({block.input})")
            choice = input("   Allow? [y/N] ").strip().lower()
            if choice not in ("y", "yes"):
                return "Permission denied by user"

    # 返回 None 表示没有拦截，后续 hook 和工具执行可以继续。
    return None

def log_hook(block):
    """PreToolUse: log every tool call."""
    # 记录工具名和前两个参数的简短预览，方便观察 agent 准备调用什么工具。
    args_preview = str(list(block.input.values())[:2])[:60]
    print(f"\033[90m[HOOK] {block.name}({args_preview})\033[0m")
    # 返回 None 表示只记录日志，不拦截工具执行。
    return None

def large_output_hook(block, output):
    """PostToolUse: warn on large output."""
    # 这个 hook 在工具执行后触发，用来发现异常大的输出，避免上下文被大量结果撑爆。
    if len(str(output)) > 100000:
        print(f"\033[33m[HOOK] ⚠ Large output from {block.name}: {len(str(output))} chars\033[0m")
    return None

# UserPromptSubmit hook: log user input before it reaches the LLM
def context_inject_hook(query: str):
    # 用户输入提交后、发送给 LLM 前触发；这里演示如何注入或记录当前工作区上下文。
    print(f"\033[90m[HOOK] UserPromptSubmit: working in {WORKDIR}\033[0m")
    return None

# Stop hook: print summary when loop is about to exit
def summary_hook(messages: list):
    # 从历史消息里统计 tool_result 数量，用来粗略观察本轮会话用了多少次工具。
    tool_count = sum(1 for m in messages
                     for b in (m.get("content") if isinstance(m.get("content"), list) else [])
                     if isinstance(b, dict) and b.get("type") == "tool_result")
    print(f"\033[90m[HOOK] Stop: session used {tool_count} tool calls\033[0m")
    return None

# 注册hook
register_hook("UserPromptSubmit", context_inject_hook)
register_hook("PreToolUse", permission_hook)
register_hook("PreToolUse", log_hook)
register_hook("PostToolUse", large_output_hook)
register_hook("Stop", summary_hook)


# ═══════════════════════════════════════════════════════════
#  agent_loop — same structure as s03, but no hard-coded check
#  s03: if not check_permission(block): ...
#  s04: if trigger_hooks("PreToolUse", block): ...
# ═══════════════════════════════════════════════════════════

def agent_loop(messages: list):
    while True:
        # 1. 把当前历史消息发给 LLM，同时把可用工具列表 TOOLS 一并传入。
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=TOOLS, max_tokens=8000,
        )
        # 2. 保存 LLM 的回复；回复里可能是普通文本，也可能包含 tool_use block。
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            # 3. 如果 LLM 没有继续请求工具，说明本轮 agent 循环准备结束。
            #    结束前触发 Stop hooks，可用于统计、总结或强制追加消息。
            force = trigger_hooks("Stop", messages)
            if force:
                # 如果 Stop hook 返回内容，就把它当作新的用户消息继续喂回 LLM。
                messages.append({"role": "user", "content": force})
                continue
            return

        # 4. LLM 请求工具时，把每个工具执行结果收集到 results。
        results = []
        for block in response.content:
            # response.content 中可能混有文本块；这里只处理 tool_use 块。
            if block.type != "tool_use":
                continue

            # 5. 工具执行前触发 PreToolUse hooks。
            #    s04 用 hook 替代了 s03 中写死的 check_permission()。
            blocked = trigger_hooks("PreToolUse", block)
            if blocked:
                # hook 返回非 None 表示要阻止当前工具调用。
                # 这里把阻止原因包装成 tool_result 返回给 LLM，让模型知道工具没有执行。
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": str(blocked)})
                continue

            # 6. 找到工具名对应的 Python 函数并执行。
            handler = TOOL_HANDLERS.get(block.name)
            output = handler(**block.input) if handler else f"Unknown: {block.name}"

            # 7. 工具执行后触发 PostToolUse hooks，可用于检查输出、审计或清理。
            trigger_hooks("PostToolUse", block, output)  # s04: post hook

            # 8. 把真实工具输出包装成 Anthropic API 要求的 tool_result 格式。
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})

        # 9. 把所有工具结果作为一条 user 消息追加回历史，供下一轮 LLM 继续推理。
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print("s04: Hooks — extension logic on hooks, loop stays clean")
    print("Type a question, press Enter. Type q to quit.\n")

    history = []
    while True:
        try:
            query = input("\033[36ms04 >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", ""):
            break
        trigger_hooks("UserPromptSubmit", query)
        history.append({"role": "user", "content": query})
        agent_loop(history)
        for block in history[-1]["content"]:
            if getattr(block, "type", None) == "text":
                print(block.text)
        print()
