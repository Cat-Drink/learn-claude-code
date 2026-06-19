#!/usr/bin/env python3
"""
s02: Tool Use — 在 s01 基础上新增 4 个工具 + 分发映射。

运行: python s02_tool_use/code.py
需要: pip install anthropic python-dotenv + .env 中配置 ANTHROPIC_API_KEY

本文件 = s01 的全部代码 + 以下新增:
  + run_read / run_write / run_edit / run_glob 四个工具实现
  + TOOL_HANDLERS 分发映射（替代 s01 中硬编码的 run_bash 调用）
  + safe_path 路径安全校验

循环本身（agent_loop）与 s01 完全一致。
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

# 将当前启动目录作为 Agent 的工作区，后续文件工具都限制在该目录内。
WORKDIR = Path.cwd()
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]

# System prompt 告诉模型它是一个代码 Agent，并鼓励它通过工具完成任务。
SYSTEM = f"You are a coding agent at {WORKDIR}. Use tools to solve tasks. Act, don't explain."
# 表达的是模型的行为，而不是它的能力。


# ═══════════════════════════════════════════════════════════
#  FROM s01 (unchanged)
# ═══════════════════════════════════════════════════════════

def run_bash(command: str) -> str:
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        r = subprocess.run(command, shell=True, cwd=WORKDIR,
                           capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}"


# ═══════════════════════════════════════════════════════════
#  NEW in s02: 4 个新工具
# ═══════════════════════════════════════════════════════════

def safe_path(p: str) -> Path:
    # 所有文件工具都会先调用这个函数，把模型传入的路径转换为安全的绝对路径。
    # WORKDIR / p 表示默认把相对路径放到当前工作区下；如果 p 是绝对路径，Path 会以绝对路径为准。
    # resolve() 会消除路径中的 ./、../ 和符号链接，得到真实路径，方便后面做边界判断。
    path = (WORKDIR / p).resolve()
    # 只允许访问 WORKDIR 内部的文件；如果真实路径不在工作区内，就拒绝本次操作。
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    # 返回校验通过后的绝对路径，供 read/write/edit 等工具继续使用。
    return path


def run_read(path: str, limit: int | None = None) -> str:
    try:
        # 先通过 safe_path 校验路径，确保只能读取工作区内的文件。
        # read_text() 读取整个文件内容，splitlines() 按行拆分，方便后面按 limit 截断。
        lines = safe_path(path).read_text().splitlines()
        # 如果调用方传了 limit，并且文件行数超过 limit，只返回前 limit 行。
        # 最后一行追加省略提示，告诉模型还有多少行没有返回，避免一次性塞入过多上下文。
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        # 工具结果必须是字符串，所以把行列表重新用换行符拼回文本。
        return "\n".join(lines)
    except Exception as e:
        # 文件不存在、路径越界、权限不足等异常都会被转成字符串返回给模型。
        return f"Error: {e}"


def run_write(path: str, content: str) -> str:
    # 执行创建并写入文件的动作
    try:
        file_path = safe_path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"


def run_edit(path: str, old_text: str, new_text: str) -> str:
    # 执行编辑文件的动作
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
    # glob通配符模式匹配文件路径
    try:
        # 收集所有匹配到的路径，最终以换行分隔的字符串返回给模型。
        results = []
        # root_dir=WORKDIR 表示从工作区开始匹配，并让 glob 返回相对于 WORKDIR 的路径。
        for match in g.glob(pattern, root_dir=WORKDIR):
            # 虽然 root_dir 已经限制了搜索起点，但仍对每个结果做 resolve 校验，避免符号链接等路径逃逸。
            if (WORKDIR / match).resolve().is_relative_to(WORKDIR):
                results.append(match)
        # 有结果时返回一行一个路径；没有结果时返回明确提示，方便模型判断下一步。
        return "\n".join(results) if results else "(no matches)"
    except Exception as e:
        # pattern 非法或遍历过程中出错时，把异常转成工具结果返回。
        return f"Error: {e}"


# ═══════════════════════════════════════════════════════════
#  NEW in s02: 工具定义（s01 只有一个 bash，现在扩展到 5 个）
#  TOOLS本质上只是告诉模型：你有这些东西可以用，至于你怎么用，用在哪里则是看模型的需求
#  如果不提供工具，那么模型即使知道怎么做，也没办法执行。
#  就比如让你去敲钉子，但是没提供锤子和钉子，
#  那么作为模型只能告诉你“我不能敲钉子，如果你要敲钉子，可以这样这样做”。
# ═══════════════════════════════════════════════════════════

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

# ═══════════════════════════════════════════════════════════
#  NEW in s02: 工具分发映射（s01 是硬编码 run_bash，现在改为查表）
#  TOOL_HANDLERS 是一个字典，键是工具名，值是对应的本地函数。
#  当模型调用一个工具时，根据工具名从这个映射中查找对应的函数，再把模型输入的参数展开传入。
# ═══════════════════════════════════════════════════════════

TOOL_HANDLERS = {
    "bash": run_bash, "read_file": run_read, "write_file": run_write,
    "edit_file": run_edit, "glob": run_glob,
}


# ═══════════════════════════════════════════════════════════
#  agent_loop — 与 s01 结构完全一致，只改了工具执行那部分
#  s01: output = run_bash(block.input["command"])
#  s02: output = TOOL_HANDLERS[block.name](**block.input)
# ═══════════════════════════════════════════════════════════

def agent_loop(messages: list):
    while True:
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=TOOLS, max_tokens=8000,
        )
        # 保留模型原始 content，里面可能同时包含 text 和 tool_use block。
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            return

        results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"\033[33m> {block.name}\033[0m")
                # 根据模型请求的工具名查找本地函数，并把 input_schema 中的参数展开传入。
                handler = TOOL_HANDLERS.get(block.name)
                output = handler(**block.input) if handler else f"Unknown: {block.name}"
                print(str(output)[:200])
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})

        # Anthropic API 要求把 tool_result 作为下一轮 user 消息发回模型。
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print("s02: Tool Use — 在 s01 基础上加了 4 个工具")
    print("输入问题，回车发送。输入 q 退出。\n")

    history = []
    while True:
        try:
            query = input("\033[36ms02 >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", ""):
            break
        history.append({"role": "user", "content": query})
        agent_loop(history)
        for block in history[-1]["content"]:
            if getattr(block, "type", None) == "text":
                print(block.text)
        print()
