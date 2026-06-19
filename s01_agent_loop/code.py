#!/usr/bin/env python3
"""
s01_agent_loop.py - The Agent Loop

AI 编程 agent 的核心秘密可以浓缩为一个模式：

    while stop_reason == "tool_use":
        response = LLM(messages, tools)
        execute tools
        append results

    +----------+      +-------+      +---------+
    |   User   | ---> |  LLM  | ---> |  Tool   |
    |  prompt  |      |       |      | execute |
    +----------+      +---+---+      +----+----+
                          ^               |
                          |   tool_result |
                          +---------------+
                          （循环继续）

这就是核心循环：把工具执行结果再喂回给模型，
直到模型决定停止。生产级 agent 会在此基础上叠加
策略、钩子和生命周期控制。

使用方法：
    pip install anthropic python-dotenv
    ANTHROPIC_API_KEY=... python s01_agent_loop/code.py
"""

import os
import subprocess

try:
    import readline
    # macOS 的 libedit 在处理中文输入时有退格问题，这四行修复它
    readline.parse_and_bind('set bind-tty-special-chars off')
    readline.parse_and_bind('set input-meta on')
    readline.parse_and_bind('set output-meta on')
    readline.parse_and_bind('set convert-meta off')
except ImportError:
    pass

from anthropic import Anthropic
from dotenv import load_dotenv

# 读取 .env 中的环境变量；override=True 表示 .env 会覆盖当前 shell 中同名变量。
load_dotenv(override=True)

# 如果使用自定义 Anthropic 兼容网关，避免 SDK 同时携带 ANTHROPIC_AUTH_TOKEN 造成认证冲突。
if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

# 创建 Anthropic 客户端。base_url 为空时使用官方默认地址。
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
# 模型 ID 从环境变量读取，方便切换不同模型而不用改代码。
MODEL = os.environ["MODEL_ID"]

# system prompt 决定 agent 的身份和行为边界；这里告诉模型当前工作目录，并要求它用 bash 完成任务。
SYSTEM = f"You are a coding agent at {os.getcwd()}. Use bash to solve tasks. Act, don't explain."

# ── Tool definition: just bash ────────────────────────────
TOOLS = [{
    "name": "bash",
    "description": "Run a shell command.",
    "input_schema": {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
}]


# ── Tool execution ────────────────────────────────────────
def run_bash(command: str) -> str:
    # 最小安全防护：拦截一些明显危险的命令。
    # 这只是教学示例，真实 agent 需要更严格的沙箱和权限控制。
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous): 
        # 如果命令是危险的（在危险命令列表中包含任意一个）则拦截下来
        return "Error: Dangerous command blocked"
    try:
        # shell=True 让命令像在终端中一样执行；cwd 固定为当前项目目录。
        # capture_output=True 会收集 stdout/stderr，便于再喂回给模型。
        r = subprocess.run(command, shell=True, cwd=os.getcwd(),
                           capture_output=True, text=True, timeout=120)
        out = (r.stdout + r.stderr).strip()
        # 限制返回长度，避免工具输出过大导致下一轮 LLM 请求超限，对应真实环境就是token的上下文长度约束
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}"


# ── The core pattern: a while loop that calls tools until the model stops ──
def agent_loop(messages: list):
    while True:
        # 创建 LLM 请求，包含当前上下文和工具定义
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=TOOLS, max_tokens=8000,
        )
        # TOOLS告诉了模型：你可以用什么

        # Append assistant turn
        # 将上轮的模型对话加入历史记录
        messages.append({"role": "assistant", "content": response.content})

        # If the model didn't call a tool, we're done
        if response.stop_reason != "tool_use": # tool_use是模型发回给code.py的消息块类型，表示模型调用了工具
            return

        # Execute each tool call, collect results
        results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"\033[33m$ {block.input['command']}\033[0m")
                output = run_bash(block.input["command"])
                print(output[:200])
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": output,
                })

        # Feed tool results back, loop continues
        messages.append({"role": "user", "content": results})


# ── Entry point ──────────────────────────────────────────
if __name__ == "__main__":
    print("s01: Agent Loop")
    print("输入问题，回车发送。输入 q 退出。\n")

    # history 保存整个会话上下文，所以 agent 能记住前面的问题和工具结果。
    history = []
    while True:
        try:
            query = input("\033[36ms01 >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", ""):
            break

        # 用户输入先进入历史，然后交给 agent_loop。
        history.append({"role": "user", "content": query})
        agent_loop(history)

        # agent_loop 返回时，最后一条通常是 assistant 的最终文本回复。
        response_content = history[-1]["content"]
        if isinstance(response_content, list):
            for block in response_content:
                if getattr(block, "type", None) == "text":
                    print(block.text)
        print()
