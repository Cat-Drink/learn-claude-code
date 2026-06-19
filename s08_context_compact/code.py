#!/usr/bin/env python3
"""
s08_context_compact.py - 上下文压缩

在每次调用 LLM 之前插入四层上下文压缩流水线：

    L1：snip_compact       —— 当消息数量 > 50 时，裁剪中间消息
    L2：micro_compact      —— 用占位符替换较早的 tool_result
    L3：tool_result_budget —— 将过大的工具结果持久化到磁盘
    L4：compact_history    —— 让 LLM 生成完整摘要（额外 1 次 API 调用）

    应急机制：reactive_compact —— 当 API 仍然返回 prompt_too_long 时触发

    ┌─────────────────────────────────────────────────────────────┐
    │  messages[]                                                 │
    │    ↓                                                        │
    │  L3 budget ─→ L1 snip ─→ L2 micro ─→ [token > threshold?]  │
    │                                      ├─ No  → LLM          │
    │                                      └─ Yes → L4 summary   │
    │                                              ↓              │
    │                                          LLM 调用           │
    │                                    [prompt_too_long？]       │
    │                                      └─ 是  → 应急压缩      │
    └─────────────────────────────────────────────────────────────┘

核心原则：先用低成本压缩，最后才使用高成本压缩。
执行顺序与 CC 源码一致：budget → snip → micro → auto。

基于 s07（技能加载）继续构建。用法：

    python s08_context_compact/code.py
    依赖：pip install anthropic python-dotenv + .env 中配置 ANTHROPIC_API_KEY
"""

import ast, json, os, subprocess, time
from pathlib import Path

try:
    import readline
    readline.parse_and_bind('set bind-tty-special-chars off')
except ImportError:
    pass

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv(override=True)
if os.getenv("ANTHROPIC_BASE_URL"): os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

WORKDIR = Path.cwd()
SKILLS_DIR = WORKDIR / "skills"
TRANSCRIPT_DIR = WORKDIR / ".transcripts"
TOOL_RESULTS_DIR = WORKDIR / ".task_outputs" / "tool-results"
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]
CURRENT_TODOS: list[dict] = []

# 继承自 s07：启动时扫描 skills/ 目录，构建技能目录和按需加载能力。
def _parse_frontmatter(text: str) -> tuple[dict, str]:
    # SKILL.md 可以用 YAML frontmatter 声明 name/description；没有 frontmatter 时直接返回空元数据。
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta = {}
    # 这里用极简解析器，只处理 key: value，避免额外依赖 pyyaml。
    for line in parts[1].strip().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, parts[2].strip()

# 技能注册表缓存完整 SKILL.md；load_skill() 只查这里，避免根据用户输入直接拼路径。
SKILL_REGISTRY: dict[str, dict] = {}

def _scan_skills():
    # 没有 skills/ 时说明当前项目没有可加载技能，直接跳过。
    if not SKILLS_DIR.exists():
        return
    for d in sorted(SKILLS_DIR.iterdir()):
        if not d.is_dir():
            continue
        manifest = d / "SKILL.md"
        if manifest.exists():
            raw = manifest.read_text()
            meta, body = _parse_frontmatter(raw)
            name = meta.get("name", d.name)
            desc = meta.get("description", raw.split("\n")[0].lstrip("#").strip())
            SKILL_REGISTRY[name] = {"name": name, "description": desc, "content": raw}

_scan_skills()

def list_skills() -> str:
    if not SKILL_REGISTRY:
        return "(no skills found)"
    return "\n".join(f"- **{s['name']}**: {s['description']}" for s in SKILL_REGISTRY.values())

def load_skill(name: str) -> str:
    skill = SKILL_REGISTRY.get(name)
    if not skill:
        return f"Skill not found: {name}"
    return skill["content"]

# SYSTEM 只注入技能名称和描述，完整技能内容由 load_skill() 按需加载。
def build_system() -> str:
    catalog = list_skills()
    return (
        f"You are a coding agent at {WORKDIR}. "
        f"Skills available:\n{catalog}\n"
        "Use load_skill to get full details when needed."
    )

SYSTEM = build_system()

# s08: subagent gets its own system prompt — no compact, no skill loading
SUB_SYSTEM = (
    f"You are a coding agent at {WORKDIR}. "
    "Complete the task you were given, then return a concise summary. "
    "Do not delegate further."
)


# ═══════════════════════════════════════════════════════════
#  FROM s02-s07 (unchanged): Basic Tools
# ═══════════════════════════════════════════════════════════

def safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR): raise ValueError(f"Path escapes workspace: {p}")
    return path

def run_bash(command: str) -> str:
    try:
        r = subprocess.run(command, shell=True, cwd=WORKDIR, capture_output=True, text=True, timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired: return "Error: Timeout (120s)"

def run_read(path: str, limit: int | None = None) -> str:
    try:
        lines = safe_path(path).read_text().splitlines()
        if limit and limit < len(lines): lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)
    except Exception as e: return f"Error: {e}"

def run_write(path: str, content: str) -> str:
    try:
        file_path = safe_path(path); file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content); return f"Wrote {len(content)} bytes to {path}"
    except Exception as e: return f"Error: {e}"

def run_edit(path: str, old_text: str, new_text: str) -> str:
    try:
        file_path = safe_path(path)
        text = file_path.read_text()
        if old_text not in text: return f"Error: text not found in {path}"
        file_path.write_text(text.replace(old_text, new_text, 1))
        return f"Edited {path}"
    except Exception as e: return f"Error: {e}"

def run_glob(pattern: str) -> str:
    import glob as g
    try:
        results = []
        for match in g.glob(pattern, root_dir=WORKDIR):
            if (WORKDIR / match).resolve().is_relative_to(WORKDIR):
                results.append(match)
        return "\n".join(results) if results else "(no matches)"
    except Exception as e: return f"Error: {e}"

def _normalize_todos(todos):
    # 模型有时会把数组参数作为字符串传入，这里兼容 JSON 字符串和 Python 字面量。
    if isinstance(todos, str):
        try:
            todos = json.loads(todos)
        except json.JSONDecodeError:
            try:
                todos = ast.literal_eval(todos)
            except (SyntaxError, ValueError):
                return None, "Error: todos must be a list or JSON array string"
    if not isinstance(todos, list):
        return None, "Error: todos must be a list"
    for i, t in enumerate(todos):
        if not isinstance(t, dict):
            return None, f"Error: todos[{i}] must be an object"
        if "content" not in t or "status" not in t:
            return None, f"Error: todos[{i}] missing 'content' or 'status'"
        if t["status"] not in ("pending", "in_progress", "completed"):
            return None, f"Error: todos[{i}] has invalid status '{t['status']}'"
    return todos, None

def run_todo_write(todos: list) -> str:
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

def extract_text(content) -> str:
    if not isinstance(content, list): return str(content)
    return "\n".join(getattr(b, "text", "") for b in content if getattr(b, "type", None) == "text")


# ═══════════════════════════════════════════════════════════
#  FROM s06-s07 (unchanged): Subagent
# ═══════════════════════════════════════════════════════════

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
SUB_HANDLERS = {"bash": run_bash, "read_file": run_read, "write_file": run_write,
                "edit_file": run_edit, "glob": run_glob}

def spawn_subagent(task: str) -> str:
    # 子代理拥有独立 messages 循环，主代理只拿它的最终摘要。
    print(f"\n\033[35m[Subagent spawned]\033[0m")
    messages = [{"role": "user", "content": task}]
    # 最多 30 轮，避免子代理无限工具调用。
    for _ in range(30):
        response = client.messages.create(model=MODEL, system=SUB_SYSTEM,
            messages=messages, tools=SUB_TOOLS, max_tokens=8000)
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "tool_use":
            break
        results = []
        for block in response.content:
            if block.type == "tool_use":
                blocked = trigger_hooks("PreToolUse", block)
                if blocked:
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": str(blocked)})
                    continue
                handler = SUB_HANDLERS.get(block.name)
                output = handler(**block.input) if handler else f"Unknown: {block.name}"
                trigger_hooks("PostToolUse", block, output)
                print(f"  \033[90m[sub] {block.name}: {str(output)[:100]}\033[0m")
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
        messages.append({"role": "user", "content": results})
    result = extract_text(messages[-1]["content"])
    if not result:
        for msg in reversed(messages):
            if msg["role"] == "assistant":
                result = extract_text(msg["content"])
                if result:
                    break
        if not result:
            result = "Subagent stopped after 30 turns without final answer."
    print(f"\033[35m[Subagent done]\033[0m")
    return result


# ═══════════════════════════════════════════════════════════
#  s08 新增：四层上下文压缩流水线
# ═══════════════════════════════════════════════════════════

# 这里用字符串长度近似 token 数，足够演示压缩触发机制。
CONTEXT_LIMIT = 50000
# micro_compact 会保留最近几个 tool_result，避免压掉刚刚还可能用到的信息。
KEEP_RECENT = 3
# 单个工具结果超过该阈值时，优先落盘，只把路径和预览留在上下文里。
PERSIST_THRESHOLD = 30000

# 简化版 token 估算：真实 token 计算较复杂，这里用字符串长度近似判断是否需要压缩。
def estimate_size(msgs): return len(str(msgs))

# 获取 API请求返回结果的 content block 的实际类型，统一处理 dict 和 object。
def _block_type(block):
    # content block 可能是 dict，也可能是 Anthropic SDK 返回的对象；统一读取 type。
    return block.get("type") if isinstance(block, dict) else getattr(block, "type", None)


def _message_has_tool_use(msg):
    if msg.get("role") != "assistant":
        return False
    content = msg.get("content")
    if not isinstance(content, list):
        return False
    return any(_block_type(block) == "tool_use" for block in content)


def _is_tool_result_message(msg):
    # 判断一条 user 消息是否是工具结果回传消息。
    if msg.get("role") != "user":
        return False
    content = msg.get("content")
    if not isinstance(content, list):
        return False
    return any(isinstance(block, dict) and block.get("type") == "tool_result"
               for block in content)


# L1: snipCompact —— 消息太多时裁剪中间历史，保留开头少量上下文和最近对话。
def snip_compact(messages, max_messages=50):
    # 消息数量没超过阈值时不做任何处理，保持原始历史完整。
    if len(messages) <= max_messages: return messages
    # 保留最早 3 条通常是为了保留初始目标/约束；剩余名额给最近上下文。
    keep_head, keep_tail = 3, max_messages - 3
    # head_end 和 tail_start 中间的区域就是准备被替换成占位符的历史。
    head_end, tail_start = keep_head, len(messages) - keep_tail
    # 裁剪边界不能切断 tool_use → tool_result 这一对协议消息，否则 API 可能报错。
    if head_end > 0 and _message_has_tool_use(messages[head_end - 1]):
        while head_end < len(messages) and _is_tool_result_message(messages[head_end]):
            head_end += 1
    if (tail_start > 0 and tail_start < len(messages)
            and _is_tool_result_message(messages[tail_start])
            and _message_has_tool_use(messages[tail_start - 1])):
        tail_start -= 1
    if head_end >= tail_start:
        return messages
    snipped = tail_start - head_end
    return messages[:head_end] + [{"role": "user", "content": f"[snipped {snipped} messages]"}] + messages[tail_start:]


# L2: microCompact —— 把较早的工具结果替换成短占位符，保留最近结果。
# 从整个对话历史 messages 里找出所有工具结果 tool_result ，
# 并记录它们的位置和内容，供后面的 micro_compact() 压缩使用。
def collect_tool_results(messages):
    blocks = []
    for mi, msg in enumerate(messages):
        if msg.get("role") != "user" or not isinstance(msg.get("content"), list): continue
        for bi, block in enumerate(msg["content"]):
            if isinstance(block, dict) and block.get("type") == "tool_result":
                blocks.append((mi, bi, block))
    return blocks

# micro_compact() 执行后，早期的工具结果内容会被原地替换成一个短占位符，原来的详细内容会从 messages 里丢掉
def micro_compact(messages):
    tool_results = collect_tool_results(messages)
    # 工具结果数量还不多时，不需要微压缩。
    if len(tool_results) <= KEEP_RECENT: return messages
    # 只压缩较早的结果，最近 KEEP_RECENT 个结果保持原样，方便模型继续使用刚获得的信息。
    for _, _, block in tool_results[:-KEEP_RECENT]:
        if len(block.get("content", "")) > 120:
            block["content"] = "[Earlier tool result compacted. Re-run if needed.]"
    return messages


# L3: toolResultBudget —— 控制单轮工具结果总大小，超大结果写入磁盘。
# 这层不是直接删除工具结果，而是把“完整大输出”移到磁盘，messages 中只保留路径和预览。
# 目的：降低传给 LLM 的上下文体积，同时保留日后追溯完整输出的能力。
def persist_large_output(tool_use_id, output):
    # 没超过单结果阈值时，说明单条输出还不算特别大，直接留在上下文中。
    if len(output) <= PERSIST_THRESHOLD: return output

    # 创建专门保存大工具输出的目录：.task_outputs/tool-results/。
    TOOL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # 用 tool_use_id 命名文件，方便从 tool_result 反查到对应的原始工具调用。
    path = TOOL_RESULTS_DIR / f"{tool_use_id}.txt"
    # 如果文件已经存在，不重复写入，避免同一个工具结果被多次覆盖。
    if not path.exists(): path.write_text(output)

    # 上下文中只保留文件路径和前 2000 字预览，既可追溯又不撑爆 prompt。
    # 模型还能看到“这个结果被持久化了、完整内容在哪里、开头大概是什么”。
    return f"<persisted-output>\nFull output: {path}\nPreview:\n{output[:2000]}\n</persisted-output>"

def tool_result_budget(messages, max_bytes=200_000):
    # 只处理最新一条 user 消息，因为工具结果总是刚刚被 append 回 messages。
    # 这相当于控制“刚刚这一轮工具调用结果”的总体积，而不是扫描整个历史。
    last = messages[-1] if messages else None
    if not last or last.get("role") != "user" or not isinstance(last.get("content"), list): return messages

    # 从最新 user 消息中取出所有 tool_result block；同一轮可能有多个工具结果。
    blocks = [(i, b) for i, b in enumerate(last["content"]) if isinstance(b, dict) and b.get("type") == "tool_result"]
    # 统计这一轮工具结果在上下文中的总占用。
    total = sum(len(str(b.get("content", ""))) for _, b in blocks)
    # 如果总量还在预算内，就不做任何压缩。
    if total <= max_bytes: return messages

    # 优先处理最大的工具结果，尽快把总大小降到预算以内。
    # 这样通常只需要持久化少数几个超大输出。
    ranked = sorted(blocks, key=lambda p: len(str(p[1].get("content", ""))), reverse=True)
    for _, block in ranked:
        if total <= max_bytes: break
        content = str(block.get("content", ""))
        # 只把真正很大的单项结果落盘，小结果即使总和偏大也先保留。
        if len(content) <= PERSIST_THRESHOLD: continue
        tid = block.get("tool_use_id", "unknown")
        # 原地替换 block["content"]：完整内容进磁盘，上下文中变成“路径 + 预览”。
        block["content"] = persist_large_output(tid, content)
        # 每次替换后重新计算 total，判断是否已经回到预算内。
        total = sum(len(str(b.get("content", ""))) for _, b in blocks)
    return messages


# L4: autoCompact —— 当前三层低成本压缩仍不够时，调用 LLM 生成摘要。
def write_transcript(messages):
    # 压缩前先保存完整 transcript，避免摘要丢信息后无法追溯。
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    path = TRANSCRIPT_DIR / f"transcript_{int(time.time())}.jsonl"
    with path.open("w") as f:
        for msg in messages: f.write(json.dumps(msg, default=str) + "\n")
    return path

def summarize_history(messages):
    # 限制送去摘要模型的原始对话大小，防止摘要调用本身也过长。
    conversation = json.dumps(messages, default=str)[:80000]
    # 摘要提示词明确要求保留目标、决策、文件变更和剩余工作，避免压缩后任务断片。
    prompt = ("Summarize this coding-agent conversation so work can continue.\n"
              "Preserve: 1. current goal, 2. key findings/decisions, 3. files read/changed, "
              "4. remaining work, 5. user constraints.\nBe compact but concrete.\n\n" + conversation)
    response = client.messages.create(model=MODEL, messages=[{"role": "user", "content": prompt}], max_tokens=2000)
    return "\n".join(
        getattr(block, "text", "")
        for block in response.content
        if getattr(block, "type", None) == "text").strip() or "(empty summary)"

def compact_history(messages):
    # 主动/自动压缩都会走这里：先存完整记录，再生成摘要。
    transcript_path = write_transcript(messages)
    print(f"[transcript saved: {transcript_path}]")
    summary = summarize_history(messages)
    # 用一条摘要消息替换旧历史，让后续对话在更小上下文中继续。
    return [{"role": "user", "content": f"[Compacted]\n\n{summary}"}]


# 应急压缩：如果 API 仍然返回 prompt_too_long，就在异常路径上再压缩一次。
def reactive_compact(messages):
    # reactive_compact 发生在 API 报错后，比 auto compact 更保守：摘要后仍保留最近尾部消息。
    transcript = write_transcript(messages)
    summary = summarize_history(messages)
    # 保留最近 5 条消息，减少摘要丢失刚刚发生的操作细节。
    tail_start = max(0, len(messages) - 5)
    # 同样避免切断 tool_use → tool_result 协议对。
    if (tail_start > 0 and tail_start < len(messages)
            and _is_tool_result_message(messages[tail_start])
            and _message_has_tool_use(messages[tail_start - 1])):
        tail_start -= 1
    return [{"role": "user", "content": f"[Reactive compact]\n\n{summary}"}, *messages[tail_start:]]


# ═══════════════════════════════════════════════════════════
#  FROM s07: Tool Definitions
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
    {"name": "todo_write", "description": "Create and manage a task list for your current coding session.",
     "input_schema": {"type": "object", "properties": {"todos": {"type": "array", "items": {"type": "object", "properties": {"content": {"type": "string"}, "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}}, "required": ["content", "status"]}}}, "required": ["todos"]}},
    {"name": "task", "description": "Launch a subagent to handle a complex subtask. Returns only the final conclusion.",
     "input_schema": {"type": "object", "properties": {"description": {"type": "string"}}, "required": ["description"]}},
    {"name": "load_skill", "description": "Load the full content of a skill by name.",
     "input_schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    # s08 新增 compact 工具：模型可以主动要求压缩历史，而不是等自动阈值触发。
    {"name": "compact", "description": "Summarize earlier conversation to free context space.",
     "input_schema": {"type": "object", "properties": {"focus": {"type": "string"}}}},
]

TOOL_HANDLERS = {
    "bash": run_bash, "read_file": run_read, "write_file": run_write,
    "edit_file": run_edit, "glob": run_glob, "todo_write": run_todo_write,
    "task": spawn_subagent, "load_skill": load_skill,
}

# FROM s04 (unchanged): Hooks
HOOKS = {"PreToolUse": [], "PostToolUse": []}
def trigger_hooks(event, *args):
    for cb in HOOKS[event]:
        r = cb(*args)
        if r is not None: return r
    return None

DENY_LIST = ["rm -rf /", "sudo", "shutdown"]
def permission_hook(block):
    if block.name == "bash":
        for p in DENY_LIST:
            if p in block.input.get("command", ""): return "Permission denied"
    return None
def log_hook(block):
    print(f"\033[90m[HOOK] {block.name}\033[0m")
    return None

HOOKS["PreToolUse"].append(permission_hook)
HOOKS["PreToolUse"].append(log_hook)


# ═══════════════════════════════════════════════════════════
#  agent_loop — s08 core: run compaction pipeline before LLM
# ═══════════════════════════════════════════════════════════

MAX_REACTIVE_RETRIES = 1  # retry limit for reactive compact

def agent_loop(messages: list):
    reactive_retries = 0
    while True:
        # 每次调用 LLM 前都先跑 0 API 成本的三层预处理；顺序与 CC 源码一致：budget → snip → micro。
        messages[:] = tool_result_budget(messages)    # L3：先把超大工具结果落盘，立刻降低上下文体积。
        messages[:] = snip_compact(messages)          # L1：消息数量太多时裁剪中间历史。
        messages[:] = micro_compact(messages)         # L2：把较早工具结果替换成占位符。

        # 如果低成本压缩后仍超过阈值，再使用高成本的 LLM 摘要压缩。
        if estimate_size(messages) > CONTEXT_LIMIT:
            print("[auto compact]")
            messages[:] = compact_history(messages)

        try:
            response = client.messages.create(model=MODEL, system=SYSTEM, messages=messages, tools=TOOLS, max_tokens=8000)
            reactive_retries = 0  # API 调用成功后重置应急压缩重试次数。
        except Exception as e:
            # 如果真实 API 仍认为 prompt 过长，说明估算不足，进入 reactive_compact 应急路径。
            if ("prompt_too_long" in str(e).lower() or "too many tokens" in str(e).lower()) and reactive_retries < MAX_REACTIVE_RETRIES:
                print("[reactive compact]")
                messages[:] = reactive_compact(messages)
                reactive_retries += 1
                continue
            raise

        messages.append({"role": "assistant", "content": response.content})
        # 没有 tool_use 表示模型已经给出最终回答，本轮 agent_loop 结束。
        if response.stop_reason != "tool_use": return

        results = []
        for block in response.content:
            if block.type != "tool_use": continue
            print(f"\033[36m> {block.name}\033[0m")

            # compact 是特殊工具：它不走普通 handler，而是立即摘要并替换整段历史。
            if block.name == "compact":
                messages[:] = compact_history(messages)
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": "[Compacted. Conversation history has been summarized.]"})
                messages.append({"role": "user", "content": results})
                break  # 结束当前工具处理批次，下一轮用压缩后的上下文重新请求模型。

            # 普通工具调用：先跑 PreToolUse Hook，再分发到对应 handler，最后跑 PostToolUse Hook。
            blocked = trigger_hooks("PreToolUse", block)
            if blocked:
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": str(blocked)})
                continue
            handler = TOOL_HANDLERS.get(block.name)
            output = handler(**block.input) if handler else f"Unknown: {block.name}"
            trigger_hooks("PostToolUse", block, output)
            print(str(output)[:200])
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": str(output)})
        else:
            # 正常路径：本轮没有 compact 工具，把所有工具结果回传给模型继续下一轮。
            messages.append({"role": "user", "content": results})
            continue
        # compact 路径：结果已经在上面 append，这里直接进入下一轮。
        continue


if __name__ == "__main__":
    print("s08: Context Compact — four-layer compaction pipeline")
    print("输入问题，回车发送。输入 q 退出。\n")
    history = []
    while True:
        try: query = input("\033[36ms08 >> \033[0m")
        except (EOFError, KeyboardInterrupt): break
        if query.strip().lower() in ("q", "exit", ""): break
        history.append({"role": "user", "content": query})
        agent_loop(history)
        for block in history[-1]["content"]:
            if getattr(block, "type", None) == "text": print(block.text)
        print()
