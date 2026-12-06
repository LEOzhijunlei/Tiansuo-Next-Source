"""AI 对话创作中心：自然语言 → 意图 → 计划 → 真实执行 → 候选待确认。

设计原则：
- 不新建作品/章节/知识数据体系，全部复用既有表与服务；
- 每一步都是真实业务（建作品、知识候选、大纲、卷章、正文候选），不用聊天文本伪装执行；
- 模型推理统一走 OllamaGateway（含全局单任务串行）；
- 会话与步骤状态持久化在 SystemConfig + generation_tasks，页面刷新不丢。
"""
from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db.extension_models import SystemConfig
from backend.app.db.models import Chapter, ChapterVersion, GenerationTask, Novel, Volume
from backend.app.services.novel.ollama_gateway import ModelRoles, OllamaGateway, OllamaError
from backend.app.services.novel.workflow import NovelWorkflow, build_story_context

DIALOG_NAMESPACE = "dialog_session"
DIALOG_TASK_TYPE = "dialog_run"

STAGES = {
    "understanding": "正在理解需求",
    "planning": "正在制定计划",
    "creating_novel": "正在创建作品",
    "building_setting": "正在生成设定",
    "outlining": "正在生成大纲",
    "planning_volumes": "正在规划卷章",
    "drafting": "正在生成正文候选",
    "checking": "正在检查",
    "awaiting_author": "等待用户确认",
    "done": "已完成",
    "failed": "执行失败",
}


# ---------------- 会话存取 ----------------

def _cfg_get(session: Session, key: str) -> dict[str, Any] | None:
    row = session.scalar(select(SystemConfig).where(
        SystemConfig.namespace == DIALOG_NAMESPACE, SystemConfig.key == key))
    if row is None:
        return None
    try:
        return json.loads(row.value_json)
    except (ValueError, TypeError):
        return None


def _cfg_set(session: Session, key: str, value: dict[str, Any]) -> None:
    row = session.scalar(select(SystemConfig).where(
        SystemConfig.namespace == DIALOG_NAMESPACE, SystemConfig.key == key))
    # 服务端会话为权威：每次写都刷新更新时间，供会话列表/恢复排序
    if "session_id" in value:
        value = dict(value)
        value["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    payload = json.dumps(value, ensure_ascii=False)
    if row is None:
        session.add(SystemConfig(namespace=DIALOG_NAMESPACE, key=key,
                                 value_json=payload, description="AI 对话创作会话"))
    else:
        row.value_json = payload


def get_session(session: Session, session_id: str) -> dict[str, Any]:
    data = _cfg_get(session, session_id)
    if data is None:
        raise ValueError("对话会话不存在")
    return data


# ---------------- 意图识别 ----------------

INTENT_RULES: list[tuple[str, re.Pattern]] = [
    ("import", re.compile(r"导入|上传|把我的小说|已有小说|旧稿")),
    # 83630-2 优先级：审查 > 润色 > 改写 > 人物创建 > 建作品 > 续写 > 大纲 > 设定
    ("review", re.compile(r"检查|审查|冲突|矛盾|前后不一|一致性|伏笔|影响|连锁|逻辑")),
    ("polish_text", re.compile(r"润色|文风|语气|措辞|语言.*优化|细节完善")),
    ("rewrite_chapter", re.compile(r"(重写|改写|重新写|修改|调整).{0,12}(第\s*[0-9一二三四五六七八九十]+\s*章|章|结尾|最后一段|这段)|只把最后一段")),
    ("create_character", re.compile(r"(创建|新建|增加|新增|添加|设计|生成|给我|创作|弄|加个).{0,14}(人物|角色|反派|主角|配角)|(人物|角色|反派).{0,6}(创建|新增|设定|档案)")),
    ("create_novel", re.compile(r"(写|创作|构思|创建|新建|开).{0,6}(小说|书|故事)|想写一本|帮我写一本")),
    ("continue", re.compile(r"接着|继续写|往下写|下一章|续写")),
    ("plan", re.compile(r"大纲|卷纲|章节规划|规划|分卷|提纲")),
    ("setting", re.compile(r"人物|角色|反派|世界观|设定|势力|组织|关系")),
]

PLAN_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "polish_text": [
        {"key": "load_context", "label": "读取当前作品与最近正文", "stage": "understanding"},
        {"key": "text_polish", "label": "Qwen 润色候选（不改核心情节）", "stage": "drafting"},
        {"key": "await_confirm", "label": "等待作者确认候选", "stage": "awaiting_author"},
    ],
    "create_character": [
        {"key": "load_context", "label": "读取当前作品与已有主要人物", "stage": "understanding"},
        {"key": "character_creation", "label": "生成人物与关系候选（gpt-oss:20b）", "stage": "building_setting"},
        {"key": "await_confirm", "label": "等待作者确认候选", "stage": "awaiting_author"},
    ],
    "create_novel": [
        {"key": "create_novel", "label": "创建作品并保存基本信息", "stage": "creating_novel"},
        {"key": "building_setting", "label": "生成世界观与人物候选资料", "stage": "building_setting"},
        {"key": "outlining", "label": "生成整体故事大纲", "stage": "outlining"},
        {"key": "planning_volumes", "label": "规划卷与章节", "stage": "planning_volumes"},
        {"key": "drafting", "label": "生成首章正文候选", "stage": "drafting"},
        {"key": "await_confirm", "label": "等待作者确认候选", "stage": "awaiting_author"},
    ],
    "continue": [
        {"key": "load_context", "label": "读取作品与最近章节上下文", "stage": "understanding"},
        {"key": "drafting", "label": "生成续写正文候选", "stage": "drafting"},
        {"key": "await_confirm", "label": "等待作者确认候选", "stage": "awaiting_author"},
    ],
    "rewrite_chapter": [
        {"key": "load_context", "label": "定位目标章节与上下文", "stage": "understanding"},
        {"key": "rewrite", "label": "生成改写候选（仅该章）", "stage": "drafting"},
        {"key": "await_confirm", "label": "等待作者确认候选", "stage": "awaiting_author"},
    ],
    "review": [
        {"key": "load_context", "label": "读取章节与设定", "stage": "understanding"},
        {"key": "checking", "label": "执行逻辑与一致性检查", "stage": "checking"},
        {"key": "await_confirm", "label": "查看检查结果", "stage": "awaiting_author"},
    ],
    "plan": [
        {"key": "outlining", "label": "生成故事大纲候选", "stage": "outlining"},
        {"key": "await_confirm", "label": "等待作者确认", "stage": "awaiting_author"},
    ],
    "setting": [
        {"key": "building_setting", "label": "生成设定候选资料", "stage": "building_setting"},
        {"key": "await_confirm", "label": "等待作者确认", "stage": "awaiting_author"},
    ],
    "import": [
        {"key": "await_import", "label": "请在“作品管理 → 导入小说”上传文件", "stage": "awaiting_author"},
    ],
}


def classify_intent(text: str, *, has_novel: bool) -> dict[str, Any]:
    """规则优先，避免不必要的模型调用；无法判断时回落到 create/plan。"""
    t = (text or "").strip()
    for intent, pattern in INTENT_RULES:
        if pattern.search(t):
            return {"intent": intent, "confidence": 0.9, "source": "rule"}
    if has_novel:
        return {"intent": "plan", "confidence": 0.4, "source": "fallback"}
    return {"intent": "create_novel", "confidence": 0.4, "source": "fallback"}


def resolve_references(text: str, session: Session, data: dict[str, Any]) -> dict[str, Any]:
    """83630 收尾：基于当前会话上下文与真实业务实体解析指代。

    返回 ``{"refs": [...], "resolved": bool, "note": ""}``。
    - 优先当前会话 entity_context（已保存的实体 ID），不按姓名字符串猜测；
    - 切换作品时 entity_context 由调用方清空，天然隔离；
    - 多个候选实体无法唯一确定时不擅自选择，提示作者明确。
    """
    ctx = dict(data.get("entity_context") or {})
    refs: list[dict[str, Any]] = []
    note = ""
    novel_id = data.get("novel_id")
    if ctx.get("novel_id") != novel_id:
        ctx = {"novel_id": novel_id}

    pronoun_pat = re.compile(
        r"(这个人物|那个人物|刚才创建的人物|刚才的人物|新人物|他|她|主角|"
        r"刚才确定的关系|这段关系|上一个章节|上一章|刚才生成的正文|刚才的正文|"
        r"前面提到的事件|这个事件|这个伏笔)")
    hits = pronoun_pat.findall(text or "")
    if not hits:
        return {"refs": [], "resolved": True, "note": ""}

    # 优先用当前会话最近创建的人物（这是"这个人物/他"的第一指代来源）
    people = list(ctx.get("last_character_candidates") or ctx.get("last_character_ids") or [])
    names = list(ctx.get("last_character_names") or [])
    # 从真实实体表补充（按作品隔离，取最近创建的若干人物）
    if not people and novel_id:
        try:
            from backend.app.db.models import Character  # 人物档案表
            rows = session.scalars(select(Character).where(Character.novel_id == novel_id)
                                   .order_by(Character.id.desc()).limit(5)).all()
            for r in rows:
                people.append({"id": r.id, "name": r.name, "role": getattr(r, "role", None)})
                names.append(r.name)
        except Exception:
            pass
    if not people and novel_id:
        try:
            from backend.app.db.story_bible_models import NovelStoryEntity
            rows = session.scalars(select(NovelStoryEntity).where(
                NovelStoryEntity.novel_id == novel_id, NovelStoryEntity.entity_type == "人物")
                .order_by(NovelStoryEntity.id.desc()).limit(5)).all()
            for r in rows:
                people.append({"id": r.id, "name": r.name, "entity_type": getattr(r, "entity_type", None)})
                names.append(r.name)
        except Exception:
            pass

    for h in dict.fromkeys(hits):  # 去重保序
        if h in ("他", "她", "这个人物", "那个人物", "刚才创建的人物", "刚才的人物", "新人物"):
            if len(people) == 1:
                p0 = people[0]
                eid = (p0.get("id") or p0.get("candidate_id")) if isinstance(p0, dict) else p0
                refs.append({"kind": "character", "token": h, "entity_id": eid,
                             "name": (p0.get("name") if isinstance(p0, dict) else None) or (names[0] if names else None),
                             "basis": "会话上下文最近创建人物" if ctx.get("last_character_candidates") else "作品人物表"})
            elif len(people) > 1:
                note = f"存在 {len(people)} 个候选人物（{'、'.join(names[:5])}），请明确是哪一位，未擅自选择。"
                refs.append({"kind": "character", "token": h, "ambiguous": True, "candidates": names[:5]})
            else:
                note = f"无法解析「{h}」：当前作品未找到可关联的人物实体。"
                refs.append({"kind": "character", "token": h, "unresolved": True})
        elif h in ("主角",):
            lead = next((p for p in people if isinstance(p, dict) and "主角" in str(p.get("role") or "")), None)
            refs.append({"kind": "character", "token": h,
                         "entity_id": lead.get("id") if lead else None,
                         "name": lead.get("name") if lead else None,
                         "basis": "人物角色=主角" if lead else "未找到标记为主角的人物"})
        elif h in ("刚才确定的关系", "这段关系"):
            rel = ctx.get("last_relation")
            refs.append({"kind": "relation", "token": h, "entity_id": (rel or {}).get("id") if rel else None,
                         "detail": rel, "basis": "会话上下文 last_relation"})
        elif h in ("上一个章节", "上一章"):
            ch = ctx.get("last_chapter")
            refs.append({"kind": "chapter", "token": h, "entity_id": (ch or {}).get("id") if ch else None,
                         "detail": ch, "basis": "会话上下文 last_chapter"})
        elif h in ("刚才生成的正文", "刚才的正文"):
            pol = ctx.get("last_polish")
            refs.append({"kind": "text", "token": h, "entity_id": (pol or {}).get("chapter_id") if pol else None,
                         "detail": pol, "basis": "会话上下文 last_polish"})
        elif h in ("前面提到的事件", "这个事件"):
            ev = ctx.get("last_event")
            refs.append({"kind": "event", "token": h, "entity_id": (ev or {}).get("id") if ev else None,
                         "detail": ev, "basis": "会话上下文 last_event"})
        elif h == "这个伏笔":
            fo = ctx.get("last_foreshadowing")
            refs.append({"kind": "foreshadowing", "token": h, "entity_id": (fo or {}).get("id") if fo else None,
                         "detail": fo, "basis": "会话上下文 last_foreshadowing"})

    unresolved = any(r.get("unresolved") for r in refs)
    ambiguous = any(r.get("ambiguous") for r in refs)
    return {"refs": refs, "resolved": not (unresolved or ambiguous), "note": note,
            "entity_context": ctx}


def extract_params(text: str) -> dict[str, Any]:
    """从自然语言里抽取篇幅、题材、视角等，缺少时由对话追问。"""
    t = text or ""
    length = "long" if re.search(r"长篇|连载|百万字", t) else (
        "short" if re.search(r"短篇|几千字", t) else (
            "medium" if re.search(r"中篇|十万字", t) else None))
    pov = "first" if re.search(r"第一人称|我(来)?讲", t) else (
        "third" if re.search(r"第三人称", t) else None)
    genre = None
    for g in ("悬疑", "科幻", "都市", "玄幻", "武侠", "历史", "爱情", "惊悚", "奇幻", "异能"):
        if g in t:
            genre = g
            break
    chapter_no = None
    m = re.search(r"第\s*([0-9一二三四五六七八九十]+)\s*章", t)
    if m:
        raw = m.group(1)
        cn = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
        chapter_no = int(raw) if raw.isdigit() else cn.get(raw)
    return {"length": length, "pov": pov, "genre": genre, "chapter_number": chapter_no}


def missing_info(intent: str, params: dict[str, Any]) -> list[str]:
    need = []
    if intent == "create_novel":
        if not params.get("genre"):
            need.append("genre")
        if not params.get("length"):
            need.append("length")
    return need


# ---------------- 计划创建 ----------------

def start_message(session: Session, text: str, *, novel_id: int | None = None,
                  session_id: str | None = None) -> dict[str, Any]:
    if not (text or "").strip():
        raise ValueError("请输入你的创作需求")
    sid = session_id or uuid.uuid4().hex
    data = _cfg_get(session, sid) or {
        "session_id": sid, "messages": [], "novel_id": novel_id,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "idle",
    }
    # 83630 收尾：切换作品时清空实体上下文，禁止跨作品指代
    if novel_id and data.get("novel_id") and novel_id != data["novel_id"]:
        data["entity_context"] = {"novel_id": novel_id}
    if novel_id:
        data["novel_id"] = novel_id
    data["messages"].append({"role": "user", "text": text,
                             "at": time.strftime("%H:%M:%S")})

    has_novel = bool(data.get("novel_id"))
    intent = classify_intent(text, has_novel=has_novel)
    params = extract_params(text)
    # 指代解析：用真实实体 ID 绑定，结果随会话持久化
    ref = resolve_references(text, session, data)
    params["resolved_refs"] = ref["refs"]
    params["ref_note"] = ref["note"]
    ctx = ref.get("entity_context") or {}
    if ctx.get("novel_id"):
        data["entity_context"] = ctx
    need = missing_info(intent["intent"], params)
    plan = [dict(step, status="pending") for step in PLAN_TEMPLATES[intent["intent"]]]
    data.update({"intent": intent["intent"], "intent_meta": intent, "params": params,
                 "missing": need, "plan": plan,
                 "ref_resolution": {"resolved": ref["resolved"], "note": ref["note"],
                                    "refs": ref["refs"]}})
    # 83635：助手回复必须由本地真实模型产生，禁止 _reply_text 模板冒充/兜底。
    reply = chat_reply(session, sid, data, text)
    data["status"] = "waiting_execute" if not reply["error"] else "error"
    if reply["error"]:
        data["error"] = f"本地模型调用失败：{reply['error']}"
    data["messages"].append({
        "role": "assistant",
        "text": reply["text"] if reply["text"] is not None else data["error"],
        "at": time.strftime("%H:%M:%S"),
    })
    _cfg_set(session, sid, data)
    # 注意：此处不创建 generation_tasks 记录。该表 novel_id 为外键非空，
    # 而“新建作品”意图在作品落库前尚无 novel_id，会触发外键失败。
    # 改为在 execute_plan 真正建好作品（或已有 novel_id）后再补建任务记录。
    session.commit()
    result = {"session_id": sid, "intent": intent["intent"], "confidence": intent["confidence"],
              "params": params, "missing": need, "plan": plan, "task_id": None,
              "ref_resolution": data["ref_resolution"],
              "message": data["messages"][-1]["text"]}
    if reply["error"]:
        result["error"] = data["error"]
    return result


def _reply_text(intent: str, params: dict[str, Any], missing: list[str]) -> str:
    if intent == "import":
        return "导入请到「作品管理 → 导入小说」上传 TXT / DOCX / EPUB，我会先给出结构预览再确认入库。"
    if intent == "create_novel":
        bits = []
        if params.get("genre"):
            bits.append(f"题材：{params['genre']}")
        if params.get("length"):
            bits.append({"long": "长篇", "medium": "中篇", "short": "短篇"}[params["length"]])
        if missing:
            ask = []
            if "genre" in missing:
                ask.append("题材")
            if "length" in missing:
                ask.append("篇幅（短篇/中篇/长篇）")
            return ("我已理解你要创作一部小说" + (f"（{'、'.join(bits)}）" if bits else "")
                    + f"。还需要你补充：{'、'.join(ask)}。补充后我会生成计划并执行。")
        return ("已生成创作计划：" + "、".join(bits or ["按默认中篇"])
                + "。将依次创建作品、生成设定、大纲、卷章并产出首章候选；"
                  "所有正文先进入候选区，确认后才会成为正式正文。")
    if intent == "rewrite_chapter":
        n = params.get("chapter_number")
        return f"我会只改写第 {n} 章并给出候选，其他章节保持不变。" if n else "请告诉我具体要改写第几章。"
    if intent == "continue":
        return "我会读取最近章节与设定，生成续写候选，确认后写入正式正文。"
    if intent == "review":
        return "我会检查人物、时间线、设定与章节衔接，给出问题清单与证据位置，不改写正文。"
    if intent == "plan":
        return "我会生成故事大纲候选，确认后可写入设定或章节简介。"
    if intent == "setting":
        return "我会生成人物/世界观候选资料，你确认后才会写入正式知识库。"
    return "我已理解你的需求并生成执行计划。"


# ---------------- 真实模型对话回复（83635：禁止固定模板冒充模型） ----------------

def _append_ai_trace(**record: Any) -> None:
    """追加一行真实模型调用留痕，供八组差异化测试核验；失败绝不编造记录。"""
    try:
        from backend.app.core.paths import paths
        log_dir = paths.logs_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / "ai_call_trace.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        import logging
        logging.getLogger("tiansuo.dialog").warning("写入 ai_call_trace 失败", exc_info=True)


def _route_chat_model(intent: str, user_text: str, roles: ModelRoles) -> tuple[str, str]:
    """按职责选模型（只决定用哪个模型，不生成答案），返回 (model, 依据)。"""
    t = user_text or ""
    if intent in {"checking", "review"} or re.search(r"时间线|矛盾|冲突|逻辑|一致性|伏笔|前后不一", t):
        return roles.reasoning or "deepseek-r1:14b", "推理审查职责：审查/时间线/逻辑/矛盾"
    if intent == "rewrite_chapter" or re.search(r"润色|改写|重写|文风|措辞|语言.*优化", t):
        return roles.polish_text or "qwen3.5:9b", "创作B/润色职责：改写/润色/文风"
    if intent in {"create_novel", "plan", "setting", "continue"}:
        if intent == "plan" or re.search(r"大纲|卷纲|章节规划|分卷|提纲", t):
            return roles.creative_b or "qwen3.5:9b", "创作B职责：大纲/卷章规划（结构化输出更稳）"
        return roles.creative_a or "gemma4:12b", "创作A职责：构思/人物/世界观/续写"
    return roles.main or "gpt-oss:20b", "总控职责：问候/常识/一般问答"


def chat_reply(session: Session, sid: str, data: dict[str, Any], user_text: str) -> dict[str, Any]:
    """真实调用本地 Ollama 生成助手回复；失败显式报错，绝不用模板兜底。

    返回 {"text": str, "error": str | None, "model": str, "trace": dict}。
    """
    from backend.app.core.paths import paths
    intent = str(data.get("intent") or "plan")
    roles = ModelRoles.from_env()
    model, route_reason = _route_chat_model(intent, user_text, roles)

    # user prompt：最近若干轮会话 + 本轮原话 + 必要业务上下文
    recent = build_conversation_context(data, max_turns=6)
    plan_labels = "、".join(str(s.get("label")) for s in (data.get("plan") or []) if s.get("label"))
    missing = "、".join(data.get("missing") or []) or "无"
    novel_id = data.get("novel_id")
    business = []
    if novel_id:
        business.append(f"当前作品 ID：{novel_id}")
    if plan_labels:
        business.append(f"已制定计划：{plan_labels}")
    if missing and missing != "无":
        business.append(f"待补充信息：{missing}")
    system_prompt = (
        "你是天梭本地助手，直接回答作者本轮问题；创作类给出具体可用内容；"
        "不要输出模板化的“我已理解”“我会……”之类空话。合理选用中文，简洁准确。"
    )
    user_prompt = (
        f"{recent}\n\n【本轮作者原话】\n{user_text}\n\n"
        + (f"【业务上下文】\n{'；'.join(business)}\n\n" if business else "")
        + "请直接给出对本轮问题的实质回答。"
    )
    request_id = f"chat-{sid}-{uuid.uuid4().hex}"

    record: dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "session_id": sid,
        "original_input": user_text,
        "backend_received": user_text,
        "final_system": system_prompt,
        "final_prompt": user_prompt,
        "model": model,
        "ollama_base_url": paths.ollama_base_url,
        "ollama_status": None,
        "raw_output": None,
        "backend_output": None,
        "tool_called": False,
        "cache_hit": False,
        "fallback_hit": False,
        "error": None,
        "route_reason": route_reason,
        "request_id": request_id,
    }
    try:
        wf = NovelWorkflow()
        raw = wf.gateway.chat(
            model, system_prompt, user_prompt,
            temperature=0.6, num_ctx=8192, request_id=request_id,
        )
        record["ollama_status"] = "ok"
        record["raw_output"] = raw
        record["backend_output"] = raw.strip()
        _append_ai_trace(**record)
        return {"text": raw.strip(), "error": None, "model": model, "trace": record}
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        record["ollama_status"] = "error"
        record["error"] = err
        _append_ai_trace(**record)
        return {"text": None, "error": err, "model": model, "trace": record}


# ---------------- 计划执行（真实业务） ----------------

def _set_step(session: Session, sid: str, key: str, status: str, detail: str = "") -> None:
    data = _cfg_get(session, sid) or {}
    for step in data.get("plan") or []:
        if step.get("key") == key:
            step["status"] = status
            if detail:
                step["detail"] = detail[:2000]
    _cfg_set(session, sid, data)
    session.commit()


def _update_task(session: Session, task_id: int, *, status: str | None = None,
                 stage: str | None = None, output: dict[str, Any] | None = None,
                 error: str | None = None) -> None:
    task = session.get(GenerationTask, task_id)
    if task is None:
        return
    # 防止在途 worker 的终态写覆盖作者的暂停/取消指令：一旦任务被作者置为
    # paused/cancelled，除显式 resume（会先改回 pending）外不得从后台覆盖。
    if status:
        if task.status in {"paused", "cancelled"} and status not in {"paused", "cancelled"}:
            return
        task.status = status
    if stage:
        payload = {}
        try:
            payload = json.loads(task.input_payload or "{}")
        except ValueError:
            payload = {}
        payload["stage"] = stage
        task.input_payload = json.dumps(payload, ensure_ascii=False)
    if output is not None:
        task.output_text = json.dumps(output, ensure_ascii=False)
    if error is not None:
        task.error_text = error[:4000]
    session.commit()


def _words(text: str) -> int:
    return len(re.sub(r"\s+", "", text or ""))


def execute_plan(session: Session, session_id: str, *,
                 external_task_id: int | None = None) -> dict[str, Any]:
    """按计划逐步骤真实执行；失败记录并保留已完成步骤。

    external_task_id 非空 = 异步后台任务模式：复用外部 GenerationTask（不另建
    任务），每步检查暂停/取消控制、写阶段进度与检查点，支持断点恢复。
    """
    data = get_session(session, session_id)
    intent = data.get("intent") or "plan"
    params = data.get("params") or {}
    plan = data.get("plan") or []
    task_id = external_task_id or data.get("task_id")
    task = session.get(GenerationTask, task_id) if task_id else None
    if task is not None and task.status in {"succeeded"}:
        return {"session_id": session_id, "status": "succeeded", "result": json.loads(task.output_text or "{}")}

    # 已有 novel_id 的意图（改写/续写/检查等）此刻即可补建任务记录；
    # “新建作品”意图要等 create_novel 步骤落库后再补建。
    def _ensure_task() -> None:
        nonlocal task, task_id
        if task is not None or external_task_id:
            return
        nid = result.get("novel_id") or data.get("novel_id")
        if not nid:
            return
        task = GenerationTask(novel_id=nid, task_type=DIALOG_TASK_TYPE,
                              idempotency_key=f"dialog-{session_id}",
                              input_payload=json.dumps({"session_id": session_id, "intent": intent,
                                                        "params": params, "plan": plan},
                                                       ensure_ascii=False),
                              status="pending")
        session.add(task)
        session.commit()
        task_id = task.id
        data["task_id"] = task_id
        _cfg_set(session, session_id, data)

    workflow = NovelWorkflow()
    result: dict[str, Any] = {"novel_id": data.get("novel_id"), "steps": []}
    try:
        if data.get("novel_id"):
            _ensure_task()
        if task is not None:
            _update_task(session, task_id, status="running" if not external_task_id else None,
                         stage="understanding")
        if external_task_id:
            _async_stage(session, external_task_id, "start", "understanding", plan)

        for step in plan:
            key = step.get("key")
            if step.get("status") == "done":
                continue
            if external_task_id:
                ctrl = _async_control(session, external_task_id)
                if ctrl in {"paused", "cancelled", "failed"}:
                    data["status"] = ctrl
                    _cfg_set(session, session_id, data)
                    session.commit()
                    return {"session_id": session_id, "status": ctrl,
                            "result": {"novel_id": data.get("novel_id"), "steps": result["steps"]}}
                _async_stage(session, external_task_id, key, step.get("stage") or "understanding", plan)
            _set_step(session, session_id, key, "running")
            if task is not None and not external_task_id:
                _update_task(session, task_id, stage=step.get("stage") or "understanding")

            # 0) 导入提示：不执行任何写操作
            if key == "await_import":
                _set_step(session, session_id, key, "await_author", "请通过作品管理导入文件")
                result["steps"].append({"key": key, "status": "await_author"})

            # 1) 创建作品
            elif key == "create_novel":
                title = _auto_title(params, data)
                novel = Novel(title=title, genre=params.get("genre") or "",
                              synopsis=f"由 AI 对话创作：{data['messages'][0]['text'][:120]}",
                              status="draft")
                session.add(novel)
                session.flush()
                result["novel_id"] = novel.id
                data["novel_id"] = novel.id
                _cfg_set(session, session_id, data)
                session.commit()
                _ensure_task()
                _set_step(session, session_id, key, "done", f"作品 #{novel.id}《{title}》已创建")
                result["steps"].append({"key": key, "status": "done", "novel_id": novel.id, "title": title})

            # 2a) 83630-2 文本润色：Qwen 按职责执行，不改核心情节/人物性格
            elif key == "text_polish":
                novel_id = result.get("novel_id") or data.get("novel_id")
                if not novel_id:
                    raise ValueError("尚未创建作品，无法润色正文")
                from backend.app.services.novel.creation_engine import _chapters, _official_text
                chapters = _chapters(session, novel_id)
                source = ""
                target_ch = chapters[-1] if chapters else None
                if target_ch:
                    source = _official_text(session, target_ch["id"])[:6000]
                session.commit()
                user_text = _latest_user_text(data)
                polished = workflow.gateway.chat(
                    workflow.roles.polish_text or workflow.roles.main,
                    "你是小说文字润色编辑。只输出润色后的正文，不改变核心情节、人物性格、"
                    "人物关系、事实与叙事视角；不要输出方案或解释。",
                    f"作者要求：{user_text}\n\n原文：\n{source or '（暂无正文）'}",
                    temperature=0.45, num_ctx=12288, num_predict=3000, think=False,
                    request_id=f"dialog-polish-{session_id[:8]}",
                )
                result["polish"] = {"chapter_id": target_ch["id"] if target_ch else None,
                                    "text": polished, "saved": False}
                _set_step(session, session_id, key, "done",
                          f"Qwen 生成润色候选（{len(polished)} 字），未写入正式正文")
                result["steps"].append({"key": key, "status": "done",
                                        "model": workflow.roles.polish_text or workflow.roles.main,
                                        "chars": len(polished)})
                ec = dict(data.get("entity_context") or {"novel_id": novel_id})
                ec["last_polish"] = {"chapter_id": target_ch["id"] if target_ch else None,
                                     "chars": len(polished)}
                data["entity_context"] = ec
                _cfg_set(session, session_id, data)

            # 2b) 83630 人物创建：模型生成结构化人物+关系候选，接入人物业务
            elif key == "character_creation":
                novel_id = result.get("novel_id") or data.get("novel_id")
                if not novel_id:
                    raise ValueError("尚未创建作品，无法创建人物")
                ctx = build_story_context(session, novel_id)
                session.commit()  # 结束读事务，避免模型推理期间持有 WAL 读快照
                user_text = _latest_user_text(data)
                existing = str(ctx.get("characters") or ctx.get("story_entities") or "")[:1500]
                prompt = (
                    f"当前作品已有主要人物资料：\n{existing or '（暂无）'}\n\n"
                    f"作者要求：{user_text}\n\n"
                    "请基于作品设定与已有人物，设计这个新人物及其与已有关键人物的关系。"
                    "只输出 JSON，不要解释：\n"
                    '{"characters":[{"name":"","role":"主角/配角/反派","description":""}],'
                    '"relations":[{"source":"新人物名","target":"已有或新人物名",'
                    '"relation_type":"朋友/敌对/亲属/师徒/合作/恋人/利益","description":""}]}\n'
                    "description 120 字以内；relations 中 target 尽量引用上面已有主要人物。"
                )
                raw = workflow.gateway.chat(
                    workflow.roles.main,  # gpt-oss:20b（本轮指定）
                    "你是小说人物设定编辑，只输出合法 JSON，不要 Markdown 代码块。",
                    prompt, temperature=0.6, num_ctx=8192,
                    request_id=f"dialog-character-{session_id[:8]}", num_predict=2048, think=False,
                )
                obj = _parse_character_json(raw)
                # 83630 协同：DeepSeek 独立审查新人物动机与关系逻辑，结果交 GPT-OSS 整合
                logic_notes = ""
                if obj["characters"] and workflow.roles.reasoning:
                    try:
                        logic_notes = workflow.gateway.chat(
                            workflow.roles.reasoning,
                            "你是小说逻辑审查员。只输出简明问题清单或修改建议，不新增设定、不改写正文。",
                            f"作者要求：{user_text}\n已有资料：{existing or '（暂无）'}\n\n"
                            f"待审人物与关系：\n{json.dumps(obj, ensure_ascii=False)[:3000]}\n\n"
                            "请检查：人物动机是否自洽、表面朋友实则操纵的逻辑是否成立、"
                            "关系是否与已有人物冲突、有无明显剧情漏洞。",
                            temperature=0.2, num_ctx=8192, num_predict=900, think=False,
                            request_id=f"dialog-character-logic-{session_id[:8]}",
                        ).strip()
                    except Exception as exc:  # 审查为可选增强，失败如实记录不伪造成功
                        logic_notes = f"深度推理审查失败：{exc}"
                from backend.app.services.novel.knowledge_closure import _save_candidate
                created_chars: list[str] = []
                for c in obj["characters"]:
                    cid = f"dlg-char-{novel_id}-{abs(hash(c['name'])) % 100000000}"
                    _save_candidate(session, novel_id, {
                        "candidate_id": cid, "novel_id": novel_id, "kind": "人物",
                        "name": c["name"],
                        "proposed": {"name": c["name"], "entity_type": "人物",
                                     "description": c["description"],
                                     "attributes": {"role": c["role"], "origin": "gpt-oss:20b 对话创作"},
                                     "target_table": "novel_story_entities"},
                        "evidence": f"AI 对话创作生成：{user_text[:80]}",
                        "source_uri": f"dialog:{session_id}", "status": "pending",
                        "nature": "candidate", "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "note": ("gpt-oss:20b 生成的人物候选，作者确认后进入正式人物档案；"
                                  f"DeepSeek 逻辑审查：{logic_notes[:300] if logic_notes else '未执行'}"),
                    })
                    created_chars.append(c["name"])
                created_rels: list[str] = []
                for r in obj["relations"]:
                    cid = f"dlg-rel-{novel_id}-{abs(hash((r['source'], r['target'], r['relation_type']))) % 100000000}"
                    _save_candidate(session, novel_id, {
                        "candidate_id": cid, "novel_id": novel_id, "kind": "关系",
                        "name": f"{r['source']}→{r['target']}（{r['relation_type']}）",
                        "proposed": {"names": [r["source"], r["target"]],
                                     "relation_type": r["relation_type"],
                                     "description": r["description"],
                                     "target_table": "novel_story_relations"},
                        "evidence": f"AI 对话创作生成：{user_text[:80]}",
                        "source_uri": f"dialog:{session_id}", "status": "pending",
                        "nature": "candidate", "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "note": "gpt-oss:20b 生成的关系候选，作者确认后进入正式关系表",
                    })
                    created_rels.append(f"{r['source']}→{r['target']}")
                session.commit()
                _set_step(session, session_id, key, "done",
                          f"gpt-oss:20b 总控生成 {len(created_chars)} 个人物候选、{len(created_rels)} 个关系候选；"
                          f"DeepSeek 逻辑审查{'已完成' if logic_notes and not logic_notes.startswith('深度推理审查失败') else '未通过'}，等待确认")
                result["steps"].append({"key": key, "status": "done",
                                        "characters": created_chars, "relations": created_rels,
                                        "model": workflow.roles.main,
                                        "models_used": [workflow.roles.main, workflow.roles.reasoning],
                                        "logic_review": logic_notes[:500] if logic_notes else None})
                # 83630 收尾：保存实体上下文供后续轮次指代解析（候选阶段用候选ID）
                ec = dict(data.get("entity_context") or {"novel_id": novel_id})
                ec["novel_id"] = novel_id
                ec["last_character_names"] = created_chars[:5]
                ec["last_character_candidates"] = [
                    {"candidate_id": f"dlg-char-{novel_id}-{abs(hash(n)) % 100000000}", "name": n}
                    for n in created_chars[:5]]
                if created_rels:
                    ec["last_relation"] = {"names": created_rels[:5]}
                data["entity_context"] = ec
                _cfg_set(session, session_id, data)

            # 2) 设定候选（人物 + 世界观）
            elif key == "building_setting":
                novel_id = result.get("novel_id") or data.get("novel_id")
                if not novel_id:
                    raise ValueError("尚未创建作品，无法生成设定")
                ctx = build_story_context(session, novel_id)
                session.commit()  # 结束读事务，避免模型推理期间持有 WAL 读快照导致后续写锁
                prompt = (_conv_prefix(data) +
                          f"为这部作品生成创作基础设定。题材：{params.get('genre') or '未指定'}；"
                          f"篇幅：{params.get('length') or '中篇'}；作者原话：{_latest_user_text(data)}。"
                          "输出 JSON：{\"world\":[{\"title\":\"\",\"content\":\"\"}],"
                          "\"characters\":[{\"title\":\"\",\"content\":\"\"}]}，"
                          "每条 content 120 字以内，只给候选设定，不写正文。")
                raw = workflow.gateway.chat(workflow.roles.main,
                                            "你是小说设定编辑，只输出 JSON，不要解释。",
                                            prompt, temperature=0.6, num_ctx=8192)
                items = _parse_setting_items(raw)
                from backend.app.services.novel.knowledge_integration import create_knowledge_candidates
                created = create_knowledge_candidates(session, novel_id, items=items) if items else {"created": 0}
                session.commit()
                _set_step(session, session_id, key, "done",
                          f"生成 {len(items)} 条设定候选，等待确认后写入正式知识库")
                result["steps"].append({"key": key, "status": "done", "candidates": len(items)})

            # 3) 大纲候选
            elif key == "outlining":
                novel_id = result.get("novel_id") or data.get("novel_id")
                if not novel_id:
                    raise ValueError("尚未创建作品，无法生成大纲")
                ctx = build_story_context(session, novel_id)
                session.commit()  # 结束读事务，避免模型推理期间持有 WAL 读快照
                outline = workflow.outline(ctx, _conv_prefix(data) + _latest_user_text(data)[:300])
                result["outline"] = outline
                _set_step(session, session_id, key, "done", outline[:500])
                result["steps"].append({"key": key, "status": "done", "chars": len(outline)})

            # 4) 卷章规划（真实建卷建章）
            elif key == "planning_volumes":
                novel_id = result.get("novel_id") or data.get("novel_id")
                if not novel_id:
                    raise ValueError("尚未创建作品，无法规划卷章")
                volume_count, chapter_count = _plan_size(params)
                from backend.app.services.novel.auto_orchestrator import ensure_volume_chapter_targets
                groups = ensure_volume_chapter_targets(session, novel_id, volume_count, chapter_count)
                total = sum(len(ids) for _, ids in groups)
                _set_step(session, session_id, key, "done",
                          f"已创建 {len(groups)} 卷 / {total} 章结构")
                result["steps"].append({"key": key, "status": "done",
                                        "volumes": len(groups), "chapters": total})

            # 5) 正文候选
            elif key == "drafting":
                novel_id = result.get("novel_id") or data.get("novel_id")
                if not novel_id:
                    raise ValueError("尚未创建作品，无法生成正文")
                chapters = list(session.scalars(
                    select(Chapter).join(Volume).where(Volume.novel_id == novel_id)
                    .order_by(Volume.number, Chapter.number)).all())
                if not chapters:
                    raise ValueError("尚无章节，无法生成正文")
                target = chapters[0]
                if data.get("intent") == "continue":
                    target = chapters[-1]
                ctx = build_story_context(session, novel_id, target.id)
                session.commit()  # 结束读事务，避免模型推理期间持有 WAL 读快照
                text = workflow.draft_chapter(ctx, result.get("outline", "")[:2000],
                                             _conv_prefix(data) + "本轮作者要求：" + _latest_user_text(data)
                                             + "\n由 AI 对话创作生成，短章候选，约 400 字")
                last = session.scalars(select(ChapterVersion).where(
                    ChapterVersion.chapter_id == target.id)
                    .order_by(ChapterVersion.version_number.desc())).first()
                version = ChapterVersion(chapter_id=target.id,
                                         version_number=(last.version_number if last else 0) + 1,
                                         content=text, is_official=False, word_count=_words(text))
                session.add(version)
                session.commit()
                _set_step(session, session_id, key, "done",
                          f"第{target.number}章候选已生成（{_words(text)} 字，未确认）")
                result["steps"].append({"key": key, "status": "done", "chapter_id": target.id,
                                        "chapter_number": target.number,
                                        "version_id": version.id, "words": _words(text)})
                ec = dict(data.get("entity_context") or {"novel_id": novel_id})
                ec["last_chapter"] = {"id": target.id, "number": target.number, "version_id": version.id}
                ec["last_text"] = {"chapter_id": target.id, "version_id": version.id, "chars": len(text)}
                data["entity_context"] = ec
                _cfg_set(session, session_id, data)

            # 6) 改写指定章节（仅该章）
            elif key == "rewrite":
                novel_id = data.get("novel_id")
                n = params.get("chapter_number") or 1
                chapter = session.scalars(select(Chapter).join(Volume).where(
                    Volume.novel_id == novel_id, Chapter.number == n)).first()
                if chapter is None:
                    raise ValueError(f"未找到第 {n} 章")
                ctx = build_story_context(session, novel_id, chapter.id)
                current = session.scalars(select(ChapterVersion).where(
                    ChapterVersion.chapter_id == chapter.id, ChapterVersion.is_official == True)).first()  # noqa: E712
                source = (current.content if current else "")
                session.commit()  # 结束读事务，避免模型推理期间持有 WAL 读快照
                text = workflow.gateway.chat(workflow.roles.polish or workflow.roles.main,
                                             "你是小说编辑，只输出改写后的正文，不要多个方案或标题。",
                                             _conv_prefix(data) +
                                             f"仅改写这一章，保持事实与视角不变，长度相近：\n{source[:6000]}",
                                             temperature=0.6, num_ctx=8192)
                last = session.scalars(select(ChapterVersion).where(
                    ChapterVersion.chapter_id == chapter.id)
                    .order_by(ChapterVersion.version_number.desc())).first()
                version = ChapterVersion(chapter_id=chapter.id,
                                         version_number=(last.version_number if last else 0) + 1,
                                         content=text, is_official=False, word_count=_words(text))
                session.add(version)
                session.commit()
                _set_step(session, session_id, key, "done", f"第{n}章改写候选已生成")
                result["steps"].append({"key": key, "status": "done", "chapter_id": chapter.id,
                                        "version_id": version.id, "words": _words(text)})

            # 7) 一致性检查（不改正文）
            elif key == "checking":
                novel_id = data.get("novel_id")
                chapters = list(session.scalars(select(Chapter).join(Volume).where(
                    Volume.novel_id == novel_id).order_by(Volume.number, Chapter.number)).all())[:5]
                texts = []
                for ch in chapters:
                    cur = session.scalars(select(ChapterVersion).where(
                        ChapterVersion.chapter_id == ch.id).order_by(
                        ChapterVersion.version_number.desc())).first()
                    if cur:
                        texts.append({"title": ch.title, "content": (cur.content or "")[:1500]})
                ctx = build_story_context(session, novel_id)
                session.commit()  # 结束读事务，避免模型推理期间持有 WAL 读快照
                report = workflow.review(ctx,
                                         _conv_prefix(data) + json.dumps(texts, ensure_ascii=False)[:8000])
                result["review"] = report
                _set_step(session, session_id, key, "done", report[:500])
                result["steps"].append({"key": key, "status": "done", "chars": len(report)})

            # 8) 待确认（不写正式数据）
            elif key == "await_confirm":
                _set_step(session, session_id, key, "await_author",
                          "候选已生成，请在下方确认后应用")
                result["steps"].append({"key": key, "status": "await_author"})

            elif key == "load_context":
                novel_id = data.get("novel_id")
                if not novel_id:
                    raise ValueError("请先选择或创建作品")
                _set_step(session, session_id, key, "done", f"已读取作品 #{novel_id} 的设定与章节")
                result["steps"].append({"key": key, "status": "done"})

            else:
                _set_step(session, session_id, key, "skipped", "未实现步骤")

            if external_task_id:
                # 阶段完成后立即持久化进度与检查点（断点恢复依据）
                cur = next((s for s in (_cfg_get(session, session_id) or {}).get("plan") or []
                            if s.get("key") == key), None)
                _async_stage(session, external_task_id, key, step.get("stage") or key, plan)
                _async_checkpoint(session, external_task_id, key, cur or {"key": key})

        # 完成与取消竞态闭合：写 awaiting_author 之前再读一次权威控制状态。
        # 若作者在最后一步执行期间点了暂停/取消，不得覆盖为待确认。
        final_ctrl = _async_control(session, external_task_id) if external_task_id else "run"
        if final_ctrl in {"paused", "cancelled", "failed"}:
            data = _cfg_get(session, session_id) or {}
            data["status"] = final_ctrl
            _cfg_set(session, session_id, data)
            session.commit()
            return {"session_id": session_id, "status": final_ctrl,
                    "result": {"novel_id": data.get("novel_id"), "steps": result["steps"]}}

        data = _cfg_get(session, session_id) or {}
        data["status"] = "awaiting_author"
        data["result"] = result
        data["messages"].append({"role": "assistant",
                                 "text": "执行完成，候选内容已生成，请确认后应用。",
                                 "at": time.strftime("%H:%M:%S")})
        _cfg_set(session, session_id, data)
        if task is not None:
            _update_task(session, task_id, status="awaiting_author", stage="awaiting_author", output=result)
        session.commit()
        return {"session_id": session_id, "status": "awaiting_author", "result": result}

    except OllamaError as exc:
        session.rollback()
        data = _cfg_get(session, session_id) or {}
        data["status"] = "failed"
        data["error"] = f"模型执行失败：{exc}"[:1000]
        _cfg_set(session, session_id, data)
        if task is not None:
            _update_task(session, task_id, status="failed", stage="failed", error=str(exc))
        session.commit()
        return {"session_id": session_id, "status": "failed", "error": data["error"]}
    except Exception as exc:
        session.rollback()
        data = _cfg_get(session, session_id) or {}
        data["status"] = "failed"
        data["error"] = str(exc)[:1000]
        _cfg_set(session, session_id, data)
        if task is not None:
            _update_task(session, task_id, status="failed", stage="failed", error=str(exc))
        session.commit()
        return {"session_id": session_id, "status": "failed", "error": data["error"]}


def _auto_title(params: dict[str, Any], data: dict[str, Any]) -> str:
    genre = params.get("genre") or "小说"
    text = data["messages"][0]["text"]
    m = re.search(r"《([^》]{1,30})》", text)
    if m:
        return m.group(1)
    return f"AI {genre}创作 {time.strftime('%m%d-%H%M')}"


def _plan_size(params: dict[str, Any]) -> tuple[int, int]:
    length = params.get("length") or "medium"
    return {"short": (1, 3), "medium": (2, 6), "long": (3, 8)}.get(length, (2, 6))


def _parse_character_json(raw: str) -> dict[str, list[dict[str, str]]]:
    """解析模型返回的人物+关系 JSON；失败返回空结构（不阻塞、不伪造）。"""
    out: dict[str, list[dict[str, str]]] = {"characters": [], "relations": []}
    text = (raw or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return out
    try:
        obj = json.loads(text[start:end + 1])
    except ValueError:
        return out
    valid_roles = {"主角", "配角", "反派"}
    for entry in obj.get("characters") or []:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        desc = str(entry.get("description") or "").strip()
        if not name:
            continue
        role = str(entry.get("role") or "配角").strip()
        out["characters"].append({"name": name[:80],
                                  "role": role if role in valid_roles else "配角",
                                  "description": desc[:1200]})
    valid_rel = {"朋友", "敌对", "亲属", "师徒", "合作", "恋人", "利益", "关联"}
    for entry in obj.get("relations") or []:
        if not isinstance(entry, dict):
            continue
        source, target = str(entry.get("source") or "").strip(), str(entry.get("target") or "").strip()
        if not source or not target or source == target:
            continue
        rtype = str(entry.get("relation_type") or "关联").strip()
        out["relations"].append({"source": source[:80], "target": target[:80],
                                 "relation_type": rtype if rtype in valid_rel else "关联",
                                 "description": str(entry.get("description") or "").strip()[:600]})
    return out


def _parse_setting_items(raw: str) -> list[dict[str, Any]]:
    """解析模型返回的设定 JSON；失败时退化为空（不阻塞流程）。"""
    text = raw.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return []
    try:
        obj = json.loads(text[start:end + 1])
    except ValueError:
        return []
    items: list[dict[str, Any]] = []
    for key, kind in (("world", "世界观"), ("characters", "人物")):
        for entry in obj.get(key) or []:
            if not isinstance(entry, dict):
                continue
            title = str(entry.get("title") or "").strip()
            content = str(entry.get("content") or "").strip()
            if title and content:
                items.append({"title": f"{kind}：{title}"[:200], "content": content[:4000]})
    return items[:12]


def confirm_candidates(session: Session, session_id: str, *,
                       chapter_ids: list[int] | None = None,
                       knowledge_document_ids: list[int] | None = None) -> dict[str, Any]:
    """作者确认：把候选正文设为正式、候选知识转为正式。"""
    data = get_session(session, session_id)
    novel_id = data.get("novel_id")
    if not novel_id:
        raise ValueError("会话没有关联作品")
    published = []
    if chapter_ids:
        # 复用既有的作者确认发布逻辑（含本地作者授权作用域与部分唯一索引处理），
        # 避免手工翻转 is_official 触发“作者授权发布”保护触发器。
        from backend.app.services.novel.workflow import confirm_chapter_version
        for cid in chapter_ids:
            chapter = session.get(Chapter, cid)
            if chapter is None or chapter.novel_id != novel_id:
                continue
            latest = session.scalars(select(ChapterVersion).where(
                ChapterVersion.chapter_id == cid).order_by(
                ChapterVersion.version_number.desc())).first()
            if latest is None or latest.is_official:
                continue
            try:
                confirm_chapter_version(session, novel_id, cid, latest.id)
                published.append({"chapter_id": cid, "version_id": latest.id})
            except PermissionError:
                raise
            except (ValueError, RuntimeError):
                continue
    confirmed_knowledge = 0
    if knowledge_document_ids:
        from backend.app.db.db005_models import KnowledgeDocument
        for doc_id in knowledge_document_ids:
            doc = session.get(KnowledgeDocument, doc_id)
            if doc is None or doc.novel_id != novel_id or doc.scope_type != "novel":
                continue
            if doc.status != "candidate":
                continue
            doc.status = "indexed"
            confirmed_knowledge += 1
        session.commit()
    data["status"] = "succeeded"
    data["messages"].append({"role": "assistant",
                             "text": f"已应用：正文 {len(published)} 章、知识 {confirmed_knowledge} 条。",
                             "at": time.strftime("%H:%M:%S")})
    _cfg_set(session, session_id, data)
    task_id = data.get("task_id")
    if task_id:
        _update_task(session, task_id, status="succeeded", stage="done")
    session.commit()
    return {"session_id": session_id, "published": published,
            "knowledge_confirmed": confirmed_knowledge, "status": "succeeded"}


# ---------------- 服务端权威会话 / 多轮上下文 / 异步长任务 ----------------

DIALOG_ASYNC_TASK_TYPE = "dialog_async_run"


def _task_payload(task: GenerationTask) -> dict[str, Any]:
    value = getattr(task, "input_payload", None)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            value = {}
    return dict(value) if isinstance(value, dict) else {}


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _async_stage(session: Session, task_id: int, key: str, stage: str,
                 plan: list[dict[str, Any]]) -> None:
    """每步开始/完成时把真实进度写入 GenerationTask（最终状态来源）。"""
    task = session.get(GenerationTask, task_id)
    if task is None:
        return
    payload = _task_payload(task)
    payload["stage"] = stage
    payload["current_step"] = key
    payload["completed_steps"] = [s.get("key") for s in plan if s.get("status") == "done"]
    payload["total_steps"] = len(plan)
    # 仅在 status∈{pending,running} 时推进为 running；paused/cancelled/
    # awaiting_author/failed/succeeded 等终态一律不得被阶段进度写覆盖。
    if task.status in {"pending", "running"} and task.status != "running":
        task.status = "running"
    task.input_payload = json.dumps(payload, ensure_ascii=False)
    session.commit()


def _async_control(session: Session, task_id: int, *, wait_pause: bool = True,
                   max_wait_seconds: int = 1800) -> str:
    """读取作者控制指令；以 DB 为权威，pause 时阻塞等待直到恢复/取消。

    - status=='cancelled' → 立即返回 'cancelled'
    - status=='paused' 或 control=='pause' → 每 2s 重读，期间不得继续业务步骤；
      直到 resume（status 回 pending/running 且 control 清空）或 cancel
    - control=='cancel' → 落 cancelled 并返回
    pause 期间绝不把 control 置 None。
    """
    from backend.app.db.engine import SessionLocal as _SL

    def _read(sess, tid):
        task = sess.get(GenerationTask, tid)
        if task is None:
            return "cancelled", None, None
        # 强制以 DB 为权威，避免长驻 session 的过期 ORM 状态。
        sess.expire(task, ["status", "input_payload"])
        status = str(task.status or "")
        payload = _task_payload(task)
        return status, payload, task

    status, payload, task = _read(session, task_id)
    if status == "cancelled":
        return "cancelled"
    if status == "paused":
        if not wait_pause:
            return "paused"
        return _wait_for_resume(task_id, max_wait_seconds)
    ctrl = (payload or {}).get("control") if payload else None
    if ctrl == "cancel":
        return _mark_cancelled(session, task_id, task)
    if ctrl == "pause":
        if not wait_pause:
            return "paused"
        return _wait_for_resume(task_id, max_wait_seconds)
    if status in {"failed", "succeeded", "awaiting_author"}:
        return status
    return "run"


def _mark_cancelled(session: Session, task_id: int, task) -> str:
    from sqlalchemy import update as _update
    epoch = int(getattr(task, "lease_epoch", 0) or 0) if task is not None else 0
    session.execute(
        _update(GenerationTask).where(
            GenerationTask.id == task_id, GenerationTask.lease_epoch == epoch
        ).values(status="cancelled", lease_owner=None, lease_expiry=None)
    )
    session.commit()
    return "cancelled"


def _wait_for_resume(task_id: int, max_wait_seconds: int = 1800) -> str:
    """阻塞等待：pause 期间不返回可执行信号，直到 resume 或 cancel 或超时。"""
    from backend.app.db.engine import SessionLocal as _SL
    import time as _time
    deadline = _time.monotonic() + max_wait_seconds
    with _SL() as sess:
        while _time.monotonic() < deadline:
            task = sess.get(GenerationTask, task_id)
            if task is None:
                return "cancelled"
            sess.expire(task, ["status", "input_payload"])
            status = str(task.status or "")
            payload = _task_payload(task)
            ctrl = (payload or {}).get("control") if payload else None
            if status == "cancelled" or ctrl == "cancel":
                return "cancelled"
            if status in {"pending", "running"} and ctrl not in {"pause", "cancel"}:
                return "run"
            _time.sleep(2)
    return "cancelled"


def _async_checkpoint(session: Session, task_id: int, key: str, state: dict[str, Any]) -> None:
    """阶段完成后写幂等检查点（复用统一 generation_task_checkpoints 表）。"""
    from backend.app.db.db005_models import GenerationTaskCheckpoint
    from sqlalchemy import func
    cp_id = f"dialog-{key}"
    exists = session.scalar(select(func.count()).select_from(GenerationTaskCheckpoint).where(
        GenerationTaskCheckpoint.task_id == task_id,
        GenerationTaskCheckpoint.checkpoint_id == cp_id)) or 0
    if exists:
        return
    step = int(session.scalar(select(func.coalesce(func.max(GenerationTaskCheckpoint.step_no), -1) + 1)
                              .where(GenerationTaskCheckpoint.task_id == task_id)) or 0)
    session.add(GenerationTaskCheckpoint(
        task_id=task_id, checkpoint_id=cp_id, parent_checkpoint_id=None,
        step_no=step, state_json=json.dumps(state, ensure_ascii=False),
        metadata_json=json.dumps({"stage": key, "ts": time.strftime("%Y-%m-%d %H:%M:%S")},
                                ensure_ascii=False),
        created_at=time.strftime("%Y-%m-%d %H:%M:%S")))
    session.commit()


def list_sessions(session: Session, *, novel_id: int | None = None,
                  limit: int = 20) -> list[dict[str, Any]]:
    """服务端权威会话列表（可按作品隔离，刷新后恢复）。"""
    rows = session.scalars(select(SystemConfig).where(
        SystemConfig.namespace == DIALOG_NAMESPACE)).all()
    out: list[dict[str, Any]] = []
    for row in rows:
        try:
            d = json.loads(row.value_json)
        except (ValueError, TypeError):
            continue
        if novel_id is not None and d.get("novel_id") != novel_id:
            continue
        msgs = d.get("messages") or []
        out.append({
            "session_id": d.get("session_id"), "status": d.get("status"),
            "intent": d.get("intent"), "novel_id": d.get("novel_id"),
            "created_at": d.get("created_at"), "updated_at": d.get("updated_at") or _iso(getattr(row, "updated_at", None)),
            "message_count": len(msgs),
            "first_text": (msgs[0].get("text", "")[:80] if msgs else ""),
            "task_id": d.get("async_task_id") or d.get("task_id"),
            "plan": d.get("plan") or [],
        })
    out.sort(key=lambda x: x.get("updated_at") or "", reverse=True)
    return out[:max(1, min(limit, 100))]


def get_history(session: Session, session_id: str, *, offset: int = 0,
                limit: int = 50) -> dict[str, Any]:
    """历史消息分页（服务端权威，localStorage 仅作缓存）。"""
    d = get_session(session, session_id)
    msgs = d.get("messages") or []
    offset = max(0, offset)
    limit = max(1, min(limit, 200))
    return {"session_id": session_id, "novel_id": d.get("novel_id"),
            "status": d.get("status"), "total": len(msgs), "offset": offset, "limit": limit,
            "messages": msgs[offset:offset + limit], "has_more": offset + limit < len(msgs),
            "plan": d.get("plan") or [], "result": d.get("result")}


def build_conversation_context(data: dict[str, Any], *, max_turns: int = 8) -> str:
    """把多轮历史、已执行计划与结果摘要组装为可回填模型的上下文。"""
    lines: list[str] = []
    msgs = (data.get("messages") or [])[-max_turns * 2:]
    for m in msgs:
        role = "作者" if m.get("role") == "user" else "AI"
        lines.append(f"{role}：{str(m.get('text') or '').strip()[:400]}")
    plan = data.get("plan") or []
    done = [s.get("label") for s in plan if s.get("status") == "done"]
    pending = [s.get("label") for s in plan if s.get("status") not in ("done",)]
    if done:
        lines.append(f"已完成步骤：{'、'.join(str(x) for x in done)}")
    if pending:
        lines.append(f"待执行步骤：{'、'.join(str(x) for x in pending)}")
    result = data.get("result") or {}
    if result.get("novel_id"):
        lines.append(f"已创建作品 ID：{result['novel_id']}（继续使用，不要重复创建）")
    if result.get("outline"):
        lines.append(f"此前大纲摘要：{str(result['outline'])[:300]}")
    if data.get("error"):
        lines.append(f"此前失败原因：{str(data['error'])[:200]}")
    return "\n".join(lines)[:4000]


def _conv_prefix(data: dict[str, Any]) -> str:
    ctx = str(data.get("conversation_context") or "").strip()
    return f"【此前对话与作者要求】\n{ctx}\n\n" if ctx else ""


def _latest_user_text(data: dict[str, Any]) -> str:
    """当前轮用户原话（最后一条 role=user），多轮时不再误用首条消息。"""
    msgs = data.get("messages") or []
    for msg in reversed(msgs):
        if isinstance(msg, dict) and msg.get("role") == "user":
            return str(msg.get("text") or "")
    return str(msgs[0].get("text") or "") if msgs and isinstance(msgs[0], dict) else ""


def continue_message(session: Session, session_id: str, text: str) -> dict[str, Any]:
    """在既有会话上继续对话：回填多轮上下文，避免重复建作品。

    83631：与 start_message 使用同一套指代解析，避免多轮路径绕过实体绑定。
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("请输入你的创作需求")
    d = get_session(session, session_id)
    ctx = build_conversation_context(d)
    d["messages"].append({"role": "user", "text": text,
                          "at": time.strftime("%H:%M:%S")})
    has_novel = bool(d.get("novel_id"))
    intent = classify_intent(text, has_novel=has_novel)
    # 已有作品时，任何“写一本…”都应理解为在当前作品上继续，而非再建一部
    if intent["intent"] == "create_novel" and has_novel:
        intent = {"intent": "continue", "confidence": 0.6, "source": "context"}
    params = extract_params(text)
    # 83631：复用 start_message 的指代解析（真实实体 ID、会话上下文、跨作品隔离）
    ref = resolve_references(text, session, d)
    params["resolved_refs"] = ref["refs"]
    params["ref_note"] = ref["note"]
    ec = ref.get("entity_context") or {}
    if ec.get("novel_id"):
        d["entity_context"] = ec
    need = missing_info(intent["intent"], params)
    plan = [dict(s, status="pending") for s in PLAN_TEMPLATES[intent["intent"]]]
    d.update({"intent": intent["intent"], "intent_meta": intent, "params": params,
              "missing": need, "plan": plan,
              "conversation_context": ctx, "result": None, "error": None,
              "ref_resolution": {"resolved": ref["resolved"], "note": ref["note"],
                                 "refs": ref["refs"]}})
    # 83635：助手回复必须由本地真实模型产生，禁止 _reply_text 模板冒充/兜底。
    reply = chat_reply(session, session_id, d, text)
    d["status"] = "waiting_execute" if not reply["error"] else "error"
    if reply["error"]:
        d["error"] = f"本地模型调用失败：{reply['error']}"
    reply_text = reply["text"] if reply["text"] is not None else d["error"]
    d["messages"].append({"role": "assistant", "text": reply_text,
                          "at": time.strftime("%H:%M:%S")})
    _cfg_set(session, session_id, d)
    session.commit()
    result = {"session_id": session_id, "intent": intent["intent"], "confidence": intent["confidence"],
              "params": params, "missing": need, "plan": plan,
              "message": reply_text, "novel_id": d.get("novel_id"),
              "context_chars": len(ctx), "ref_resolution": d["ref_resolution"]}
    if reply["error"]:
        result["error"] = d["error"]
    return result


def enqueue_execute(session: Session, session_id: str) -> dict[str, Any]:
    """异步执行入口：只创建持久化任务并立即返回，真正执行由后台轮询器完成。"""
    d = get_session(session, session_id)
    if d.get("status") == "succeeded":
        raise ValueError("会话已完成，请发起新的创作需求")
    plan = d.get("plan") or []
    nid = d.get("novel_id")
    # GenerationTask.novel_id 外键非空：新建作品意图在排队前先同步创建轻量作品，
    # 并把 create_novel 步骤标记为 done，后台从下一步开始（幂等恢复）。
    if not nid and any(s.get("key") == "create_novel" for s in plan):
        title = _auto_title(d.get("params") or {}, d)
        novel = Novel(title=title, genre=(d.get("params") or {}).get("genre") or "",
                      synopsis=f"由 AI 对话创作：{str((d.get('messages') or [{}])[0].get('text', ''))[:120]}",
                      status="draft")
        session.add(novel)
        session.flush()
        nid = novel.id
        d["novel_id"] = nid
        for s in plan:
            if s.get("key") == "create_novel":
                s["status"] = "done"
                s["detail"] = f"作品 #{nid}《{title}》已创建（异步任务排队前）"
        d["result"] = {"novel_id": nid, "steps": [{"key": "create_novel", "status": "done", "novel_id": nid, "title": title}]}
    if not nid:
        raise ValueError("会话尚未关联作品，无法创建异步任务")
    existing = d.get("async_task_id")
    if existing:
        t = session.get(GenerationTask, existing)
        if t is not None and t.status in {"pending", "running", "paused", "awaiting_author"}:
            return {"task_id": existing, "session_id": session_id, "status": t.status,
                    "reused": True, "queued": False}
    task = GenerationTask(
        novel_id=nid, task_type=DIALOG_ASYNC_TASK_TYPE,
        idempotency_key=f"dialog-async-{session_id}-{uuid.uuid4().hex[:8]}",
        input_payload=json.dumps({
            "session_id": session_id, "intent": d.get("intent"), "control": None,
            "stage": "queued", "current_step": None,
            "completed_steps": [s.get("key") for s in plan if s.get("status") == "done"],
            "total_steps": len(plan),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, ensure_ascii=False),
        status="pending")
    session.add(task)
    session.commit()
    d["async_task_id"] = task.id
    d["task_id"] = task.id
    d["status"] = "queued"
    _cfg_set(session, session_id, d)
    session.commit()
    return {"task_id": task.id, "session_id": session_id, "status": "pending",
            "queued": True, "reused": False}


def task_detail(session: Session, task_id: int) -> dict[str, Any]:
    """统一任务状态（全局助手、AI 创作中心、任务中心共用同一份真实数据）。"""
    from backend.app.db.models import Novel as _Novel
    t = session.get(GenerationTask, task_id)
    if t is None:
        raise ValueError("任务不存在")
    p = _task_payload(t)
    steps: list[dict[str, Any]] = []
    result = None
    sid = p.get("session_id")
    if sid:
        d = _cfg_get(session, sid)
        if d:
            steps = [{"key": s.get("key"), "label": s.get("label"),
                      "status": s.get("status"), "stage": s.get("stage"),
                      "detail": s.get("detail")} for s in (d.get("plan") or [])]
            result = d.get("result")
    novel = session.get(_Novel, t.novel_id)
    return {
        "task_id": t.id, "session_id": sid, "novel_id": t.novel_id,
        "novel_title": novel.title if novel else None,
        "task_type": t.task_type, "status": t.status,
        "stage": p.get("stage"), "current_step": p.get("current_step"),
        "completed_steps": p.get("completed_steps") or [],
        "total_steps": p.get("total_steps"), "steps": steps,
        "error": t.error_text, "result": result,
        "created_at": _iso(getattr(t, "created_at", None)),
        "updated_at": _iso(getattr(t, "updated_at", None)),
        "attempt": getattr(t, "attempt_count", 0),
        "control": p.get("control"),
    }


def _clear_session_task(session: Session, session_id: str) -> None:
    """清除会话里已结束任务的关联 id，避免会话条继续渲染暂停/取消按钮。"""
    d = _cfg_get(session, session_id)
    if not d:
        return
    changed = False
    for key in ("async_task_id", "task_id"):
        if d.get(key) is not None:
            d[key] = None
            changed = True
    if changed:
        _cfg_set(session, session_id, d)


def get_session_task(session: Session, session_id: str) -> dict[str, Any] | None:
    d = get_session(session, session_id)
    tid = d.get("async_task_id") or d.get("task_id")
    if not tid:
        return None
    try:
        return task_detail(session, int(tid))
    except ValueError:
        return None


def control_task(session: Session, task_id: int, action: str) -> dict[str, Any]:
    """暂停 / 继续 / 取消 / 失败重试。

    只做合法状态转换，并把权威状态同步落到 GenerationTask.status；暂停/取消
    同时清除租约（CAS 谓词要求 owner+epoch+未过期），从而阻断在途 worker 提交。
    """
    t = session.get(GenerationTask, task_id)
    if t is None:
        raise ValueError("任务不存在")
    current = str(t.status or "")
    p = _task_payload(t)
    sid = p.get("session_id")

    def _illegal() -> ValueError:
        return ValueError(f"当前状态不支持 {action}（当前={current}）")

    if action == "pause":
        if current not in {"pending", "running"}:
            raise _illegal()
        p["control"] = "pause"
        t.status = "paused"
        t.lease_owner = None
        t.lease_expiry = None
    elif action == "cancel":
        if current not in {"pending", "running", "paused", "awaiting_author"}:
            raise _illegal()
        p["control"] = "cancel"
        t.status = "cancelled"
        t.lease_owner = None
        t.lease_expiry = None
    elif action == "resume":
        if current != "paused":
            raise _illegal()
        p["control"] = None
        t.status = "pending"
        t.lease_owner = None
        t.lease_expiry = None
        t.error_text = None
    elif action == "retry":
        if current not in {"failed", "cancelled"}:
            raise _illegal()
        p["control"] = None
        t.status = "pending"
        t.lease_owner = None
        t.lease_expiry = None
        t.error_text = None
        t.output_text = None
        # 清除旧 plan 的 done 标记，确保 retry 真正重新执行每一步。
        if sid:
            d = _cfg_get(session, sid)
            if d:
                for step in (d.get("plan") or []):
                    if isinstance(step, dict):
                        step["status"] = "pending"
                d["result"] = None
                d["error"] = None
                _cfg_set(session, sid, d)
    else:
        raise ValueError("不支持的操作：仅支持 pause/resume/cancel/retry")

    t.input_payload = json.dumps(p, ensure_ascii=False)
    session.commit()
    # 同步会话状态，保证双入口一致；取消的终态清除会话任务关联。
    if sid:
        d = _cfg_get(session, sid) or {}
        d["status"] = {"pause": "paused", "cancel": "cancelled",
                       "resume": "queued", "retry": "queued"}.get(action, d.get("status"))
        if action == "cancel":
            d["async_task_id"] = None
            d["task_id"] = None
        _cfg_set(session, sid, d)
        session.commit()
    return task_detail(session, task_id)