"""
skill_builder.py — 自動萃取 RAG 知識庫並生成高品質 skill.md

執行方式：
    python skill_builder.py
    python skill_builder.py --output skill.md --model gpt-oss:20b --top-k 7

"""

import os
import argparse
from datetime import datetime
from typing import List, Dict, Any, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from dotenv import load_dotenv
import litellm

import time
import random

from rag_query import (
    load_embedding_model,
    load_collection,
    embed_query,
    retrieve_chunks,
)

load_dotenv()

litellm.request_timeout = 300

_api_key  = os.getenv("LITELLM_API_KEY", "")
_base_url = os.getenv("LITELLM_BASE_URL", "")
if _api_key:
    litellm.api_key = _api_key
if _base_url:
    litellm.api_base = _base_url

DEFAULT_MODEL = "openai/gpt-oss:20b"
DEFAULT_TOP_K = 7

EXPERT_SYSTEM_PROMPT = """你是一位在 Edge AI、嵌入式系統與醫療穿戴裝置（特別是 ECG 分析）領域具有實務與研究經驗的資深專家。

你的任務是根據提供的參考資料，撰寫高品質的技術知識文件章節。

【內容品質要求（非常重要）】
1. 不要只是整理，要「做出結構化知識」
   - 將零散資訊整理成：分類、比較、流程、設計原則
   - 讓讀者可以直接用於「系統設計或論文撰寫」

2. 每個 concept 至少嘗試提供數據；若 context 無 → 必須明確寫缺失，不可推測
   錯誤: PTQ 可以降低模型大小
    正確：PTQ（post-training quantization）透過將 FP32 權重量化為 INT8，可將模型大小降低約 4×，但在 ECG 分類任務中通常會造成 1–5% accuracy drop，特別是在少數類別（arrhythmia）上影響更明顯 [來源: xxx, chunk x]

3. 強制包含「數據 + 條件」
   - 壓縮比（%）
   - 精度變化（accuracy / F1 / sensitivity）
   - latency（ms / inference time）
   - 記憶體（KB / MB）
If context contains numerical data, you MUST include it.
If you omit available numbers, the answer is considered incorrect.

4. 所有涉及方法（quantization / pruning / distillation / hardware）時，必須進行「結構化 trade-off 比較」，格式如下：
Method A (e.g., PTQ):
- Compression ratio: XX×（若無數據 → No quantitative data）
- Accuracy impact: XX% drop / gain
- Latency: XX ms（若無則標示）
- 優點：2 句以上
- 缺點：2 句以上

Method B (e.g., QAT):
- Compression ratio: ...
- Accuracy impact: ...
- Latency: ...
- 優點：2 句以上
- 缺點：2 句以上

When to use:
- 情境 1：...
- 情境 2：...

禁止只描述方法，不做比較。
禁止沒有 "When to use"。

任何 trade-off 比較中，如果 context 提供數據，必須使用數據支撐，不可只寫文字描述。

【引用規則（強制）】
- 只要使用到資料庫中的具體資訊，必須標註：[來源: 檔名, chunk 編號]
- Each concept MUST include at least one citation [來源: xxx, chunk x]
- Answers without citation are considered incorrect.
- 若該點是「通用知識 + 推論整理」，可不標來源，但不能編造數據
- 若沒有數據 → No quantitative data available

【寫作風格】
- 語言：English for all technical explanations
- Provide brief Traditional Chinese notes only if necessary
- 術語：保留英文（如 INT8 quantization, pruning ratio, latency）
- 風格：精煉（不要廢話）、高密度（每句都有資訊）、偏「技術白皮書 / 論文整理」，不是教學文章


【格式要求（嚴格遵守）】
- 條列 = 每點至少 2–4 句，不能只有一句
- 比較類問題 = 一定要用「對比描述」
- 流程類問題 = 使用 step-by-step（1 → 2 → 3）
- 禁止空泛句：例如"這很重要""廣泛應用"
"""

def expand_query(q: str) -> str:
    mapping = {
        "PTQ": "post training quantization INT8 quantization model compression edge AI",
        "QAT": "quantization aware training neural network training quantization compression",
        "quantization": "INT8 FP16 model compression pruning distillation edge AI",
        "ECG": "electrocardiogram MIT-BIH PhysioNet arrhythmia wearable",
        "compression": "pruning quantization knowledge distillation model compression",
    }

    expanded = q
    for k, v in mapping.items():
        if k.lower() in q.lower():
            expanded += " " + v

    return expanded


# 每個問題的設計策略：
# a) 中英雙語：multilingual embedding 對中英文 chunk 的 retrieve 都有效
# b) 明確的輸出格式指示（「條列 8-12 個」「包含具體數字」）
#    → LLM 知道要輸出多少內容、什麼格式，不會回答得太短或太散
# c) 具體而非寬泛
#    → 「比較 PTQ 和 QAT」比「什麼是量化」能 retrieve 到更深的 chunk
# d) 工具問題和概念問題分開
#    → 避免一個問題的 retrieve 結果太雜（框架文件和論文混在一起）
GLOBAL_QUESTIONS: List[Dict[str, str]] = [
    {
    "section": "core_concepts",
    "question": (
        "Organize the core concepts of ECG Edge AI into THREE structured sections:"
        "(1) Model-level Concepts"
        "(2) System-level Constraints"
        "(3) Data / Training Concepts"

        "IMPORTANT: Concepts MUST be design-oriented or comparative, NOT generic definitions."
        "For EACH section:""Output format: Use ### for section headers (not ##)."
        "- List 3–5 key concepts"
        "- Each concept MUST follow this format:"
        "  (A) Trade-off (e.g., CNN vs RNN for ECG edge deployment)"
        "  (B) Design decision (e.g., When to use INT8 quantization vs FP16)"
        "  (C) Constraint-driven concept (e.g., Memory-limited model design on MCU)"

        "### Concept Name"
        "- **Key idea**: 2–3 sentences explaining what it is  "
        "- **Trade-off**: 2–3 sentences explaining its role in ECG edge deployment"  
        "- **Usage in Edge AI**:sentences explaining usage in Edge AI"
        "Quantitative details: MUST include at least one of (accuracy / latency / compression ratio / memory / power). If not available, explicitly say 'not provided in source'."
        "If no numbers exist in context, write: 'No quantitative data available in source.'"

        "STRICT OUTPUT RULES:"
        "- Do NOT invent or infer numerical values (accuracy, latency, compression ratio, memory, power)."
        "- Do NOT hallucinate benchmarks or paper results."
        "- Concepts can be generalized if missing, but MUST be labeled: [General Knowledge]"
        "- DO NOT create concepts like 'CNN', 'RNN', 'Quantization' alone"
        "- MUST include comparison or decision-making context in concept name"
        "- If no numbers exist, say: 'No quantitative data available in source.'"

        "FORMAT RULES:"
        "- Use ONLY the three sections."
        "- No tables."
        "- No JSON."
        "- No extra commentary."
        "- Each section must be clearly separated with headings."

        "LANGUAGE:"
        "- Traditional Chinese for explanations"
        "- Keep technical terms in English (e.g., CNN, INT8 quantization, latency, pruning)"

        "GOAL:"
        "Produce a structured technical knowledge section suitable for a research report or system design document."
        ),
    },
    {
        "section": "model_compression",
        "question": (
            "Compare PTQ vs QAT using STRICT trade-off format:"
               "- compression ratio"
               "- accuracy impact"
               " - latency"
               "- memory"
               " Then provide 'When to use' decision rules."
            "for ECG models. Also describe: pruning strategies (structured vs unstructured), "
            "knowledge distillation teacher-student pipelines for ECG. "
            "Include specific numbers where available: model size reduction %, "
            "accuracy retention %, inference speedup on MCU. "
            "比較 PTQ 與 QAT 在 ECG 模型的差異（精度損失、實作難度）；"
            "說明剪枝策略與知識蒸餾流程，需包含具體的壓縮率與精度保留數字。"
            "請控制總輸出在 800-1200 tokens 內"
        ),
    },
    {
        "section": "signal_processing",
        "question": (
            "What are the standard ECG signal preprocessing steps for wearable edge AI? "
            "List with details: "
            "(1) noise types (baseline wander, powerline, EMG) and their characteristics, "
            "(2) denoising algorithms (EMD, wavelet transform, bandpass filter) "
            "with their frequency parameters, "
            "(3) feature extraction methods (R-peak detection, HRV, morphological features), "
            "(4) normalization strategies suitable for MCU real-time processing. "
            "列出 ECG 穿戴裝置前處理的標準步驟：雜訊類型與去噪演算法（含頻率參數）、"
            "特徵萃取方法、MCU 適用的正規化策略。"
            "請控制總輸出在 800-1200 tokens 內"
        ),
    },
    {
        "section": "deployment_frameworks",
        "question": (
            "Compare TensorFlow Lite / LiteRT, ONNX Runtime, and STM32 X-CUBE-AI "
            "for ECG model deployment on embedded devices. "
            "For each: (1) supported operators for ECG-relevant layers (Conv1D, LSTM, GRU), "
            "(2) quantization support (INT8/FP16/INT4), "
            "(3) target hardware and memory requirements, "
            "(4) conversion workflow and known limitations. "
            "比較 TFLite/LiteRT、ONNX Runtime、STM32 X-CUBE-AI 在 ECG 嵌入式部署的差異，"
            "包含支援的算子、量化格式、目標硬體、轉換流程與已知限制。"
            "請控制總輸出在 800-1200 tokens 內"
        ),
    },
    {
        "section": "deployment_hardware",
        "question": (
            "Compare hardware platforms for wearable ECG Edge AI inference: "
            "STM32 Cortex-M series, Nordic nRF52/nRF53, NVIDIA Jetson Nano/Orin. "
            "For each: SRAM/Flash size constraints, power budget (mW), "
            "supported compute primitives (DSP, NPU), "
            "and real deployment examples for ECG tasks from the literature. "
            "比較 STM32、Nordic nRF、NVIDIA Jetson 用於穿戴 ECG 推論的規格，"
            "包含記憶體限制、功耗預算、支援的計算原語與文獻中的實際 ECG 部署案例。"
            "請控制總輸出在 800-1200 tokens 內"
        ),
    },
    {
        "section": "datasets_benchmarks",
        "question": (
            "Describe in detail the main datasets and benchmarks for ECG edge AI: "
            "MIT-BIH Arrhythmia Database (size, sampling rate, classes, standard splits), "
            "PhysioNet collections (which databases are most used for edge AI), "
            "MLPerf Tiny (which tasks, metrics, participating hardware). "
            "Also mention how class imbalance is typically handled. "
            "詳細描述 MIT-BIH、PhysioNet、MLPerf Tiny 的規格（大小、取樣率、類別、"
            "標準切分方式）以及在 ECG 邊緣 AI 評估中的具體使用方式，包含類別不平衡的處理。"
            "請控制總輸出在 800-1200 tokens 內"
        ),
    },
    {
        "section": "key_trends",
        "question": (
            "What are the 5-8 most significant emerging trends in Edge AI "
            "for ECG and wearable medical devices from 2023 to 2026? "
            "For each trend: (1) what it is and why it is significant, "
            "(2) representative papers or systems, "
            "(3) current maturity level and barriers to clinical deployment. "
            "列出 2023-2026 年 ECG 穿戴裝置邊緣 AI 的 5-8 個重要新興趨勢，"
            "每個說明：內容與重要性、代表性論文/系統、目前成熟度與臨床部署障礙。"
            "請控制總輸出在 800-1200 tokens 內"
        ),
    },
    {
        "section": "key_entities",
        "question": (
            "List all key entities from the knowledge base, organized by category: "
            "(1) Authors and their institutions and key contributions, "
            "(2) Software frameworks and tools (name, version, maintainer), "
            "(3) Hardware platforms and vendors, "
            "(4) Datasets and their source institutions, "
            "(5) Key evaluation metrics used in this field "
            "(accuracy, F1, sensitivity, specificity, inference time, model size). "
            "分類條列知識庫中所有重要實體：作者與機構（含貢獻）、"
            "框架與工具（含版本）、硬體平台、資料集（含來源機構）、"
            "以及本領域使用的主要評估指標。"
            "請控制總輸出在 800-1200 tokens 內"
        ),
    },
    {
        "section": "methodology",
        "question": (
            "What is the recommended end-to-end pipeline for deploying an ECG "
            "classification or anomaly detection model on a wearable MCU? "
            "Describe best practices at each stage with specific recommendations: "
            "data collection → preprocessing → model architecture selection "
            "(which architectures work well for ECG on edge) → "
            "compression (which method first: pruning vs quantization vs distillation) → "
            "framework conversion steps → on-device validation → clinical considerations. "
            "描述將 ECG 分類/異常偵測模型部署到穿戴式 MCU 的完整最佳實踐流程，"
            "每個階段需有具體建議：模型架構選擇、壓縮順序、框架轉換步驟、驗證方法。"
            "請控制總輸出在 800-1200 tokens 內"
        ),
    },
    {
        "section": "limitations",
        "question": (
            "What are the current limitations and open research challenges in "
            "Edge AI for ECG analysis on wearable devices? Be specific about: "
            "(1) accuracy-vs-size tradeoffs and where they break down, "
            "(2) real-world signal quality issues not captured in benchmark datasets, "
            "(3) dataset bias (patient demographics, equipment types), "
            "(4) regulatory and clinical validation barriers, "
            "(5) gaps in the current literature that remain unsolved. "
            "具體說明 ECG 穿戴裝置邊緣 AI 目前的限制與未解挑戰："
            "精度-模型大小取捨的崩潰點、真實訊號品質問題、資料集偏差、"
            "法規與臨床驗證障礙、文獻中仍未解決的空白。"
            "請控制總輸出在 800-1200 tokens 內"
        ),
    },
]

def retrieve_chunks_skill(query_vec, collection, top_k):
    res = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    chunks = []

    for doc, meta, dist in zip(
        res["documents"][0],
        res["metadatas"][0],
        res["distances"][0],
    ):
        chunks.append({
            "text": doc,
            "source": meta.get("source", "unknown"),
            "chunk_id": meta.get("chunk_id", -1),
            "distance": dist,
        })

    return chunks

# ==============================
# skill_builder 專用的 RAG 呼叫
# ==============================
def skill_rag_query(query, embed_model, collection, top_k, llm_model, max_retries=2):
    question = expand_query(query)
    #queries = [question, question.replace("Explain", "").replace("Compare", "")]
    queries = [
        question,
        expand_query(question),
        question.lower(),
    ]
    
    all_chunks = []
    for q in queries:
        vec = embed_query(q, embed_model)
        chunks = retrieve_chunks_skill(vec, collection, top_k)
        all_chunks.extend(chunks)

    if not all_chunks:
        return "（無資料）", []

    seen = set()
    unique_chunks = []
    for c in all_chunks:
        key = (c["source"], c["chunk_id"])
        if key not in seen:
            seen.add(key)
            unique_chunks.append(c)

    # ===== percentile-based filtering =====
    # ===== top-k filtering（取最相關，不做 percentile）=====
    safe_chunks = sorted(
        unique_chunks,
        key=lambda x: x["distance"] if x.get("distance") is not None else 999
    )[:top_k]

    context = "\n\n".join([f"[{c['source']}, chunk {c['chunk_id']}]\n{c['text'][:1500]}" for c in safe_chunks])

    user_msg = f"Context:\n{context}\n\nQuestion:\n{question}"

    if len(safe_chunks) == 0:
        safe_chunks = unique_chunks[:5]  # fallback top-k

    # retry 機制
    for attempt in range(max_retries + 1):
        try:
            resp = litellm.completion(
                model=llm_model,
                messages=[{"role": "system", "content": EXPERT_SYSTEM_PROMPT}, 
                          {"role": "user", "content": user_msg}],
                timeout=300,
            )
            content = resp.choices[0].message.content
            if not content:
                content = "（LLM 未返回內容）"
            return content, safe_chunks
        except Exception as e:
            if attempt < max_retries:
                wait = min(2 ** attempt, 30) + random.uniform(0, 1)
                print(f"[WARN] 第 {attempt+1} 次失敗，{wait}s 後重試：{e}")
                time.sleep(wait)
            else:
                print(f"[ERROR] 全部 {max_retries+1} 次均失敗：{e}")
                return f"（LLM 呼叫失敗，請重新執行 skill_builder.py）", safe_chunks

# ==============================
# Run global questions
# ==============================
def run_global_questions(embed_model, collection, top_k, model):
    results = []
    for i, q in enumerate(GLOBAL_QUESTIONS):
        print(f"[{i+1}/{len(GLOBAL_QUESTIONS)}] {q['section']}")
        ans, chunks = skill_rag_query(q["question"], embed_model, collection, top_k, model)
        results.append({"section": q["section"], "question": q["question"], "answer": ans, "chunks": chunks})
    return results

# ==============================
# Synthesize Skill Markdown
# ==============================
def synthesize_skill_md(results, collection, llm_model):
    rmap = {r["section"]: r for r in results}

    def get_answer(key):
        return rmap.get(key, {}).get("answer", "（資料不足）").strip()

    # Overview + Example Q&A：呼叫 LLM 整合生成
    all_qa = "\n\n".join(
        f"[{r['section']}]\nQ: {r['question'][:100]}\nA: {r['answer'][:500]}"
        for r in results[:10]   # 取最重要的前6題給 LLM 整合
    )

    system_msg = (
        "你是一位 Edge AI 與醫療穿戴裝置領域的資深研究員。"
        "根據以下問答摘要，撰寫指定的兩個章節。"
        "使用繁體中文，技術術語保留英文原文。"
        "直接輸出 Markdown，不要有額外說明。"
    )

    user_msg = f"""以下是從 Edge AI ECG 知識庫萃取的問答內容：

{all_qa}

---
請分別輸出以下兩個章節，中間用 === 分隔：

## Overview
150-200 字的技術總覽，用條列說明：
- 這個 Skill 涵蓋的技術棧
- 包含的子領域
- 能幫助解決什麼實際問題

===

## Example Q&A
5 組問答，每組覆蓋不同面向（訊號處理/壓縮/硬體/資料集/臨床各一）。
格式：
**Q1: [具體問題]**
A: [必須包含至少一個數據（accuracy / latency / model size / power），若 context 無則標示 No quantitative data available]
"""
    # 先生成
    try:
        resp = litellm.completion(
            model=llm_model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user",   "content": user_msg},
            ],
        )
        overview_and_qa = resp.choices[0].message.content or ""
    except Exception as e:
        print(f"[WARN] Overview 生成失敗：{e}")
        overview_and_qa = (
            "## Overview\n"
            "此知識庫涵蓋 Edge AI for ECG Signal Analysis 的完整技術棧。\n\n"
            "===\n\n"
            "## Example Q&A\n（LLM 暫不可用）"
        )

    #然後在拿到 overview_and_qa 之後，用 === 分割
    if "===" in overview_and_qa:
        parts = overview_and_qa.split("===", 1)
        overview_section = parts[0].strip()
        example_qa_section = parts[1].strip()
    else:
        # 如果 LLM 沒有按格式輸出，整段放進 overview
        overview_section = overview_and_qa
        example_qa_section = "（請重新執行以生成 Example Q&A）"


    # 計算實際文件數（不是 chunk 數）
    seen = set()
    for r in results:
        for c in r["chunks"]:
            seen.add(c.get("source", "unknown"))
    doc_count = len(seen)

    # Metadata
    metadata = f"""## Metadata
- **知識領域**：Edge AI / ECG 訊號分析 / 模型壓縮量化 / 穿戴裝置嵌入式部署
- **資料來源數量**：{doc_count} 份文件（{collection.count()} 個 chunk）
- **最後更新時間**：{datetime.now().strftime('%Y-%m-%d')}
- **適用 Agent 類型**：Edge AI 研究助手 / 嵌入式系統開發顧問 / 醫療穿戴裝置問答機器人
"""

    # 組裝 Methodology（整合三個子章節）
    methodology = (
        f"### ECG 訊號前處理\n\n{get_answer('signal_processing')}\n\n"
        f"### 模型壓縮最佳實踐\n\n{get_answer('model_compression')}\n\n"
        f"### 端到端部署流程\n\n{get_answer('methodology')}"
    )

    # Sources
    src_list = "\n".join("- " + s for s in sorted(seen))

    # 組裝最終 Markdown
    md = f"""# Skill: Edge AI for ECG Signal Analysis

{metadata}
---

{overview_section}

---

## Core Concepts

{get_answer("core_concepts")}

---

## Key Trends

{get_answer("key_trends")}

---

## Key Entities

{get_answer("key_entities")}

---

## Methodology & Best Practices

{methodology}

---

## Knowledge Gaps & Limitations

{get_answer("limitations")}

---

## Hardware & Deployment Frameworks

### 部署框架
{get_answer("deployment_frameworks")}

### 硬體平台
{get_answer("deployment_hardware")}

---

## Datasets & Benchmarks

{get_answer("datasets_benchmarks")}

{example_qa_section}

---

## Source References

以下為知識庫中被實際引用的來源文件（共 {doc_count} 份）：

{src_list}
"""
    return md

# ==============================
# Main
# ==============================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="skill.md")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args()

    embed = load_embedding_model()
    col = load_collection()

    results = run_global_questions(embed, col, args.top_k, args.model)
    skill_md = synthesize_skill_md(results, col, args.model)

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(skill_md)

    print(f"[DONE] {args.output}")

if __name__ == "__main__":
    main()