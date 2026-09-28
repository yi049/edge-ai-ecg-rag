# 🫀 Edge AI for ECG Signal Analysis: Domain-Specific RAG & Knowledge Synthesis System

> 結合醫學級心電訊號分析、邊緣裝置模型壓縮與增量式檢索增強生成（RAG）之端到端技術知識庫

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![VectorDB](https://img.shields.io/badge/ChromaDB-Persistent-green.svg)](https://www.trychroma.com/)
[![Embeddings](https://img.shields.io/badge/SentenceTransformers-MiniLM-orange.svg)](https://sbert.net/)
[![Reranker](https://img.shields.io/badge/CrossEncoder-MS--MARCO-red.svg)](https://www.sbert.net/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

---

## Overview

將深度學習模型部署於極度受限的微控制器（MCU，如 STM32、nRF52840）是智慧醫療（IoMT）的核心痛點。

本專案以 **心電圖（ECG）訊號分析** 、 **邊緣人工智慧模型輕量化** 為核心，建構一套端到端 RAG 領域知識系統。

### 設計目標


| 設計目標      | 實作方式                      |
| --------- | ------------------------- |
| 高效率     | 增量式 Hash Indexing         |
| 高相關性   | Embedding + Cross-Encoder |
| 可追溯性   | Source Attribution        |
| 領域知識整合 | RAG + Skill Synthesis     |


---

## 系統架構

```mermaid
flowchart TD

    subgraph Ingestion["1. 增量資料攝取<br/>Incremental Ingestion"]
        A["原始文獻<br/>PDF / MD / TXT"]
        --> B["文本清洗<br/>& PII 去識別化"]
        --> C["文檔切分"]
        --> D["檔案與 Chunk 級別<br/>MD5 雙重雜湊比對"]
    end

    subgraph Indexing["2. 向量化索引<br/>ChromaDB"]
        D
        --> E["MiniLM 多語言<br/>向量嵌入<br/>L2 正規化"]
        --> F[("ChromaDB")]
    end

    subgraph Retrieval["3. 二階段檢索與重排序"]
        G["使用者查詢"]
        --> H["Cosine 相似度初篩"]

        F --> H

        H
        --> I["Cross-Encoder 重排序 (Top-K)<br/>ms-marco-MiniLM-L-6-v2"]

        I
        --> J["結構化 Prompt 組裝"]
    end

    subgraph Generation["4. 生成&白皮書合成<br/>Synthesis"]
        J
        --> K["OpenAI / Gemini / 本地模型"]

        K
        --> L["終端交談式問答"]

        K
        --> M["一鍵知識合成引擎<br/>skill_builder.py<br/>→ skill.md"]
    end
```

---

## Key Technical Highlights

### 1.增量式雜湊索引
透過 File Signature、 Chunk Hash 雙重指紋，僅對新增或異動文檔重新 Embedding，大幅節省向量運算資源。

### 2.生醫文檔感知分塊 
針對 Survey、Clinical Signal 與 Engineering 論文自適應調整切分，並搭配 15% Overlap 防止 R-peak 偵測與濾波演算法在切分邊界語義斷裂。

### 3.二階段混合檢索
以 MiniLM 餘弦相似度進行快速候選初篩，再經由 Cross-Encoder 逐句交叉評估語意相關性，有效消除生醫術語檢索偏離。

### 4.自動化領域白皮書合成 (Skill Synthesis Engine)
內建自動化萃取工具 skill_builder.py，預設執行問答，自動生成萬字規模之技術白皮書 skill.md。

---

## 📂 專案目錄結構

```text
edge-ai-ecg-rag/
├── data/
│   ├── raw/                 # 存放原始文獻與規範文件 (.pdf, .md, .txt)
│   └── processed/           # 清洗後純文本與增量雜湊紀錄
├── chroma_db/               # 持久化向量資料庫
├── data_update.py           # 檔案清洗、增量 Hash 比對與向量索引建置
├── rag_query.py             # 支援 Reranking 與多輪記憶的 CLI 檢索介面
├── skill_builder.py         # 領域知識自動萃取與合成模組
├── skill.md                 # 系統自動生成的邊緣 AI 醫資專業知識白皮書
├── requirements.txt         # 相依套件清單
├── .env.example             # 環境變數範本 (遮蔽 API Key)
├── .gitignore               # 忽略快取與虛擬環境
└── README.md                # 專案主說明文件
```

---

## 開始

### 1. 環境安裝

```bash
git clone [https://github.com/yi049/edge-ai-ecg-rag.git](https://github.com/yi049/edge-ai-ecg-rag.git)
cd edge-ai-ecg-rag

# 建立並啟動虛擬環境 (Python 3.10+)
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 安裝相依套件
pip install -r requirements.txt

# 設定環境變數
cp .env.example .env
# 請編輯 .env 填入 LITELLM_API_KEY 與 LITELLM_BASE_URL
```

---

## 執行

```bash
# ① 構建向量資料庫 (初次建置加入 --rebuild，後續執行則為增量更新)
python data_update.py --rebuild

# ② 單次檢索測試 (啟用 Cross-Encoder 重排序)
python rag_query.py --query "STM32 Cortex-M 系列執行 ECG 推論的平均延遲是多少？"

# ③ 啟動交談式問答 (支援最近 3 輪歷史對話記憶)
python rag_query.py

# ④ 一鍵萃取並合成領域技術白皮書
python skill_builder.py --output skill.md
```

---

## Technology Stack

| 類別                   | 技術                         |
| -------------------- | -------------------------- |
| Programming Language | Python 3.10+               |
| Vector Database      | ChromaDB                   |
| Embedding            | SentenceTransformers       |
| Embedding Model      | MiniLM                     |
| Reranker             | Cross-Encoder              |
| Reranker Model       | `ms-marco-MiniLM-L-6-v2`   |
| LLM Abstraction      | LiteLLM                    |
| Knowledge Retrieval  | RAG                        |
| Document Processing  | PDF / Markdown / TXT       |
| Hashing              | MD5                        |
| Environment          | Python Virtual Environment |
| Knowledge Synthesis  | `skill_builder.py`         |

---

## RAG Pipeline

```text
                    ┌──────────────────┐
                    │   User Query     │
                    └────────┬─────────┘
                             │
                             ▼
                 ┌─────────────────────┐
                 │ MiniLM Embedding    │
                 └─────────┬───────────┘
                           │
                           ▼
                 ┌─────────────────────┐
                 │ ChromaDB Retrieval  │
                 │   Top-3K Candidates │
                 └─────────┬───────────┘
                           │
                           ▼
                 ┌─────────────────────┐
                 │ Cross-Encoder       │
                 │     Reranking       │
                 └─────────┬───────────┘
                           │
                           ▼
                 ┌─────────────────────┐
                 │ Context Assembly    │
                 │ + Source Attribution│
                 └─────────┬───────────┘
                           │
                           ▼
                 ┌─────────────────────┐
                 │     LiteLLM         │
                 └─────────┬───────────┘
                           │
                           ▼
                 ┌─────────────────────┐
                 │ Domain-specific LLM │
                 └─────────┬───────────┘
                           │
                           ▼
             ┌──────────────────────────────┐
             │ Answer + Source Attribution │
             └──────────────────────────────┘
```

---
