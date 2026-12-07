import os
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
import faiss
from ollama import ChatResponse, chat
import json
from openai import OpenAI

def llm_chat(prompt, model='qwen3:8b'):
    if model in ['gpt-3.5-turbo', 'gpt-4']:
        openai_client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.chatanywhere.tech")
        )
        response = openai_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=4096,
            temperature=0.7,
        )
        return response.choices[0].message.content.strip()
    
    elif model in ['qwen2.5:14b', 'qwen3:8b', 'qwen3:14b']:
        response: ChatResponse = chat(model=model, messages=[
            {
                'role': 'user',
                'content': prompt,
                'format': 'json',
            },
            ])
        return response['message']['content']

def load_json(json_str:str):
    try:
        json_data = json.loads(json_str)
    except:
        json_data = json_str
    return json_data


# ==============================
# 配置路径
# ==============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT_DIR = os.path.join(BASE_DIR, "code_ACL", "classical_texts", "ch")
CATALOGUE_DIR = os.path.join(BASE_DIR, "code_ACL", "catalogue")
OUTPUT_DIR = os.path.join(BASE_DIR, "code_ACL", "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

from typing import List, Tuple

# 配置
MAX_CHUNK_SIZE = 4000      # LLM 最大输入的安全上限（留余量）
OVERLAP = 200              # 块之间重叠，避免切断句子

def split_text_into_chunks(text: str, max_len: int = MAX_CHUNK_SIZE, overlap: int = OVERLAP) -> List[str]:
    """按字符切分，尽量在句号/换行处断开"""
    if len(text) <= max_len:
        return [text]
    
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_len
        if end >= len(text):
            chunks.append(text[start:])
            break
        # 尽量在标点后断开
        cut_point = end
        for i in range(end, start + max_len - 500, -1):  # 向前找500字符内
            if text[i] in "。！？；\n":
                cut_point = i + 1
                break
        chunk = text[start:cut_point].strip()
        if chunk:
            chunks.append(chunk)
        start = cut_point - overlap  # 重叠部分
    return chunks

def summarize_long_text(text: str) -> Tuple[str, List[str]]:
    """
    对长文本生成摘要和名言（支持超长输入）
    返回: (最终摘要, 精选名言列表)
    """
    chunks = split_text_into_chunks(text)
    
    if len(chunks) == 1:
        # 短文本直接处理
        summary = call_llm_single_summary(chunks[0])
        quotes = call_llm_extract_quotes(chunks[0], num=3)
        return summary, quotes

    # Step 1: 并行处理每个块（可加 tqdm）
    block_summaries = []
    all_quotes = []
    for chunk in chunks:
        s = call_llm_single_summary(chunk)
        q = call_llm_extract_quotes(chunk, num=2)
        block_summaries.append(s)
        all_quotes.extend(q)

    # Step 2: 聚合块摘要 → 中间摘要
    combined_summaries = "\n".join(block_summaries)
    if len(combined_summaries) <= MAX_CHUNK_SIZE:
        final_summary = call_llm_single_summary(combined_summaries)
    else:
        # 如果摘要本身还很长，递归再摘要一次
        final_summary, _ = summarize_long_text(combined_summaries)
    return final_summary, all_quotes

# === 替换原来的 LLM 调用函数 ===
def call_llm_single_summary(text: str) -> str:
    prompt = f"请用50字以内概括以下文本的核心思想：\n\n{text}"
    return call_llm_raw(prompt)

def call_llm_extract_quotes(text: str, num: int = 3) -> List[str]:
    prompt = f"""请从以下文本中提取2-5条最具哲理性的名言名句，并说明每条名言名句在文本中的意思。严格按照以下json格式输出：
    \n\n文本：{text}
    \n\n请严格按照以下json格式输出：
    [
        {{'quote':'名言名句1','meaning':'含义'}},
        {{'quote':'名言名句2','meaning':'含义'}},
        ...
    ]
    只输出json，不输出其他。
    """
    response = call_llm_raw(prompt)
    try:
        quotes = json.loads(response)
    except Exception as e:
        print("解析名言名句时出错，返回空列表。")
        print(e)
        quotes = []
    # lines = [line.strip() for line in response.split("\n") if line.strip()]
    return quotes

# === 你的真实 LLM 调用入口（需你实现）===
def call_llm_raw(prompt: str, model: str = "qwen3:8b") -> str:
    """
    替换为你自己的 LLM 调用逻辑
    示例：
      - 使用 DashScope (Qwen): from dashscope import Generation
      - 使用 Ollama: requests.post("http://localhost:11434/api/generate", ...)
      - 使用 vLLM / transformers pipeline
    """
    return llm_chat(prompt=prompt, model=model)

# ==============================
# 步骤1：按目录划分章节
# ==============================
def split_book_into_chapters(book_name: str) -> List[Dict]:
    text_path = os.path.join(TEXT_DIR, f"{book_name}.txt")
    cat_path = os.path.join(CATALOGUE_DIR, f"{book_name}.txt")

    if not os.path.exists(text_path) or not os.path.exists(cat_path):
        print(f"缺失文件: {book_name}")
        return []

    with open(text_path, 'r', encoding='utf-8') as f:
        full_text = f.read().strip()

    with open(cat_path, 'r', encoding='utf-8') as f:
        chapters_titles = [line.strip() for line in f if line.strip()]

    # 简单按标题分割（更健壮的方式可用正则匹配标题位置）
    sections = []
    current_pos = 0
    for i, title in enumerate(chapters_titles):
        next_title = chapters_titles[i+1] if i+1 < len(chapters_titles) else None
        start = full_text.find(title, current_pos)
        if start == -1:
            continue
        if next_title:
            end = full_text.find(next_title, start + len(title))
        else:
            end = len(full_text)
        content = full_text[start:end].strip()
        sections.append({
            "title": title,
            "content": content,
            "book": book_name
        })
        current_pos = start + len(title)
    return sections

# ==============================
# 步骤2 & 3：生成章节摘要/名言 + 书籍总体摘要/名言
# ==============================
def process_books(book_names: List[str]) -> Dict:
    all_books_data = {}

    for book in tqdm(book_names, desc="Processing books"):
        chapters = split_book_into_chapters(book)
        if not chapters:
            continue

        chapter_summaries = []
        chapter_quotes_list = []

        for chap in chapters:
            content = chap["content"]
            summary, quotes = summarize_long_text(content)

            chap["summary"] = summary
            chap["quotes"] = quotes
            chapter_summaries.append(summary)
            chapter_quotes_list.extend(quotes)

        # 生成全书摘要与名言
        full_summary_input = "\n".join(chapter_summaries)
        book_summary = call_llm_single_summary(full_summary_input)
        book_quotes = chapter_quotes_list

        all_books_data[book] = {
            "book_summary": book_summary,
            "book_quotes": book_quotes,
            "chapters": chapters
        }

    # 保存中间结果
    with open(os.path.join(OUTPUT_DIR, "books_processed.json"), "w", encoding="utf-8") as f:
        json.dump(all_books_data, f, ensure_ascii=False, indent=2)

    return all_books_data

# ==============================
# 主流程
# ==============================
if __name__ == "__main__":
    # 获取所有书籍名（去重 .txt）
    # book_files = [f.replace(".txt", "") for f in os.listdir(CATALOGUE_DIR) if f.endswith(".txt")]
    # book_names = sorted(set(book_files))

    book_names = ["1984", "aesops-fables", "jane-eyre", "little-women", "the-great-gatsby"]

    # 处理书籍（生成摘要、名言）
    books_data = process_books(book_names)