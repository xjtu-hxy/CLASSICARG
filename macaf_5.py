import os
import re
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import List, Dict, Tuple, Optional
import torch

# === 环境设置 ===
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# === 依赖导入 ===
from ollama import ChatResponse, chat
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from sentence_transformers import SentenceTransformer
import faiss
from openai import OpenAI

class MeaningFaissSearcher:
    def __init__(self, json_path, model_name='paraphrase-multilingual-MiniLM-L12-v2', cache_dir='./cache', llm_model='qwen3:8b'):
        self.original_json_path = json_path
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.llm_model = llm_model
        os.makedirs(cache_dir, exist_ok=True)

        # Step 1: 检查是否已有 core_principle；如果没有，生成增强版 JSON
        enhanced_json_path = self._ensure_core_principles(json_path, cache_dir)

        # Step 2: 使用增强版 JSON 构建检索器
        self.json_path = enhanced_json_path
        self.model = SentenceTransformer(model_name)
        self.meanings = []
        self.quotes = []
        self.book_names = []
        self.principles = []
        self.index = None

        self.embeddings_path = os.path.join(cache_dir, 'embeddings.npy')
        self.metadata_path = os.path.join(cache_dir, 'metadata.json')
        self.faiss_index_path = os.path.join(cache_dir, 'faiss.index')

        if self._cache_exists():
            self._load_cache()
        else:
            self._build_and_save_cache()

    def _has_core_principle(self, json_path: str) -> bool:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for book in data.values():
            for quote in book.get('book_quotes', []):
                if quote.get('core_principle', '').strip():
                    return True
        return False

    def _ensure_core_principles(self, original_path: str, cache_dir: str) -> str:
        """确保返回一个包含 core_principle 的 JSON 路径"""
        if self._has_core_principle(original_path):
            print("✅ 原始 JSON 已包含 core_principle，直接使用。")
            return original_path
        else:
            enhanced_path = os.path.join(cache_dir, 'books_with_principles.json')
            if os.path.exists(enhanced_path):
                print("✅ 增强版 JSON 已存在，直接加载。")
                return enhanced_path
            else:
                print("🔍 原始 JSON 缺少 core_principle，正在生成增强版...")
                return generate_missing_core_principles(
                    original_path, enhanced_path, model=self.llm_model
                )

    def _cache_exists(self):
        return all(os.path.exists(p) for p in [self.embeddings_path, self.metadata_path, self.faiss_index_path])

    def _build_and_save_cache(self):
        print("🔍 正在构建语义索引（基于 core_principle）...")
        with open(self.json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        meanings, quotes, book_names, principles = [], [], [], []
        for book_name, book_info in data.items():
            for quote_info in book_info.get('book_quotes', []):
                meaning = quote_info.get('meaning', '').strip()
                quote = quote_info.get('quote', '').strip()
                principle = quote_info.get('core_principle', '').strip()
                if meaning and quote and principle:
                    meanings.append(meaning)
                    quotes.append(quote)
                    book_names.append(book_name)
                    principles.append(principle)

        print(f"✅ 共加载 {len(principles)} 条引文（含 core_principle）。")
        embeddings = self.model.encode(principles, convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
        faiss.normalize_L2(embeddings)
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        np.save(self.embeddings_path, embeddings)
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump({
                'meanings': meanings,
                'quotes': quotes,
                'book_names': book_names,
                'principles': principles
            }, f, ensure_ascii=False, indent=2)
        faiss.write_index(index, self.faiss_index_path)

        self.meanings, self.quotes, self.book_names, self.principles, self.index = meanings, quotes, book_names, principles, index
        print("💾 索引构建完成。")

    def _load_cache(self):
        print("📂 正在从本地缓存加载...")
        embeddings = np.load(self.embeddings_path)
        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        self.meanings = meta['meanings']
        self.quotes = meta['quotes']
        self.book_names = meta['book_names']
        self.principles = meta['principles']
        self.index = faiss.read_index(self.faiss_index_path)
        print("✅ 缓存加载成功！")

    def search(self, query, k=5):
        emb = self.model.encode([query], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(emb)
        similarities, indices = self.index.search(emb, k)
        results = []
        for sim, idx in zip(similarities[0], indices[0]):
            if idx != -1:
                results.append({
                    'meaning': self.meanings[idx],
                    'quote': self.quotes[idx],
                    'book_name': self.book_names[idx],
                    'core_principle': self.principles[idx],
                    'similarity': float(sim)
                })
        return results

# === 工具函数（保持不变）===
def sanitize_topic_for_filename(topic: str, max_length: int = 100) -> str:
    safe_chars = re.sub(r'[^\w\s\-.,\'"?!()\[\]。，？！（）【】\u4e00-\u9fff]', '_', topic)
    safe_chars = re.sub(r'_+', '_', safe_chars).strip(' _')
    if len(safe_chars) > max_length:
        safe_chars = safe_chars[:max_length].rsplit('_', 1)[0]
    return safe_chars or "unnamed_topic"

def llm_chat(prompt, model='qwen3:8b'):
    try:
        if model == "gpt-4o-mini":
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
        elif model in ["deepseek-r1:8b", "qwen3:8b"]:
            response: ChatResponse = chat(model=model, messages=[
                {'role': 'user', 'content': prompt},
            ])
            return response['message']['content']
    except Exception as e:
        raise RuntimeError(f"LLM call failed: {e}")

def abstract_premise_to_principle(premise: str, topic: str, model: str = 'qwen3:8b') -> str:
    prompt = f"""You are a philosopher. Rewrite the following premise—which argues *against* the debate topic "{topic}"—as a single, timeless, abstract ethical or metaphysical principle in the style of classical philosophy.

The rewritten principle must:
- Be general and universal (no mention of modern institutions, technology, or specific groups).
- Preserve the core *oppositional stance* toward "{topic}".
- Express a fundamental claim about human nature, dignity, duty, or the good life.
- Be phrased as a declarative philosophical truth, not a policy or opinion.

Premise to abstract: {premise}

Output only the rewritten principle, in one sentence, in English."""
    try:
        return llm_chat(prompt, model=model).strip()
    except Exception as e:
        print(f"⚠️ Failed to abstract premise: {e}. Using original.")
        return premise

def is_meaning_relevant_to_premise(premise: str, meaning: str, model: str = 'qwen3:8b') -> bool:
    prompt = f"""Does the following philosophical interpretation provide a relevant insight that could support or challenge the given premise?

Premise: {premise}
Interpretation: {meaning}

Answer only "yes" or "no"."""
    try:
        response = llm_chat(prompt, model=model).strip().lower()
        return 'yes' in response
    except Exception as e:
        print(f"⚠️ Relevance check failed: {e}. Assuming relevant.")
        return True

# === NLI 模型初始化（保持不变）===
nli_model_name = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
nli_tokenizer = AutoTokenizer.from_pretrained(nli_model_name)
nli_model = AutoModelForSequenceClassification.from_pretrained(nli_model_name)
nli_pipeline = pipeline(
    "text-classification",
    model=nli_model,
    tokenizer=nli_tokenizer,
    return_all_scores=True,
    device=0 if torch.cuda.is_available() else -1
)

def nli_evaluate(premise: str, hypotheses: List[str]) -> List[Tuple[str, float]]:
    results_list = []
    for hypothesis in hypotheses:
        if premise.strip() and hypothesis.strip():
            nli_input = f"Premise: {premise} Hypothesis: {hypothesis}"
            results = nli_pipeline(nli_input)[0]
            cont_score = next((r["score"] for r in results if r["label"] == "contradiction"), 0.0)
            if cont_score > 0.5:
                results_list.append((hypothesis, cont_score))
    return sorted(results_list, key=lambda x: x[1], reverse=True)

# === 新增：判断 reasoning 是否构成有效支持 ===
def is_reasoning_supportive(reasoning: str, topic: str, model: str = 'qwen3:8b') -> bool:
    prompt = f"""Does the following analysis provide a *concrete, causal, or constitutive* reason why accepting "{topic}" would cause moral harm or loss?

Analysis: {reasoning}

Answer only "yes" or "no"."""
    try:
        response = llm_chat(prompt, model=model).strip().lower()
        return 'yes' in response
    except Exception as e:
        print(f"⚠️ Supportiveness check failed: {e}. Assuming not supportive.")
        return False

def generate_missing_core_principles(original_json_path: str, output_json_path: str, model='qwen3:8b'):
    print("🔄 检测到 core_principle 缺失，正在自动生成...")
    with open(original_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    total_quotes = sum(len(book.get('book_quotes', [])) for book in data.values())
    processed = 0

    for book_name, book_info in tqdm(data.items(), desc="Processing books"):
        for quote_info in book_info.get('book_quotes', []):
            if 'core_principle' not in quote_info or not quote_info['core_principle'].strip():
                meaning = quote_info.get('meaning', '').strip()
                if not meaning:
                    quote_info['core_principle'] = ""
                    continue
                # 用 meaning 作为输入生成 principle
                prompt = f"""You are a philosopher. Rewrite the following interpretation as a timeless, abstract ethical or metaphysical principle that could appear in classical philosophy.

Interpretation: {meaning}

Output only the rewritten principle, in one sentence, in English."""
                try:
                    principle = llm_chat(prompt, model=model).strip()
                    # 清理可能的多余内容（如引号、前缀等）
                    principle = re.sub(r'^["\s]+|["\s]+$', '', principle)
                    quote_info['core_principle'] = principle
                except Exception as e:
                    print(f"⚠️ Failed to generate principle for: {meaning[:50]}... Using meaning as fallback.")
                    quote_info['core_principle'] = meaning
            processed += 1

    # 保存增强版 JSON
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"✅ 已生成并保存增强版 JSON: {output_json_path}")
    return output_json_path

# === 封装：为单个前提查找有效证据 ===
def find_valid_evidence_for_premise(
    premise_str: str,
    topic: str,
    searcher,
    used_books: set,
    model_name: str,
    max_trials: int = 5
) -> Optional[Dict]:
    try:
        abstracted = abstract_premise_to_principle(premise_str, topic, model_name)
        results = searcher.search(abstracted, k=30)

        for res in results[:max_trials]:
            if res['book_name'] in used_books:
                continue
            # 初步相关性过滤（可选，加速）
            if not is_meaning_relevant_to_premise(premise_str, res['core_principle'], model_name):
                continue

            reasoning_prompt = f"""
You are a critical logician assessing whether a classical philosophical insight can *concretely* support an opposing view against the debate topic: "{topic}".

Current Working Premise (opposing the topic): {premise_str}
Source: {res['book_name']}
Quoted Passage: "{res['quote']}"
Core Insight (from passage): {res['core_principle']}

Your task:

1.In one sentence, state what this insight reveals about human dignity, care, or our shared responsibility toward the vulnerable.
2.Explain how it directly challenges "{topic}"—not by abstract analogy, but by showing a real-world consequence if the topic were accepted.
3.If the current premise is too vague or historically distant to support that challenge, revise it into a clear, modern, human-centered claim that:
    -Reflects the spirit of the original text,
    -Describes a tangible harm or moral risk,
    -Logically leads to rejecting "{topic}".
4.Keep your entire response to 3–4 sentences. Be precise, not poetic.
Output format (STRICT):
- Analysis: [Your response]
"""

            reasoning = llm_chat(reasoning_prompt, model=model_name).strip()

            if is_reasoning_supportive(reasoning, topic, model_name):
                return {
                    'original_premise': premise_str,
                    'abstracted_premise': abstracted,
                    'book_name': res['book_name'],
                    'quote': res['quote'],
                    'meaning': res['meaning'],
                    'core_principle': res['core_principle'],
                    'similarity': res['similarity'],
                    'reasoning': reasoning
                }
    except Exception as e:
        print(f"⚠️ Error in find_valid_evidence_for_premise: {e}")
    return None

# === 主流程 ===
def main():
    # 🔧 配置路径
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    json_path = os.path.join(base_dir, 'indexv2', 'books_with_principles.json')
    cache_dir = os.path.join(base_dir, 'indexv2')
    output_base = os.path.join(base_dir, 'output_1_5')
    data_dir = os.path.join(base_dir, 'code_ACL', 'data', 'en.txt')

    # 初始化检索器
    try:
        searcher = MeaningFaissSearcher(json_path=json_path, cache_dir=cache_dir)
    except Exception as e:
        print(f"❌ 检索器初始化失败: {e}")
        return

    # 加载辩题
    with open(data_dir, 'r', encoding='utf-8') as f:
        topics = [line.strip().replace('- ', '') for line in f if line.strip()]
    # topics = list(dict.fromkeys(topics))[:10]
    topics = list(dict.fromkeys(topics))

    topics = ['I think in a global language']

    for model_name in ['deepseek-r1:8b']:
        print('=' * 50)
        print(f"Model: {model_name}")
        print('=' * 50)

        for topic in tqdm(topics, desc="Processing Topics"):
            try:
                safe_name = sanitize_topic_for_filename(topic)
                final_output_dir = os.path.join(output_base, model_name)
                os.makedirs(final_output_dir, exist_ok=True)
                output_path = os.path.join(final_output_dir, f"{safe_name}.json")

                if os.path.exists(output_path):
                    print(f"⏭️ 跳过（已存在）: {safe_name}")
                    continue

                print(f"\n📌 处理辩题: {topic}")

                # === Step 1: 生成并筛选前提（至少尝试到有3个 contradiction）===
                gold_premises = []
                attempts = 0
                while len(gold_premises) < 3 and attempts < 3:
                    try:
                        prompt = f"""You are a philosopher-logician. Generate 3 premises that *logically necessitate* rejecting the proposition: "{topic}".

Each premise must:
- Be a universal truth about human nature, cognition, justice, or dignity.
- Use one of these logical forms:
   • "X is constitutive of Y"
   • "If X is absent, Y becomes impossible" 
   • "Z cannot be fully expressed without W"
- Avoid examples, metaphors, or policy language.
- Be falsifiable and non-tautological.

Output ONLY the premises, one per line. No numbering, no extra text."""
                        raw_text = llm_chat(prompt, model=model_name).strip()
                        raw_premises = [p.strip() for p in raw_text.split('\n') if p.strip()]
                        filtered = nli_evaluate(topic, raw_premises)
                        gold_premises.extend(filtered)
                    except Exception as e:
                        print(e)
                        print(f"⚠️ 前提生成出错: {e}")
                    attempts += 1
                gold_premises = gold_premises[:5]  # 保留最多5个，供后续筛选

                # === Step 2: 为主前提寻找有效证据 ===
                valid_evidences = []
                used_books = set()

                # 第一轮：用初始前提找证据
                for premise_str, nli_score in gold_premises:
                    if len(valid_evidences) >= 3:
                        break
                    ev = find_valid_evidence_for_premise(premise_str, topic, searcher, used_books, model_name)
                    if ev is not None:
                        ev['nli_score_premise'] = nli_score
                        valid_evidences.append(ev)
                        used_books.add(ev['book_name'])

                # === Step 3: 若不足，动态补充前提 ===
                supplement_attempts = 0
                while len(valid_evidences) < 3 and supplement_attempts < 3:
                    print(f"🔄 补充前提（当前有效证据数: {len(valid_evidences)})")
                    try:
                        prompt = f"""You are a philosopher-logician. Generate 3 logically precise premises that *necessitate rejecting* the proposition: "{topic}".

Requirements:
- Each premise must follow one of:
   • "X is constitutive of Y"
   • "If X is absent, Y becomes impossible"
   • "Z cannot be fully expressed without W"
- Each premise must contain:
   • One universal subject (e.g. dignity, justice, autonomy)
   • One causal or constitutive verb (e.g. requires, enables, undermines)
   • One dependent outcome or value (e.g. flourishing, moral agency, trust)

Avoid:
- Examples or metaphors
- Policy language or institutions

Output only 2 premises, one per line."""
                        raw_text = llm_chat(prompt, model=model_name).strip()
                        raw_premises = [p.strip() for p in raw_text.split('\n') if p.strip()]
                        filtered = nli_evaluate(topic, raw_premises)
                        for new_premise, new_score in filtered:
                            ev = find_valid_evidence_for_premise(new_premise, topic, searcher, used_books, model_name)
                            if ev is not None:
                                ev['nli_score_premise'] = new_score
                                valid_evidences.append(ev)
                                used_books.add(ev['book_name'])
                                if len(valid_evidences) >= 2:
                                    break
                    except Exception as e:
                        print(f"⚠️ 补充前提失败: {e}")
                    supplement_attempts += 1

                if len(valid_evidences) == 0:
                    print("❗ 无有效证据，跳过")
                    continue

                # === Step 4: 构造 evidence_str（使用 revised claim）===
                evidence_str = ""
                for ev in valid_evidences:
                    # 提取 revised claim from reasoning
                    revised_claim = ev['reasoning'].replace('- Analysis: ', '').strip()
                    evidence_str += (
                        f"Revised Claim: {revised_claim}\n"
                        f"Book: {ev['book_name']}\n"
                        f"Quote: {ev['quote']}\n"
                        f"Core Principle: {ev['core_principle']}\n\n"
                    )

                # === Step 5: 生成草稿 ===
                draft_prompt = f"""
You are synthesizing a deductive argument against: "{topic}".

Use ONLY the following validated analytical units. Each contains:
- A revised human-centered claim (derived from classical wisdom),
- A quote that grounds it,
- A mechanism explaining why "{topic}" violates this claim.

Your task:
1. Order them from most immediate human cost → deepest moral erosion.
2. Connect them with logical transitions: “This leads to…”, “When X happens, Y becomes impossible…”
3. Do NOT add new ideas. Do NOT use metaphors without mechanism.

VALIDATED UNITS:
{evidence_str}
"""
                draft = llm_chat(draft_prompt, model=model_name)

                # === Step 6: 生成最终论点（严格绑定 validated evidence）===
                # 提取 validated 单元用于约束生成
                validated_units_text = ""
                for i, ev in enumerate(valid_evidences[:3], 1):
                    # 从 reasoning 中提取 revised claim（假设以 "Analysis: " 开头）
                    reasoning = ev['reasoning']
                    if reasoning.startswith("Analysis: "):
                        revised_claim = reasoning[len("Analysis: "):].strip()
                    else:
                        revised_claim = reasoning.strip()

                    validated_units_text += (
                        f"Unit {i}:\n"
                        f"- Revised Claim: {revised_claim}\n"
                        f"- Book: {ev['book_name']}\n"
                        f"- Quote: \"{ev['quote']}\"\n"
                        f"- Mechanism: {revised_claim.split('. ')[0] if '. ' in revised_claim else revised_claim}\n\n"
                    )

                final_prompt = f"""
You are a debate coach. Rewrite the following DEDUCTIVE ARGUMENT draft into a clear, emotionally resonant, and high-scoring negative speech that anyone—whether expert or not—can understand and feel.

CRITICAL RULES:

PRESERVE ALL LOGICAL CONTENT from the draft:
1.Same claims, same quotes, same mechanisms, same order, same transitions.
2.RESTRUCTURE FOR CLARITY using:
    Explicit signposting: "First," "Second," "Third," "Finally,"
    Strong verbs: "erodes", "silences", "makes impossible".
3.You MAY omit a quote ONLY if it disrupts flow—but you MUST keep its reasoning intact.
4.Begin with a clear stance: "We must reject {topic} because..."
5.End by reaffirming what we protect. To have emotions.
6.The argument logic is rigorous, the sentences are fluent, and the readability is strong.
DRAFT TO REWRITE:
{draft}

Output ONLY the final argument. No headings, no markdown.
"""
                
                final_arg = llm_chat(final_prompt, model=model_name)

                # === 保存结果 ===
                record = {
                    "topic": topic,
                    "gold_premises": [{"premise": p, "nli_score": s} for p, s in gold_premises],
                    "valid_evidences": valid_evidences,
                    "draft": draft,
                    "final_argument": final_arg
                }

                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(record, f, ensure_ascii=False, indent=2)
                print(f"✅ 已保存: {safe_name}.json")

            except Exception as e:
                print(f"💥 辩题 '{topic}' 处理失败: {e}")
                error_path = os.path.join(final_output_dir, f"{safe_name}_ERROR.txt")
                with open(error_path, 'w', encoding='utf-8') as f:
                    f.write(str(e))
                continue

if __name__ == "__main__":
    main()