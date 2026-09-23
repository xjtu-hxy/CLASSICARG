import json
import numpy as np
from sentence_transformers import SentenceTransformer
import os
from LLMs import Agent
import re

class ClassicalKnowledgeBase:
    def __init__(self, model_name='qwen3:8b'):
        # Initialize large model agent
        self.agent = Agent(model_name)
        # Define chapter separation patterns (adjustable for different book formats)
        self.chapter_patterns = [
            r'第[一二三四五六七八九十百千万]+章',  # Chinese number chapters
            r'Chapter \d+',  # English number chapters
            r'[一二三四五六七八九十百千万]+、',  # Chinese number sections
            r'\d+\.',  # Arabic number chapters
        ]

    def split_into_chapters(self, content):
        """Split book content into chapters"""
        chapters = []
        current_chapter = {}
        current_content = []
        chapter_title = ""

        combined_pattern = '|'.join(self.chapter_patterns)
        lines = content.split('\n')
        for line in lines:
            line = line.strip()
            if not line:  # 跳过空行
                continue

            match = re.search(combined_pattern, line)
            if match and len(line) < 50: 
                if current_content:
                    current_chapter['content'] = '\n'.join(current_content)
                    chapters.append(current_chapter)
                    current_content = []

                chapter_title = line
                current_chapter = {'title': chapter_title}
            else:
                current_content.append(line)


        if current_content:
            current_chapter['content'] = '\n'.join(current_content)
            chapters.append(current_chapter)

        return chapters

    def generate_chapter_summary(self, chapter_content):
        """Generate chapter summary"""
        sys_prompt = "You are an excellent literary critic. Please generate a concise summary (about 100-150 words) for the following chapter content."
        return self.agent.chat(chapter_content, sys_prompt)

    def extract_famous_quotes(self, chapter_content):
        """Extract famous quotes from chapter"""
        sys_prompt = "You are an excellent literary critic. Please extract 1-3 most representative famous quotes from the following chapter content and briefly explain their meanings (about 30-50 words per explanation)."
        return self.agent.chat(chapter_content, sys_prompt)

    def process_book(self, book_path):
        """Process entire book"""
        print(f"Starting to process book: {book_path}")

        try:
            with open(book_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except UnicodeDecodeError:
            with open(book_path, 'r', encoding='gbk') as f:
                content = f.read()

        chapters = self.split_into_chapters(content)
        print(f"Split into {len(chapters)} chapters")

        results = []
        for i, chapter in enumerate(chapters):
            print(f"Processing chapter {i+1}/{len(chapters)}: {chapter.get('title', 'Unknown Chapter')}")

            summary = self.generate_chapter_summary(chapter['content'])
            quotes = self.extract_famous_quotes(chapter['content'])

            results.append({
                'chapter_title': chapter.get('title', f'章节 {i+1}'),
                'summary': summary,
                'quotes': quotes
            })

        return results

    def save_results(self, book_name, chapter_results, book_summary=None, book_quotes=None):
        """Save processing results in JSON format"""
        output_dir = os.path.join('../output', book_name)
        os.makedirs(output_dir, exist_ok=True)

        chapter_output_path = os.path.join(output_dir, 'chapter_level_results.json')
        with open(chapter_output_path, 'w', encoding='utf-8') as f:
            json.dump(chapter_results, f, ensure_ascii=False, indent=2)

        print(f"Chapter-level results saved to: {chapter_output_path}")

        book_output_path = None
        if book_summary and book_quotes:
            book_results = {
                'book_name': book_name,
                'summary': book_summary,
                'quotes': book_quotes,
                'chapter_count': len(chapter_results)
            }
            book_output_path = os.path.join(output_dir, 'book_level_results.json')
            with open(book_output_path, 'w', encoding='utf-8') as f:
                json.dump(book_results, f, ensure_ascii=False, indent=2)

            print(f"Book-level results saved to: {book_output_path}")

        return chapter_output_path, book_output_path

    def generate_book_summary(self, chapter_results):
        """Generate book summary based on all chapter summaries"""
        all_summaries = '\n'.join([chapter['summary'] for chapter in chapter_results])

        sys_prompt = "You are an excellent literary critic. Please generate a comprehensive summary (about 200-300 words) of the entire book based on the following chapter summaries."
        return self.agent.chat(all_summaries, sys_prompt)

    def generate_book_quotes(self, chapter_results):
        """Generate book quotes based on all chapter quotes"""
        all_quotes = '\n'.join([chapter['quotes'] for chapter in chapter_results])

        sys_prompt = "You are an excellent literary critic. Please select 3-5 most representative quotes from the entire book from the following chapter quotes and briefly explain their meanings (about 30-50 words per explanation)."
        return self.agent.chat(all_quotes, sys_prompt)

    def process_all_books(self, books_dir):
        """Recursively process all txt files in books directory, including subfolders"""
        txt_files = []
        for root, _, files in os.walk(books_dir):
            for file in files:
                if file.endswith('.txt'):
                    txt_files.append(os.path.join(root, file))
        print(f"Found {len(txt_files)} txt files")

        for txt_file in txt_files:
            book_name = os.path.splitext(os.path.basename(txt_file))[0]
            rel_path = os.path.relpath(os.path.dirname(txt_file), books_dir)
            if rel_path != '.':
                book_name = f"{rel_path}_{book_name}"

            chapter_results = self.process_book(txt_file)

            print(f"Generating overall summary and quotes for book '{book_name}'...")
            book_summary = self.generate_book_summary(chapter_results)
            book_quotes = self.generate_book_quotes(chapter_results)

            self.save_results(book_name, chapter_results, book_summary, book_quotes)

class TextSelector:
    def __init__(self, index_dir):
        self.sbert = SentenceTransformer('')
        with open(f"{index_dir}/level2_index.json") as f:
            self.level2_index = json.load(f)

    def select_texts(self, topic, top_k=3):
        """Implement semantic matching for formula (9)"""
        topic_embed = self.sbert.encode([topic], normalize_embeddings=True)[0]
        scores = []

        for book_id, metadata in self.level2_index.items():

            summary_embed = self.sbert.encode(
                [metadata['global_summary']],
                normalize_embeddings=True
            )[0]
            summary_sim = np.dot(topic_embed, summary_embed)

            quote_sims = []
            for quote in metadata['core_quotes']:
                quote_embed = self.sbert.encode([quote], normalize_embeddings=True)[0]
                quote_sims.append(np.dot(topic_embed, quote_embed))

            max_quote_sim = max(quote_sims) if quote_sims else 0
            final_sim = max(summary_sim, max_quote_sim)
            scores.append((book_id, final_sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return [book_id for book_id, _ in scores[:top_k]]

