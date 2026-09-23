from ebooklib import epub
import ebooklib
from bs4 import BeautifulSoup
import os

def epub_to_txt(epub_path, txt_path):
    # 读取 EPUB 文件
    book = epub.read_epub(epub_path)

    full_text = []

    # 遍历所有文档项（通常是章节）
    for item in book.get_items():
        if item.get_type() == ebooklib.ITEM_DOCUMENT:
            # 解析 HTML 内容
            soup = BeautifulSoup(item.get_content(), 'html.parser')
            # 提取纯文本，保留换行
            text = soup.get_text(separator='\n', strip=True)
            if text:
                full_text.append(text)

    # 合并所有文本
    final_text = '\n\n'.join(full_text)

    # 写入 TXT 文件
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(final_text)

    print(f"已成功将 {epub_path} 转换为 {txt_path}")

# 使用示例
epub_to_txt('/home/UserLangYan/huangxiaoyong/CT-MACAF/code_ACL/classical_texts/en/the-great-gatsby.epub', 
            '/home/UserLangYan/huangxiaoyong/CT-MACAF/code_ACL/classical_texts/en/the-great-gatsby.txt')