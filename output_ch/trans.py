import json



if __name__ == "__main__":
    zhuangzi_dir = '/home/UserLangYan/huangxiaoyong/CT-MACAF/code_ACL/output/books_processed_zhuangzi.json'
    with open(zhuangzi_dir, 'r', encoding='utf-8') as f:
        zhuangzi_data = json.load(f)
    
    other_dir = '/home/UserLangYan/huangxiaoyong/CT-MACAF/code_ACL/output/books_processed.json'
    with open(other_dir, 'r', encoding='utf-8') as f:
        other_data = json.load(f)
    other_data['庄子'] = zhuangzi_data['庄子']
    
    books_ch_dir = '/home/UserLangYan/huangxiaoyong/CT-MACAF/code_ACL/output/books_ch.json'
    
    with open(books_ch_dir, 'w', encoding='utf-8') as f:
        json.dump(other_data, f, ensure_ascii=False, indent=4)