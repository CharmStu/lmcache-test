import json
import random
from datasets import load_dataset

print("--- 离线数据集生成脚本 (使用已下载的本地缓存) ---")

print("\n--- 步骤 1: 从本地缓存加载“知识原料” ---")

try:
    # 1. 直接加载数据集，不要加 streaming=True
    #    这会强制 datasets 库查找 /root/.cache/huggingface/datasets/ 目录下的文件
    print("正在从本地缓存加载维基百科数据集...")
    wiki_dataset = load_dataset("wikipedia", "20220301.en", split='train', trust_remote_code=True)
    print("本地缓存加载成功！")
    
    # 2. 【性能优化】虽然数据集都下载了，但我们不需要遍历全部几十G的数据。
    #    只选择前面一部分记录（例如5万条）进行处理，速度会快几个数量级。
    NUM_RECORDS_TO_PROCESS = 50000
    print(f"正在从完整数据集中选择前 {NUM_RECORDS_TO_PROCESS} 条记录进行处理...")
    wiki_subset = wiki_dataset.select(range(NUM_RECORDS_TO_PROCESS))

    # 创建一个标题到内容的映射，方便查找
    wiki_docs_map = {doc['title']: doc['text'] for doc in wiki_subset}
    print("记录处理完毕。")

except Exception as e:
    print(f"加载数据集失败: {e}")
    print("请确保数据集已完整下载到 /root/.cache/huggingface/datasets/ 目录下。")
    exit()

# --- 步骤 2 和 步骤 3 的代码保持不变 ---

print("\n--- 步骤 2: 准备“任务模板” ---")
# (这部分代码保持不变)
HOT_DOC_TITLES = [
    "Artificial intelligence",
    "World War II",
    "Python (programming language)",
    "Black hole",
    "Photosynthesis",
    "Game of Thrones"
]
PROMPT_TEMPLATES = [
    "Please summarize the key points of the following document:\n\n---\n{content}\n---",
    "Analyze the following text and identify its main theme and tone.\n\n---\n{content}\n---",
    "Translate the following English passage into Chinese:\n\n---\n{content}\n---",
    "Extract all named entities (people, places, organizations) from this document:\n\n---\n{content}\n---",
    "Rewrite the following text in a simpler, more accessible style for a high school student.\n\n---\n{content}\n---",
    "Based on the text provided below, what are three potential questions you could ask to test someone's understanding of it?\n\n---\n{content}\n---"
]

hot_docs_content = {}
for title in HOT_DOC_TITLES:
    found = False
    # 在我们选择的子集中查找文章
    for doc_title, doc_text in wiki_docs_map.items():
        if title.lower() in doc_title.lower():
            hot_docs_content[title] = doc_text
            print(f"成功找到并加载热点文档: '{title}'")
            found = True
            break
    if not found:
        print(f"警告: 在处理的前 {NUM_RECORDS_TO_PROCESS} 条记录中未找到 '{title}'，可以尝试调大 NUM_RECORDS_TO_PROCESS 的值。")

if not hot_docs_content:
    print("错误: 未能加载任何热点文档，无法继续生成数据集。")
    exit()

print(f"已定义 {len(PROMPT_TEMPLATES)} 个不同的任务模板。")

print("\n--- 步骤 3: 组合并生成最终数据集 ---")
# (这部分代码保持不变)
NUM_SAMPLES_TO_GENERATE = 500
OUTPUT_FILENAME = "scenario_B_block_cache_dataset.jsonl"

hot_doc_keys_list = list(hot_docs_content.keys())

with open(OUTPUT_FILENAME, "w", encoding="utf-8") as f:
    for i in range(NUM_SAMPLES_TO_GENERATE):
        random_doc_key = random.choice(hot_doc_keys_list)
        doc_content = hot_docs_content[random_doc_key]
        random_template = random.choice(PROMPT_TEMPLATES)
        final_prompt = random_template.format(content=doc_content)
        data = {"messages": [{"role": "user", "content": final_prompt}]}
        f.write(json.dumps(data) + "\n")

print(f"\n成功！已生成 {NUM_SAMPLES_TO_GENERATE} 条测试数据。")
print(f"数据集已保存到文件: {OUTPUT_FILENAME}")