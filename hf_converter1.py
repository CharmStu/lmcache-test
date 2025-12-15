import json
import argparse
import requests
import logging
import pandas as pd
import io

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("DatasetConverter")

def process_squad_row(row):
    """
    处理 SQuAD 数据集的一行 (来自 Pandas DataFrame)。
    将上下文和问题组合成一个 RAG 风格的 prompt。
    """
    context = row.get('context', '')
    question = row.get('question', '')
    
    if context and question:
        prompt = (
            f"--- Question ---\n{question.strip()}\n\n"
            f"--- Context ---\n{context.strip()}\n\n"
            f"Please answer the previous question based on the provided context."
        )
        return prompt
    return None

def main(args):
    """
    主函数，负责从 URL 下载 Parquet 文件、处理和保存。
    """
    logger.info(f"正在从 URL 下载 Parquet 文件: {args.url}")
    
    try:
        # 使用 requests 库下载文件
        response = requests.get(args.url)
        response.raise_for_status()  # 确保下载成功
        
        logger.info("下载完成，正在使用 Pandas 和 PyArrow 解析 Parquet 数据...")
        # **核心改动**: 将下载的二进制内容直接读入 Pandas DataFrame
        # io.BytesIO 可以在内存中模拟一个文件
        dataframe = pd.read_parquet(io.BytesIO(response.content))
        
        logger.info(f"成功解析 Parquet 文件，共找到 {len(dataframe)} 条记录。")

    except requests.exceptions.RequestException as e:
        logger.error(f"下载文件失败: {e}")
        return
    except Exception as e:
        logger.error(f"解析 Parquet 文件失败: {e}")
        return

    # 确定要处理的样本数量
    num_to_process = min(args.num_samples, len(dataframe))
    logger.info(f"开始转换 {num_to_process} 个样本到 {args.output}...")

    count = 0
    with open(args.output, 'w', encoding='utf-8') as outfile:
        # 遍历 DataFrame 的每一行
        for index, row in dataframe.iterrows():
            if count >= num_to_process:
                break

            # 使用为 SQuAD/RAG 设计的处理器
            prompt_content = process_squad_row(row)
            
            if not prompt_content:
                continue

            # 构建符合我们压测脚本要求的 JSON 结构
            message_structure = {
                "messages": [
                    {"role": "user", "content": prompt_content}
                ]
            }
            
            # 写入文件，每行一个 JSON 对象
            outfile.write(json.dumps(message_structure, ensure_ascii=False) + '\n')
            count += 1
            
            if count % 1000 == 0:
                logger.info(f"已处理 {count}/{num_to_process} 个样本...")

    logger.info(f"\n转换成功！总共处理了 {count} 个 prompt。")
    logger.info(f"输出文件已保存为: {args.output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从 URL 下载 Parquet 数据集并转换为压测所需的 JSONL 格式。")
    parser.add_argument("--url", required=True, help="数据集的直接下载链接 (URL)。")
    parser.add_argument("--output", required=True, help="输出的 JSONL 文件路径 (例如 'dataset.jsonl')。")
    parser.add_argument("--num_samples", type=int, default=10000, help="要转换的最大样本数量。")
    
    args = parser.parse_args()
    main(args)