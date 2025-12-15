import json
import argparse
import requests
import logging
import os

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("DatasetConverter")

def process_sharegpt_sample(sample):
    """
    处理 ShareGPT 数据集的一条记录。
    提取第一个人类用户的提问作为 prompt。
    """
    # 检查 'conversations' 键是否存在且是一个列表
    conversations = sample.get('conversations', [])
    if not isinstance(conversations, list):
        return None

    # 寻找第一个 'from': 'human' 的对话轮次
    for turn in conversations:
        if isinstance(turn, dict) and turn.get('from') == 'human':
            content = turn.get('value')
            if content and isinstance(content, str):
                return content.strip()
    return None

def main(args):
    """
    主函数，负责从 URL 下载、处理和保存数据集。
    """
    logger.info(f"正在从 URL 下载数据集: {args.url}")
    
    try:
        # 使用 requests 库下载文件
        response = requests.get(args.url, stream=True)
        response.raise_for_status()  # 如果下载失败（如404），则会抛出异常
        
        logger.info("下载完成，正在解析 JSON 数据...")
        # 直接将响应内容解析为 JSON 对象（这应该是一个列表）
        data = response.json()
        
        if not isinstance(data, list):
            logger.error("错误：下载的文件不是一个 JSON 列表。请检查 URL。")
            return
            
        logger.info(f"成功解析 JSON，共找到 {len(data)} 条记录。")

    except requests.exceptions.RequestException as e:
        logger.error(f"下载文件失败: {e}")
        return
    except json.JSONDecodeError:
        logger.error("错误：无法将下载的内容解析为 JSON。文件可能已损坏或格式不正确。")
        return

    # 确定要处理的样本数量
    num_to_process = min(args.num_samples, len(data))
    logger.info(f"开始转换 {num_to_process} 个样本到 {args.output}...")

    count = 0
    with open(args.output, 'w', encoding='utf-8') as outfile:
        # 遍历从 JSON 文件加载的列表
        for sample in data:
            if count >= num_to_process:
                break

            prompt_content = process_sharegpt_sample(sample)
            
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
    parser = argparse.ArgumentParser(description="从一个直接的 URL 下载 JSON 数据集并转换为压测所需的 JSONL 格式。")
    # 更新了参数，现在接收 --url
    parser.add_argument("--url", required=True, help="数据集的直接下载链接 (URL)。")
    parser.add_argument("--output", required=True, help="输出的 JSONL 文件路径 (例如 'dataset.jsonl')。")
    parser.add_argument("--num_samples", type=int, default=10000, help="要转换的最大样本数量。")
    
    args = parser.parse_args()
    main(args)