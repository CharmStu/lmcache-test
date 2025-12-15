import json

def generate_conversational_dataset(
    output_path="conversational_dataset.jsonl",
    num_conversations=500,  # 生成多少个独立的对话
    num_turns_per_conversation=5,  # 每个对话有多少轮
    system_prompt_len=128,  # 系统提示的长度（词数）
    question_len=30,      # 每个问题的长度（词数）
    answer_len=100        # 每个回答的长度（词数）
):
    """
    生成一个模拟多轮对话的数据集。
    每个对话的每一轮都会被展开成一个独立的数据点（一行）。
    """
    print(f"开始生成数据集，将保存到 {output_path}...")
    
    # 创建一些虚拟文本
    system_prompt = "system prompt " * system_prompt_len
    
    with open(output_path, 'w', encoding='utf-8') as f:
        total_lines = 0
        # 循环创建每一个独立的对话
        for i in range(num_conversations):
            # 每个对话的历史记录都是独立的
            current_history = system_prompt
            
            # 循环创建该对话的每一轮
            for j in range(num_turns_per_conversation):
                question = f"question_{i}_{j+1} " * question_len
                answer = f"answer_{i}_{j+1} " * answer_len
                
                # 构建当前轮次的完整 prompt (历史 + 新问题)
                current_prompt = current_history + question
                
                # 准备要写入文件的数据格式
                data_to_write = {
                    "messages": [{"role": "user", "content": current_prompt.strip()}]
                }
                
                # 将这一轮的数据作为一行写入文件
                f.write(json.dumps(data_to_write) + "\n")
                total_lines += 1
                
                # 更新历史，为下一轮做准备
                current_history += question + answer

    print(f"数据集生成完毕！共生成 {num_conversations} 个对话，总计 {total_lines} 行数据。")

if __name__ == "__main__":
    generate_conversational_dataset()
