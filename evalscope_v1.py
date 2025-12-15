from typing import Dict, Iterator, List
import json

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.datasets.base import DatasetPluginBase
from evalscope.perf.plugin.registry import register_dataset

@register_dataset('bench')
class CustomDatasetPlugin(DatasetPluginBase):
    """读取数据集并返回 prompt。"""

    def __init__(self, query_parameters: Arguments):
        super().__init__(query_parameters)

    def build_messages(self) -> Iterator[List[Dict]]:
        """构建消息列表。"""
        for line in self.dataset_line_by_line(self.query_parameters.dataset_path):
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            messages = data.get('messages')
            prompt = None
            if isinstance(messages, list) and len(messages) > 0 and isinstance(messages[0], dict):
                prompt = messages[0].get('content')

            if prompt:
                if len(prompt) > self.query_parameters.min_prompt_length and len(
                        prompt) < self.query_parameters.max_prompt_length:
                    if self.query_parameters.apply_chat_template:
                        yield [{'role': 'user', 'content': prompt}]
                    else:
                        yield prompt



if __name__ == '__main__':
    from evalscope.perf.arguments import Arguments
    from evalscope.perf.main import run_perf_benchmark

    # task_cfg = Arguments(
    #     # 原来是 parallel 50. number 400
    #     parallel=[100],
    #     number=[500],
    #     model='/container-data/chenjiezhou/models/qwen',
    #     url='http://localhost:8000/v1/completions',
    #     api='openai',
    #     dataset='bench',
    #     dataset_path = '/data/chenjiezhou/tmp/squad_dataset1.jsonl',
    #     extra_args={'ignore_eos': True},
    #     outputs_dir = '/data/chenjiezhou/tmp/outputs/eval/tt',
    #     max_tokens = 1024, 
    #     stream=True,
    #     min_prompt_length = 0,
    #     max_prompt_length = 102400,
    #     swanlab_api_key = 'JAyW0QBqHydVfRWnuHB6G',
    #     name='vllm'
    # )
    task_cfg = Arguments(
        # 原来是 parallel 50. number 400
        parallel=[100],
        number=[500],
        model='/container-data/chenjiezhou/models/llama3-8b',
        url='http://localhost:8000/v1/completions',
        api='openai',
        dataset='bench',
        dataset_path = 'sharegpt_dataset.jsonl',
        extra_args={'ignore_eos': True},
        outputs_dir = 'outputs/eval/tt',
        max_tokens = 1024, 
        stream=True,
        min_prompt_length = 0,
        max_prompt_length = 102400,
        swanlab_api_key = 'JAyW0QBqHydVfRWnuHB6G',
        name='vllm'


    )
    results = run_perf_benchmark(task_cfg)

# ==================================
# 备注
# parallel: 请求的并发数，可以传入多个值，用空格隔开
# number: 每个并发请求的数量，可以传入多个值，用空格隔开（与parallel一一对应）
#
# api: 使用的API服务，默认为openai， 不要改这个
# dataset: 数据集格式 
# dataset_path（自定义）: 若指定 则将使用jsonl文件的 instruction 字段作为prompt
# stream: 不要修改，用于测试首token，默认为True
#
# max_tokens: 最大生成token数量
# min_tokens = 1024: 一般不设置
# min_prompt_length: 最小输入prompt长度，默认为0，小于该值时，将丢弃prompt
# max_prompt_length: 最大输入prompt长度，默认为131072，大于该值时，将丢弃prompt
#
# extra-args: 请求中的额外的参数  {"ignore_eos": true}表示忽略结束token
# swanlab参数
#    swanlab_api_key:"local",
#    name: 本次测试名字
# ==================================
