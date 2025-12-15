import asyncio
import aiohttp
import json
import time
import random
import argparse
import numpy as np

# --- 辅助函数：从 v1 脚本复用 ---
async def get_vllm_metrics(session, metrics_url):
    """从/metrics端点异步抓取所有vLLM相关的指标"""
    metrics = {}
    try:
        async with session.get(metrics_url) as response:
            response.raise_for_status()
            text = await response.text()
            for line in text.splitlines():
                if line.startswith("vllm:") and not line.startswith("#"):
                    parts = line.split()
                    metric_name = parts[0].split('{')[0]
                    value = float(parts[-1])
                    metrics[metric_name] = value
    except aiohttp.ClientError as e:
        print(f"Error fetching metrics: {e}")
        return None
    return metrics

# --- V2 核心函数 ---
def load_dataset(path):
    """从 JSONL 文件加载数据集"""
    prompts = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            prompts.append(data["messages"])
    return prompts

async def send_request(session, url, model, messages, max_tokens):
    """异步发送单个请求并记录延迟"""
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7
    }
    start_time = time.monotonic()
    try:
        async with session.post(url, json=payload, timeout=120) as response:
            await response.json() # 等待接收到完整响应
            end_time = time.monotonic()
            if response.status == 200:
                return {"latency": end_time - start_time, "success": True}
            else:
                return {"latency": end_time - start_time, "success": False, "status": response.status}
    except Exception as e:
        end_time = time.monotonic()
        return {"latency": end_time - start_time, "success": False, "error": str(e)}

# --- 主逻辑 ---
async def main(args):
    """主压测逻辑"""
    print("--- Starting vLLM Comprehensive Benchmark V2 ---")
    
    # 1. 加载数据集
    prompts = load_dataset(args.dataset_path)
    print(f"Loaded {len(prompts)} prompts from {args.dataset_path}")

    # 2. 初始化 aiohttp session 和 URL
    async with aiohttp.ClientSession() as session:
        metrics_url = f"{args.url}/metrics"
        completions_url = f"{args.url}/v1/chat/completions"

        # 3. 获取初始指标
        initial_metrics = await get_vllm_metrics(session, metrics_url)
        if not initial_metrics:
            print("Failed to get initial metrics. Exiting.")
            return

        print(f"Starting benchmark with concurrency={args.concurrency} for {args.num_requests} requests...")
        
        # 4. 创建并发任务
        tasks = []
        for _ in range(args.num_requests):
            # 从数据集中随机选择一个 prompt
            random_messages = random.choice(prompts)
            task = asyncio.create_task(send_request(session, completions_url, args.model, random_messages, args.max_tokens))
            tasks.append(task)
            # 控制并发度：当达到并发限制时，等待一个任务完成后再继续创建
            if len(tasks) >= args.concurrency:
                # 等待并处理已完成的任务
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                tasks = list(pending)


        # 等待所有剩余任务完成
        results = await asyncio.gather(*tasks)

        # 5. 获取最终指标
        final_metrics = await get_vllm_metrics(session, metrics_url)
        if not final_metrics:
            print("Failed to get final metrics. Assuming no change.")
            final_metrics = initial_metrics
    
    # --- 6. 计算并展示结果 ---
    
    # -- 客户端指标 --
    latencies = [r['latency'] for r in results if r['success']]
    successful_requests = len(latencies)
    failed_requests = args.num_requests - successful_requests

    print("\n--- Client-side Metrics ---")
    print(f"Total requests sent: {args.num_requests}")
    print(f"Successful requests: {successful_requests}")
    print(f"Failed requests: {failed_requests}")
    
    if latencies:
        total_time = sum(latencies) # 注意：这里是所有请求的延迟总和，不是总运行时长
        avg_latency = np.mean(latencies)
        p50_latency = np.percentile(latencies, 50)
        p95_latency = np.percentile(latencies, 95)
        p99_latency = np.percentile(latencies, 99)
        client_throughput = successful_requests / total_time if total_time > 0 else 0


        print(f"Client-side throughput: {client_throughput:.2f} reqs/s (based on total latency sum)")
        print(f"Average latency: {avg_latency * 1000:.2f} ms")
        print(f"Median (P50) latency: {p50_latency * 1000:.2f} ms")
        print(f"P95 latency: {p95_latency * 1000:.2f} ms")
        print(f"P99 latency: {p99_latency * 1000:.2f} ms")

    # -- 服务端指标 --
    print("\n--- Server-side Metrics ---")
    requests_processed = final_metrics.get("vllm:e2e_request_latency_seconds_count", 0) - initial_metrics.get("vllm:e2e_request_latency_seconds_count", 0)
    prompt_tokens_processed = final_metrics.get("vllm:prompt_tokens_total", 0) - initial_metrics.get("vllm:prompt_tokens_total", 0)
    gen_tokens_processed = final_metrics.get("vllm:generation_tokens_total", 0) - initial_metrics.get("vllm:generation_tokens_total", 0)
    
    if requests_processed > 0:
        # 服务端吞吐量计算需要总时长，但我们没有一个精确的总时长，所以这里仅展示处理的token数
        print(f"Total requests processed by server: {int(requests_processed)}")
        print(f"Total prompt tokens processed: {int(prompt_tokens_processed)}")
        print(f"Total generation tokens processed: {int(gen_tokens_processed)}")
    else:
        print("No requests were processed by the server according to metrics.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="vLLM Comprehensive Benchmark V2")
    parser.add_argument("--url", type=str, default="http://localhost:8000", help="vLLM server URL")
    parser.add_argument("--model", type=str, required=True, help="Name of the model hosted on vLLM")
    parser.add_argument("--dataset-path", type=str, default="dataset.jsonl", help="Path to the JSONL dataset file")
    parser.add_argument("--num-requests", type=int, default=200, help="Total number of requests to send")
    parser.add_argument("--concurrency", type=int, default=10, help="Number of concurrent requests")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max new tokens for generation")
    
    args = parser.parse_args()
    asyncio.run(main(args))