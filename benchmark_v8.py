import asyncio
import aiohttp
import json
import time
import argparse
import numpy as np
import itertools
import logging
import traceback
import random

# Third-party libraries for resource monitoring
try:
    import psutil
    import pynvml
    psutil_available = True
    pynvml_available = True
    pynvml.nvmlInit()
except ImportError:
    psutil_available = False
    pynvml_available = False

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("vLLM-Benchmark")

# --- Helper Functions ---
async def get_vllm_metrics(session, metrics_url):
    """Asynchronously fetches vLLM-related metrics from the /metrics endpoint."""
    metrics = {}
    try:
        async with session.get(metrics_url, timeout=10) as response:
            response.raise_for_status()
            text = await response.text()
            for line in text.splitlines():
                if line.startswith("vllm:") and not line.startswith("#"):
                    parts = line.split()
                    metric_name = parts[0].split('{')[0]
                    value = float(parts[-1])
                    metrics[metric_name] = value
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        logger.error(f"Error fetching metrics: {e}")
        return None
    return metrics

def convert_numpy_types(obj):
    """Recursively converts NumPy types to native Python types for JSON serialization."""
    if isinstance(obj, np.generic):
        return obj.item()
    elif isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

# --- Core Functions ---
def load_dataset(path):
    """Loads a dataset from a JSONL file."""
    prompts = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
                prompts.append(data["messages"])
            except json.JSONDecodeError:
                logger.warning(f"Skipping invalid JSON line: {line.strip()}")
    return prompts

async def send_request_streaming(session, url, model, messages, max_tokens):
    """Asynchronously sends a single streaming request and records detailed metrics."""
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": True
    }
    
    request_start_time = time.monotonic()
    ttft, output_tokens = -1, 0
    
    try:
        async with session.post(url, json=payload, timeout=120) as response:
            if response.status != 200:
                # **核心改动**: 捕获详细的错误响应体
                error_text = await response.text()
                logger.warning(f"Request failed with status {response.status}")
                return {
                    "success": False, 
                    "status": response.status, 
                    "error_detail": error_text,      # 记录错误详情
                    "prompt": messages,              # 记录失败的 prompt
                    "latency": time.monotonic() - request_start_time
                }

            async for chunk in response.content.iter_any():
                if ttft == -1:
                    ttft = time.monotonic() - request_start_time
                try:
                    lines = chunk.decode('utf-8').splitlines()
                    for line in lines:
                        if line.startswith("data:"):
                            content = line[5:].strip()
                            if content and content != "[DONE]":
                                data = json.loads(content)
                                if data.get("choices"):
                                    output_tokens += 1
                except (json.JSONDecodeError, UnicodeDecodeError):
                    pass

            total_latency = time.monotonic() - request_start_time
            tpot = (total_latency - ttft) / output_tokens if output_tokens > 0 and ttft != -1 else 0

            return {"success": True, "latency": total_latency, "ttft": ttft, "tpot": tpot, "output_tokens": output_tokens}

    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        # **核心改动**: 捕获客户端错误
        return {
            "success": False, 
            "error": type(e).__name__, 
            "error_detail": str(e),          # 记录错误详情
            "prompt": messages,              # 记录失败的 prompt
            "latency": time.monotonic() - request_start_time
        }

async def monitor_resources(interval=1):
    """Monitors system hardware resource usage."""
    gpu_util, cpu_util, mem_usage = [], [], []
    logger.info("Starting hardware resource monitoring...")
    while True:
        try:
            if psutil_available:
                cpu_util.append(psutil.cpu_percent(interval=None))
                mem_usage.append(psutil.virtual_memory().used / (1024 ** 3))
            if pynvml_available:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_util.append(util.gpu)
            await asyncio.sleep(interval)
        except asyncio.CancelledError: break
        except Exception as e: logger.error(f"Resource monitoring error: {e}")
    return {"cpu_avg_perc": np.mean(cpu_util) if cpu_util else 0, "cpu_max_perc": np.max(cpu_util) if cpu_util else 0,
            "mem_avg_gb": np.mean(mem_usage) if mem_usage else 0, "mem_max_gb": np.max(mem_usage) if mem_usage else 0,
            "gpu_avg_perc": np.mean(gpu_util) if gpu_util else 0, "gpu_max_perc": np.max(gpu_util) if gpu_util else 0}

async def monitor_vllm_stats(session, metrics_url, interval=2):
    """Monitors vLLM's internal 'in-flight' metrics during the benchmark."""
    running, waiting, kv_cache_usage = [], [], []
    logger.info("Starting vLLM in-flight stats monitoring...")
    while True:
        try:
            metrics = await get_vllm_metrics(session, metrics_url)
            if metrics:
                running.append(metrics.get("vllm:num_requests_running", 0))
                waiting.append(metrics.get("vllm:num_requests_waiting", 0))
                kv_cache_usage.append(metrics.get("vllm:kv_cache_usage_perc", 0) * 100)
            await asyncio.sleep(interval)
        except asyncio.CancelledError: break
        except Exception as e: logger.error(f"vLLM stats monitoring error: {e}")
    return {"running_reqs_avg": np.mean(running) if running else 0, "running_reqs_max": np.max(running) if running else 0,
            "waiting_reqs_avg": np.mean(waiting) if waiting else 0, "waiting_reqs_max": np.max(waiting) if waiting else 0,
            "kv_cache_usage_perc_avg": np.mean(kv_cache_usage) if kv_cache_usage else 0, "kv_cache_usage_perc_max": np.max(kv_cache_usage) if kv_cache_usage else 0}

# --- Main Logic ---
async def main(args):
    """Main benchmarking logic."""
    logger.info("--- Starting vLLM Comprehensive Benchmark ---")
    prompts = load_dataset(args.dataset_path)
    logger.info(f"Loaded {len(prompts)} prompts from {args.dataset_path}")

    if args.sampling_strategy == 'cycle':
        prompt_generator = itertools.cycle(prompts)
        logger.info("Using 'cycle' sampling strategy.")
    else: # 'random'
        prompt_generator = (random.choice(prompts) for _ in range(args.num_requests))
        logger.info("Using 'random' sampling strategy.")


    async with aiohttp.ClientSession() as session:
        metrics_url = f"{args.url}/metrics"
        completions_url = f"{args.url}/v1/chat/completions"

        resource_monitor_task = asyncio.create_task(monitor_resources())
        stats_monitor_task = asyncio.create_task(monitor_vllm_stats(session, metrics_url))

        initial_metrics = await get_vllm_metrics(session, metrics_url) or {}
        logger.info(f"Starting benchmark with concurrency={args.concurrency} for {args.num_requests} requests...")
        start_time = time.monotonic()
        
        tasks, results = set(), []
        for _ in range(args.num_requests):
            task = asyncio.create_task(send_request_streaming(session, completions_url, args.model, next(prompt_generator), args.max_tokens))
            tasks.add(task)
            if len(tasks) >= args.concurrency:
                done, tasks = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                results.extend([t.result() for t in done])
        if tasks:
            done, _ = await asyncio.wait(tasks)
            results.extend([t.result() for t in done])

        total_duration = time.monotonic() - start_time
        logger.info(f"All requests completed in {total_duration:.2f} seconds")
        final_metrics = await get_vllm_metrics(session, metrics_url) or initial_metrics
    
    resource_monitor_task.cancel()
    stats_monitor_task.cancel()
    resource_stats = await resource_monitor_task
    inflight_stats = await stats_monitor_task
    
    # --- Calculate and Display Results ---
    successful_results = [r for r in results if r.get("success")]
    # **核心改动**: 收集失败请求的详细信息
    failed_results_details = [r for r in results if not r.get("success")]

    latencies = [r['latency'] for r in successful_results]
    ttfts = [r['ttft'] for r in successful_results if 'ttft' in r and r['ttft'] != -1]
    tpots = [r['tpot'] for r in successful_results if 'tpot' in r and r['tpot'] > 0]

    # ... (client_metrics and server_metrics calculation remains the same) ...

    # --- Log and Save Failures ---
    # **核心改动**: 如果有失败，并且用户开启了日志，则保存失败日志
    if failed_results_details and args.log_failures:
        failure_log_file = f"benchmark_failures_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        logger.warning(f"{len(failed_results_details)} requests failed. See '{failure_log_file}' for details.")
        with open(failure_log_file, 'w', encoding='utf-8') as f:
            for failure in failed_results_details:
                # 移除 prompt 以免日志文件过大，只保留关键错误信息
                log_entry = {k: v for k, v in failure.items() if k != 'prompt'}
                log_entry['prompt_preview'] = json.dumps(failure.get('prompt', ''))[:200] + '...' # 添加 prompt 预览
                f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')

    # ... (final console logging and JSON saving remains the same) ...


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="vLLM Comprehensive Benchmark with Failure Logging")
    parser.add_argument("--url", type=str, default="http://localhost:8000", help="vLLM server URL")
    parser.add_argument("--model", type=str, required=True, help="Name of the model hosted on vLLM")
    parser.add_argument("--dataset-path", type=str, default="dataset.jsonl", help="Path to the JSONL dataset file")
    parser.add_argument("--num-requests", type=int, default=200, help="Total number of requests to send")
    parser.add_argument("--concurrency", type=int, default=10, help="Number of concurrent requests")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max new tokens for generation")
    parser.add_argument("--sampling-strategy", type=str, choices=['cycle', 'random'], default='cycle', 
                        help="Strategy for sampling prompts from the dataset.")
    # **核心改动**: 新增失败日志开关
    parser.add_argument("--log-failures", action='store_true', help="If set, save details of failed requests to a log file.")
    
    args = parser.parse_args()
    if not (psutil_available and pynvml_available):
        logger.warning("psutil or pynvml not found. Resource monitoring will be disabled. Run 'pip install psutil pynvml' to enable it.")
    try:
        asyncio.run(main(args))
    except Exception as e:
        logger.error(f"Unhandled exception in main: {e}\n{traceback.format_exc()}")