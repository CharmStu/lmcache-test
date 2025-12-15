import asyncio
import aiohttp
import json
import time
import argparse
import numpy as np
import itertools
import logging
from collections import deque
import psutil  # 用于资源监控
import traceback

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("vLLM-Benchmark")

# --- 辅助函数 ---
async def get_vllm_metrics(session, metrics_url):
    """从/metrics端点异步抓取所有vLLM相关的指标"""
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
    """递归转换NumPy类型为Python原生类型"""
    if isinstance(obj, np.generic):
        return obj.item()  # 将NumPy标量转换为Python原生类型
    elif isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_numpy_types(item) for item in obj)
    else:
        return obj

# --- 核心函数 ---
def load_dataset(path):
    """从 JSONL 文件加载数据集"""
    prompts = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
                prompts.append(data["messages"])
            except json.JSONDecodeError:
                logger.warning(f"Skipping invalid JSON line: {line.strip()}")
    return prompts

async def send_request(session, url, model, messages, max_tokens, retries=2):
    """异步发送单个请求并记录延迟（带重试机制）"""
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7
    }
    
    # 动态计算超时：基于输入长度
    prompt_length = len(json.dumps(messages))
    timeout_seconds = max(120, prompt_length // 500)  # 每500字符增加1秒超时
    
    for attempt in range(retries):
        start_time = time.monotonic()
        try:
            async with session.post(
                url, 
                json=payload, 
                timeout=aiohttp.ClientTimeout(total=timeout_seconds)
            ) as response:
                # 确保读取完整响应
                await response.json()
                end_time = time.monotonic()
                
                if response.status == 200:
                    return {
                        "latency": end_time - start_time,
                        "success": True,
                        "retries": attempt
                    }
                else:
                    logger.warning(f"Request failed with status {response.status}: {await response.text()}")
                    return {
                        "latency": end_time - start_time,
                        "success": False,
                        "status": response.status,
                        "retries": attempt
                    }
                    
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            end_time = time.monotonic()
            error_type = type(e).__name__
            logger.warning(f"Request attempt {attempt+1} failed: {error_type}({str(e)})")
            
            # 如果是最后一次尝试，返回错误
            if attempt == retries - 1:
                return {
                    "latency": end_time - start_time,
                    "success": False,
                    "error": error_type,
                    "retries": attempt
                }
            
            # 指数退避重试
            await asyncio.sleep(0.5 * (2 ** attempt))
    
    # 理论上不会执行到这里
    return {
        "latency": end_time - start_time,
        "success": False,
        "error": "Unknown error",
        "retries": retries
    }

async def get_gpu_utilization():
    """使用 nvidia-smi 命令获取 GPU 利用率"""
    cmd = "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits"
    proc = await asyncio.create_subprocess_shell(
        cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE
    )
    stdout, stderr = await proc.communicate()
    
    if proc.returncode == 0:
        try:
            return float(stdout.decode().strip())
        except ValueError:
            return 0.0
    else:
        logger.error(f"nvidia-smi failed: {stderr.decode()}")
        return 0.0

async def monitor_resources(interval=1):
    """监控系统资源使用情况"""
    gpu_utilization = []
    cpu_utilization = []
    memory_usage = []
    
    logger.info("Starting resource monitoring...")
    while True:
        try:
            # CPU 使用率
            cpu_percent = psutil.cpu_percent(interval=None)
            cpu_utilization.append(cpu_percent)
            
            # 内存使用
            memory = psutil.virtual_memory()
            memory_usage.append(memory.used / (1024 ** 3))  # GB
            
            # GPU 监控（需要安装nvidia-ml-py3）
            try:
                import pynvml
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                # gpu_util = await get_gpu_utilization()
                # gpu_utilization.append(gpu_util)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_utilization.append(util.gpu)
            except ImportError:
                pass
            except pynvml.NVMLError:
                pass
            
            await asyncio.sleep(interval)
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"Resource monitoring error: {str(e)}")
            await asyncio.sleep(interval)
    
    # 转换为Python原生类型
    stats = {
        "cpu_avg": np.mean(cpu_utilization).item() if cpu_utilization else 0,
        "cpu_max": np.max(cpu_utilization).item() if cpu_utilization else 0,
        "mem_avg": np.mean(memory_usage).item() if memory_usage else 0,
        "mem_max": np.max(memory_usage).item() if memory_usage else 0,
        "gpu_avg": np.mean(gpu_utilization).item() if gpu_utilization else 0,
        "gpu_max": np.max(gpu_utilization).item() if gpu_utilization else 0,
    }
    return stats

# --- 主逻辑 ---
async def main(args):
    """主压测逻辑"""
    logger.info("--- Starting vLLM Comprehensive Benchmark V3 ---")
    
    # 1. 加载数据集
    prompts = load_dataset(args.dataset_path)
    prompt_cycle = itertools.cycle(prompts)
    logger.info(f"Loaded {len(prompts)} prompts from {args.dataset_path}")
    
    # 2. 启动资源监控
    monitor_task = asyncio.create_task(monitor_resources())

    # 3. 初始化 aiohttp session 和 URL
    async with aiohttp.ClientSession() as session:
        metrics_url = f"{args.url}/metrics"
        completions_url = f"{args.url}/v1/chat/completions"

        # 4. 发送起始标记请求（确保服务端准备好）
        try:
            await session.post(
                completions_url,
                json={
                    "model": args.model,
                    "messages": [{"role": "system", "content": "BENCHMARK_START"}],
                    "max_tokens": 1
                },
                timeout=10
            )
        except Exception as e:
            logger.warning(f"Benchmark start marker failed: {str(e)}")

        # 5. 获取初始指标
        initial_metrics = await get_vllm_metrics(session, metrics_url)
        if not initial_metrics:
            logger.warning("Failed to get initial metrics. Proceeding anyway.")
            initial_metrics = {}

        logger.info(f"Starting benchmark with concurrency={args.concurrency} for {args.num_requests} requests...")
        start_time = time.monotonic()
        
        # 6. 创建并发任务（使用正确的并发控制）
        results = []
        tasks = set()
        request_count = 0
        
        # 使用队列控制并发
        while request_count < args.num_requests or tasks:
            # 创建新任务直到达到请求总数
            while request_count < args.num_requests and len(tasks) < args.concurrency:
                messages = next(prompt_cycle)
                task = asyncio.create_task(
                    send_request(session, completions_url, args.model, messages, args.max_tokens)
                )
                tasks.add(task)
                request_count += 1
                # 每100个请求打印进度
                if request_count % 100 == 0:
                    logger.info(f"Sent {request_count}/{args.num_requests} requests...")
            
            # 等待至少一个任务完成
            if tasks:
                done, pending = await asyncio.wait(
                    tasks, 
                    return_when=asyncio.FIRST_COMPLETED
                )
                tasks = pending
                
                # 收集结果并记录
                for task in done:
                    try:
                        result = task.result()
                        results.append(result)
                        if not result["success"]:
                            logger.warning(f"Request failed: {result.get('error', result.get('status', 'Unknown'))}")
                    except Exception as e:
                        logger.error(f"Task failed with exception: {str(e)}")
                        results.append({
                            "success": False,
                            "error": f"Exception: {str(e)}",
                            "latency": 0
                        })
        
        total_duration = time.monotonic() - start_time
        logger.info(f"All requests completed in {total_duration:.2f} seconds")

        # 7. 发送结束标记请求
        try:
            await session.post(
                completions_url,
                json={
                    "model": args.model,
                    "messages": [{"role": "system", "content": "BENCHMARK_END"}],
                    "max_tokens": 1
                },
                timeout=10
            )
        except Exception as e:
            logger.warning(f"Benchmark end marker failed: {str(e)}")

        # 8. 获取最终指标
        final_metrics = await get_vllm_metrics(session, metrics_url)
        if not final_metrics:
            logger.warning("Failed to get final metrics. Using initial values.")
            final_metrics = initial_metrics
    
    # 9. 停止资源监控并获取结果
    monitor_task.cancel()
    resource_stats = await monitor_task
    
    # --- 10. 计算并展示结果 ---
    
    # -- 客户端指标 --
    latencies = [r['latency'] for r in results if r['success']]
    successful_requests = len(latencies)
    failed_requests = len(results) - successful_requests
    retry_counts = [r.get('retries', 0) for r in results]

    logger.info("\n--- Client-side Metrics ---")
    logger.info(f"Total requests sent: {len(results)}")
    logger.info(f"Successful requests: {successful_requests} ({successful_requests/len(results)*100:.1f}%)")
    logger.info(f"Failed requests: {failed_requests} ({failed_requests/len(results)*100:.1f}%)")
    logger.info(f"Total retries: {sum(retry_counts)} (avg {np.mean(retry_counts).item():.2f} per request)")
    
    if latencies:
        total_latency = sum(latencies)
        avg_latency = np.mean(latencies).item()
        p50_latency = np.percentile(latencies, 50).item()
        p95_latency = np.percentile(latencies, 95).item()
        p99_latency = np.percentile(latencies, 99).item()
        
        # 计算吞吐量：总请求数 / 实际测试时长
        client_throughput = len(results) / total_duration

        logger.info(f"Total test duration: {total_duration:.2f} seconds")
        logger.info(f"Client-side throughput: {client_throughput:.2f} reqs/s")
        logger.info(f"Average latency: {avg_latency * 1000:.2f} ms")
        logger.info(f"Median (P50) latency: {p50_latency * 1000:.2f} ms")
        logger.info(f"P95 latency: {p95_latency * 1000:.2f} ms")
        logger.info(f"P99 latency: {p99_latency * 1000:.2f} ms")

    # -- 服务端指标 --
    logger.info("\n--- Server-side Metrics ---")
    requests_processed = final_metrics.get("vllm:e2e_request_latency_seconds_count", 0) - initial_metrics.get("vllm:e2e_request_latency_seconds_count", 0)
    prompt_tokens_processed = final_metrics.get("vllm:prompt_tokens_total", 0) - initial_metrics.get("vllm:prompt_tokens_total", 0)
    gen_tokens_processed = final_metrics.get("vllm:generation_tokens_total", 0) - initial_metrics.get("vllm:generation_tokens_total", 0)
    
    if requests_processed > 0:
        logger.info(f"Total requests processed by server: {int(requests_processed)}")
        logger.info(f"Total prompt tokens processed: {int(prompt_tokens_processed)}")
        logger.info(f"Total generation tokens processed: {int(gen_tokens_processed)}")
        logger.info(f"Server-side throughput: {requests_processed / total_duration:.2f} reqs/s")
        logger.info(f"Token generation rate: {gen_tokens_processed / total_duration:.2f} tokens/s")
    else:
        logger.warning("No requests were processed by the server according to metrics.")
    
    # -- 资源使用情况 --
    logger.info("\n--- Resource Utilization ---")
    logger.info(f"Average CPU usage: {resource_stats['cpu_avg']:.1f}% (Max: {resource_stats['cpu_max']:.1f}%)")
    logger.info(f"Average Memory usage: {resource_stats['mem_avg']:.2f} GB (Max: {resource_stats['mem_max']:.2f} GB)")
    if resource_stats['gpu_avg'] > 0:  # 只显示有GPU数据的情况
        logger.info(f"Average GPU usage: {resource_stats['gpu_avg']:.1f}% (Max: {resource_stats['gpu_max']:.1f}%)")
    else:
        logger.info("GPU monitoring not available or no GPU usage detected.")
    
    # 11. 保存详细结果到文件（确保所有NumPy类型已转换）
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    result_file = f"benchmark_results_{timestamp}.json"
    
    try:
        result_data = {
            "config": vars(args),
            "client_metrics": {
                "total_requests": len(results),
                "successful": successful_requests,
                "failed": failed_requests,
                "throughput": client_throughput if latencies else 0,
                "latency_avg": avg_latency if latencies else 0,
                "latency_p50": p50_latency if latencies else 0,
                "latency_p95": p95_latency if latencies else 0,
                "latency_p99": p99_latency if latencies else 0
            },
            "server_metrics": {
                "requests_processed": requests_processed,
                "prompt_tokens": prompt_tokens_processed,
                "gen_tokens": gen_tokens_processed
            },
            "resource_stats": resource_stats
        }
        
        # 转换所有NumPy类型为Python原生类型
        serializable_data = convert_numpy_types(result_data)
        
        with open(result_file, 'w') as f:
            json.dump(serializable_data, f, indent=2)
        
        logger.info(f"Benchmark results saved to {result_file}")
    except Exception as e:
        logger.error(f"Failed to save results: {str(e)}")
        logger.error(traceback.format_exc())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="vLLM Comprehensive Benchmark V3")
    parser.add_argument("--url", type=str, default="http://localhost:8000", help="vLLM server URL")
    parser.add_argument("--model", type=str, required=True, help="Name of the model hosted on vLLM")
    parser.add_argument("--dataset-path", type=str, default="dataset.jsonl", help="Path to the JSONL dataset file")
    parser.add_argument("--num-requests", type=int, default=200, help="Total number of requests to send")
    parser.add_argument("--concurrency", type=int, default=10, help="Number of concurrent requests")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max new tokens for generation")
    
    args = parser.parse_args()
    
    try:
        asyncio.run(main(args))
    except Exception as e:
        logger.error(f"Unhandled exception in main: {str(e)}")
        logger.error(traceback.format_exc())