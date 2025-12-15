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
    """Asynchronously fetches vLLM and LMCache metrics from the /metrics endpoint."""
    metrics = {}
    try:
        async with session.get(metrics_url, timeout=10) as response:
            response.raise_for_status()
            text = await response.text()
            for line in text.splitlines():
                # MODIFIED: Accept both vllm: and lmcache: prefixes
                if line.startswith(("vllm:", "lmcache:")) and not line.startswith("#"):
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
                error_text = await response.text()
                if "maximum context length" in error_text:
                    logger.warning(f"Request failed due to excessive length. Prompt size was likely too large.")
                else:
                    logger.warning(f"Request failed with status {response.status}: {error_text}")
                return {"success": False, "status": response.status, "latency": time.monotonic() - request_start_time}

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
        return {"success": False, "error": type(e).__name__, "latency": time.monotonic() - request_start_time}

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
    """Monitors vLLM's and LMCache's internal 'in-flight' metrics during the benchmark."""
    running, waiting, kv_cache_usage = [], [], []
    # ADDED: List for LMCache usage
    lmcache_local_usage = []
    
    logger.info("Starting vLLM & LMCache in-flight stats monitoring...")
    while True:
        try:
            metrics = await get_vllm_metrics(session, metrics_url)
            if metrics:
                running.append(metrics.get("vllm:num_requests_running", 0))
                waiting.append(metrics.get("vllm:num_requests_waiting", 0))
                kv_cache_usage.append(metrics.get("vllm:kv_cache_usage_perc", 0) * 100)
                # ADDED: Track LMCache usage and convert from Bytes to Megabytes
                lmcache_local_usage.append(metrics.get("lmcache:local_cache_usage", 0) / (1024**2))

            await asyncio.sleep(interval)
        except asyncio.CancelledError: break
        except Exception as e: logger.error(f"vLLM stats monitoring error: {e}")
    
    # ADDED: Include LMCache stats in the return value
    return {"running_reqs_avg": np.mean(running) if running else 0, "running_reqs_max": np.max(running) if running else 0,
            "waiting_reqs_avg": np.mean(waiting) if waiting else 0, "waiting_reqs_max": np.max(waiting) if waiting else 0,
            "kv_cache_usage_perc_avg": np.mean(kv_cache_usage) if kv_cache_usage else 0, "kv_cache_usage_perc_max": np.max(kv_cache_usage) if kv_cache_usage else 0,
            "lmcache_local_usage_mb_avg": np.mean(lmcache_local_usage) if lmcache_local_usage else 0, "lmcache_local_usage_mb_max": np.max(lmcache_local_usage) if lmcache_local_usage else 0
           }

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
        for i in range(args.num_requests):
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
    
    successful_results = [r for r in results if r.get("success")]
    latencies = [r['latency'] for r in successful_results]
    ttfts = [r['ttft'] for r in successful_results if 'ttft' in r and r['ttft'] != -1]
    tpots = [r['tpot'] for r in successful_results if 'tpot' in r and r['tpot'] > 0]

    client_metrics = {
        "total_requests": len(results), "successful": len(successful_results), "failed": len(results) - len(successful_results),
        "throughput_qps": len(results) / total_duration if total_duration > 0 else 0,
        "latency_avg_s": np.mean(latencies) if latencies else 0, "latency_p50_s": np.percentile(latencies, 50) if latencies else 0,
        "latency_p95_s": np.percentile(latencies, 95) if latencies else 0, "latency_p99_s": np.percentile(latencies, 99) if latencies else 0,
        "ttft_avg_ms": np.mean(ttfts) * 1000 if ttfts else 0, "ttft_p50_ms": np.percentile(ttfts, 50) * 1000 if ttfts else 0,
        "ttft_p95_ms": np.percentile(ttfts, 95) * 1000 if ttfts else 0,
        "tpot_avg_ms": np.mean(tpots) * 1000 if tpots else 0, "tpot_p50_ms": np.percentile(tpots, 50) * 1000 if tpots else 0,
        "tpot_p95_ms": np.percentile(tpots, 95) * 1000 if tpots else 0,
    }

    prompt_tokens = final_metrics.get("vllm:prompt_tokens_total", 0) - initial_metrics.get("vllm:prompt_tokens_total", 0)
    gen_tokens = final_metrics.get("vllm:generation_tokens_total", 0) - initial_metrics.get("vllm:generation_tokens_total", 0)
    
    initial_hits = initial_metrics.get("vllm:prefix_cache_hits_total", 0)
    final_hits = final_metrics.get("vllm:prefix_cache_hits_total", 0)
    initial_queries = initial_metrics.get("vllm:prefix_cache_queries_total", 0)
    final_queries = final_metrics.get("vllm:prefix_cache_queries_total", 0)
    delta_hits = final_hits - initial_hits
    delta_queries = final_queries - initial_queries
    prefix_cache_hit_rate = (delta_hits / delta_queries) * 100 if delta_queries > 0 else 0

    server_metrics = {
        "prompt_throughput_tokens_per_s": prompt_tokens / total_duration if total_duration > 0 else 0,
        "generation_throughput_tokens_per_s": gen_tokens / total_duration if total_duration > 0 else 0,
        "prefix_cache_hit_rate_perc": prefix_cache_hit_rate,
    }
    
    # ADDED: LMCache Metrics Calculation
    initial_hits_tokens = initial_metrics.get("lmcache:num_hit_tokens_total", 0)
    final_hits_tokens = final_metrics.get("lmcache:num_hit_tokens_total", 0)
    initial_requested_tokens = initial_metrics.get("lmcache:num_requested_tokens_total", 0)
    final_requested_tokens = final_metrics.get("lmcache:num_requested_tokens_total", 0)
    
    delta_hit_tokens = final_hits_tokens - initial_hits_tokens
    delta_requested_tokens = final_requested_tokens - initial_requested_tokens
    lmcache_token_hit_rate = (delta_hit_tokens / delta_requested_tokens) * 100 if delta_requested_tokens > 0 else 0
    server_metrics["lmcache_token_hit_rate_perc"] = lmcache_token_hit_rate

    logger.info("\n--- Throughput ---")
    logger.info(f"Queries per second (QPS): {client_metrics['throughput_qps']:.2f} reqs/s")
    logger.info(f"Prompt token throughput: {server_metrics['prompt_throughput_tokens_per_s']:.2f} tokens/s")
    logger.info(f"Generation token throughput: {server_metrics['generation_throughput_tokens_per_s']:.2f} tokens/s")
    
    logger.info("\n--- Latency (End-to-End) ---")
    logger.info(f"Avg: {client_metrics['latency_avg_s']:.2f} s | P50: {client_metrics['latency_p50_s']:.2f} s | P95: {client_metrics['latency_p95_s']:.2f} s | P99: {client_metrics['latency_p99_s']:.2f} s")
    
    logger.info("\n--- Latency (Per-Request Breakdown) ---")
    logger.info(f"Avg TTFT: {client_metrics['ttft_avg_ms']:.2f} ms | P95: {client_metrics['ttft_p95_ms']:.2f} ms")
    logger.info(f"Avg TPOT: {client_metrics['tpot_avg_ms']:.2f} ms | P95: {client_metrics['tpot_p95_ms']:.2f} ms")

    logger.info("\n--- Server In-flight Stats ---")
    logger.info(f"Avg/Max Running Requests: {inflight_stats['running_reqs_avg']:.2f} / {inflight_stats['running_reqs_max']:.2f}")
    logger.info(f"Avg/Max Waiting Requests: {inflight_stats['waiting_reqs_avg']:.2f} / {inflight_stats['waiting_reqs_max']:.2f}")
    logger.info(f"Avg/Max GPU KV Cache Usage: {inflight_stats['kv_cache_usage_perc_avg']:.2f}% / {inflight_stats['kv_cache_usage_perc_max']:.2f}%")

    # ADDED: LMCache Logging Output
    logger.info("\n--- Server Caching ---")
    logger.info(f"Prefix Cache Hit Rate: {server_metrics['prefix_cache_hit_rate_perc']:.2f}%")
    logger.info(f"LMCache Token Hit Rate: {server_metrics['lmcache_token_hit_rate_perc']:.2f}%")
    logger.info(f"Avg/Max LMCache Local Usage: {inflight_stats['lmcache_local_usage_mb_avg']:.2f} MB / {inflight_stats['lmcache_local_usage_mb_max']:.2f} MB")

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    result_file = f"benchmark_results_{timestamp}.json"
    try:
        client_metrics = {k: round(v, 4) if isinstance(v, float) else v for k, v in client_metrics.items()}
        server_metrics = {k: round(v, 4) if isinstance(v, float) else v for k, v in server_metrics.items()}
        inflight_stats = {k: round(v, 4) if isinstance(v, float) else v for k, v in inflight_stats.items()}
        resource_stats = {k: round(v, 4) if isinstance(v, float) else v for k, v in resource_stats.items()}

        result_data = {"config": vars(args), "client_metrics": client_metrics, "server_metrics_cumulative": server_metrics, 
                       "server_metrics_inflight": inflight_stats, "resource_stats": resource_stats}
        with open(result_file, 'w') as f:
            json.dump(convert_numpy_types(result_data), f, indent=2)
        logger.info(f"\nBenchmark results saved to {result_file}")
    except Exception as e:
        logger.error(f"Failed to save results: {e}\n{traceback.format_exc()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="vLLM & LMCache Comprehensive Benchmark")
    parser.add_argument("--url", type=str, default="http://localhost:8008", help="vLLM server URL (e.g., http://localhost:8008)")
    parser.add_argument("--model", type=str, required=True, help="Name of the model hosted on vLLM")
    parser.add_argument("--dataset-path", type=str, required=True, help="Path to the JSONL dataset file")
    parser.add_argument("--num-requests", type=int, default=200, help="Total number of requests to send")
    parser.add_argument("--concurrency", type=int, default=10, help="Number of concurrent requests")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max new tokens for generation")
    parser.add_argument("--sampling-strategy", type=str, choices=['cycle', 'random'], default='cycle', 
                        help="Strategy for sampling prompts: 'cycle' for sequential repetition, 'random' for random selection.")
    
    args = parser.parse_args()
    if not (psutil_available and pynvml_available):
        logger.warning("psutil or pynvml not found. Resource monitoring will be disabled. Run 'pip install psutil pynvml' to enable it.")
    try:
        asyncio.run(main(args))
    except Exception as e:
        logger.error(f"Unhandled exception in main: {e}\n{traceback.format_exc()}")
