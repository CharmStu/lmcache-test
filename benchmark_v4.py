import asyncio
import aiohttp
import json
import time
import argparse
import numpy as np
import itertools
import logging
import traceback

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
    elif isinstance(obj, tuple):
        return tuple(convert_numpy_types(item) for item in obj)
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
        "stream": True  # Enable streaming
    }
    
    request_start_time = time.monotonic()
    ttft = -1
    output_tokens = 0
    
    try:
        async with session.post(url, json=payload, timeout=120) as response:
            if response.status != 200:
                error_text = await response.text()
                logger.warning(f"Request failed with status {response.status}: {error_text}")
                return {"success": False, "status": response.status, "latency": time.monotonic() - request_start_time}

            async for chunk in response.content.iter_any():
                if ttft == -1: # First chunk received
                    ttft = time.monotonic() - request_start_time
                
                # Process chunk to count tokens (simplified)
                # Note: A more accurate token count would require a tokenizer
                # This is an approximation based on choices array length.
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
                    pass # Ignore malformed chunks

            request_end_time = time.monotonic()
            total_latency = request_end_time - request_start_time
            
            # Calculate TPOT only if tokens were generated
            tpot = (total_latency - ttft) / output_tokens if output_tokens > 0 and ttft != -1 else 0

            return {
                "success": True,
                "latency": total_latency,
                "ttft": ttft,
                "tpot": tpot,
                "output_tokens": output_tokens
            }

    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        error_type = type(e).__name__
        logger.warning(f"Request failed: {error_type}({str(e)})")
        return {
            "success": False,
            "error": error_type,
            "latency": time.monotonic() - request_start_time
        }

async def monitor_resources(interval=1):
    """Monitors system resource usage."""
    gpu_util, cpu_util, mem_usage = [], [], []
    logger.info("Starting resource monitoring...")
    
    while True:
        try:
            if psutil_available:
                cpu_util.append(psutil.cpu_percent(interval=None))
                mem_usage.append(psutil.virtual_memory().used / (1024 ** 3)) # GB
            
            if pynvml_available:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_util.append(util.gpu)
            
            await asyncio.sleep(interval)
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"Resource monitoring error: {str(e)}")
            await asyncio.sleep(interval)
            
    stats = {
        "cpu_avg": np.mean(cpu_util).item() if cpu_util else 0,
        "cpu_max": np.max(cpu_util).item() if cpu_util else 0,
        "mem_avg": np.mean(mem_usage).item() if mem_usage else 0,
        "mem_max": np.max(mem_usage).item() if mem_usage else 0,
        "gpu_avg": np.mean(gpu_util).item() if gpu_util else 0,
        "gpu_max": np.max(gpu_util).item() if gpu_util else 0,
    }
    return stats

# --- Main Logic ---
async def main(args):
    """Main benchmarking logic."""
    logger.info("--- Starting vLLM Comprehensive Benchmark V4 ---")
    
    prompts = load_dataset(args.dataset_path)
    prompt_cycle = itertools.cycle(prompts)
    logger.info(f"Loaded {len(prompts)} prompts from {args.dataset_path}")
    
    monitor_task = asyncio.create_task(monitor_resources())

    async with aiohttp.ClientSession() as session:
        metrics_url = f"{args.url}/metrics"
        completions_url = f"{args.url}/v1/chat/completions"

        initial_metrics = await get_vllm_metrics(session, metrics_url) or {}

        logger.info(f"Starting benchmark with concurrency={args.concurrency} for {args.num_requests} requests...")
        start_time = time.monotonic()
        
        tasks = set()
        results = []
        for i in range(args.num_requests):
            messages = next(prompt_cycle)
            task = asyncio.create_task(
                send_request_streaming(session, completions_url, args.model, messages, args.max_tokens)
            )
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
    
    monitor_task.cancel()
    resource_stats = await monitor_task
    
    # --- Calculate and Display Results ---
    successful_results = [r for r in results if r.get("success")]
    failed_requests = len(results) - len(successful_results)
    
    # --- Client Metrics ---
    latencies = [r['latency'] for r in successful_results]
    ttfts = [r['ttft'] for r in successful_results if 'ttft' in r and r['ttft'] != -1]
    tpots = [r['tpot'] for r in successful_results if 'tpot' in r and r['tpot'] > 0]
    
    client_metrics = {
        "total_requests": len(results),
        "successful": len(successful_results),
        "failed": failed_requests,
        "qps": len(results) / total_duration if total_duration > 0 else 0,
    }

    if latencies:
        client_metrics.update({
            "latency_avg": np.mean(latencies),
            "latency_p50": np.percentile(latencies, 50),
            "latency_p95": np.percentile(latencies, 95),
            "latency_p99": np.percentile(latencies, 99),
        })
    if ttfts:
        client_metrics.update({
            "ttft_avg": np.mean(ttfts),
            "ttft_p50": np.percentile(ttfts, 50),
            "ttft_p95": np.percentile(ttfts, 95),
        })
    if tpots:
        client_metrics.update({
            "tpot_avg": np.mean(tpots),
            "tpot_p50": np.percentile(tpots, 50),
            "tpot_p95": np.percentile(tpots, 95),
        })

    logger.info("\n--- Client-side Metrics ---")
    logger.info(f"Total test duration: {total_duration:.2f} seconds")
    logger.info(f"Successful requests: {client_metrics['successful']}/{client_metrics['total_requests']}")
    logger.info(f"QPS (Queries Per Second): {client_metrics['qps']:.2f}")
    if latencies:
        logger.info(f"Avg Latency: {client_metrics['latency_avg']*1000:.2f} ms | P95: {client_metrics['latency_p95']*1000:.2f} ms")
    if ttfts:
        logger.info(f"Avg TTFT: {client_metrics['ttft_avg']*1000:.2f} ms | P95: {client_metrics['ttft_p95']*1000:.2f} ms")
    if tpots:
        logger.info(f"Avg TPOT: {client_metrics['tpot_avg']*1000:.2f} ms | P95: {client_metrics['tpot_p95']*1000:.2f} ms")

    # --- Server-side Metrics ---
    requests_processed = final_metrics.get("vllm:e2e_request_latency_seconds_count", 0) - initial_metrics.get("vllm:e2e_request_latency_seconds_count", 0)
    prompt_tokens_processed = final_metrics.get("vllm:prompt_tokens_total", 0) - initial_metrics.get("vllm:prompt_tokens_total", 0)
    gen_tokens_processed = final_metrics.get("vllm:generation_tokens_total", 0) - initial_metrics.get("vllm:generation_tokens_total", 0)
    
    server_metrics = {
        "requests_processed": requests_processed,
        "prompt_tokens": prompt_tokens_processed,
        "gen_tokens": gen_tokens_processed,
        "token_gen_rate": gen_tokens_processed / total_duration if total_duration > 0 else 0
    }
    
    logger.info("\n--- Server-side Metrics ---")
    logger.info(f"Total prompt tokens processed: {int(server_metrics['prompt_tokens'])}")
    logger.info(f"Total generation tokens processed: {int(server_metrics['gen_tokens'])}")
    logger.info(f"Token generation rate: {server_metrics['token_gen_rate']:.2f} tokens/s")
    
    # --- Resource Utilization ---
    logger.info("\n--- Resource Utilization ---")
    logger.info(f"Average CPU usage: {resource_stats['cpu_avg']:.1f}% (Max: {resource_stats['cpu_max']:.1f}%)")
    logger.info(f"Average Memory usage: {resource_stats['mem_avg']:.2f} GB (Max: {resource_stats['mem_max']:.2f} GB)")
    if resource_stats['gpu_avg'] > 0:
        logger.info(f"Average GPU usage: {resource_stats['gpu_avg']:.1f}% (Max: {resource_stats['gpu_max']:.1f}%)")
    
    # --- Save Results ---
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    result_file = f"benchmark_results_{timestamp}.json"
    
    try:
        result_data = {
            "config": vars(args),
            "client_metrics": client_metrics,
            "server_metrics": server_metrics,
            "resource_stats": resource_stats
        }
        
        with open(result_file, 'w') as f:
            json.dump(convert_numpy_types(result_data), f, indent=2)
        
        logger.info(f"Benchmark results saved to {result_file}")
    except Exception as e:
        logger.error(f"Failed to save results: {str(e)}\n{traceback.format_exc()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="vLLM Comprehensive Benchmark V4")
    parser.add_argument("--url", type=str, default="http://localhost:8000", help="vLLM server URL")
    parser.add_argument("--model", type=str, required=True, help="Name of the model hosted on vLLM")
    parser.add_argument("--dataset-path", type=str, default="dataset.jsonl", help="Path to the JSONL dataset file")
    parser.add_argument("--num-requests", type=int, default=200, help="Total number of requests to send")
    parser.add_argument("--concurrency", type=int, default=10, help="Number of concurrent requests")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max new tokens for generation")
    
    args = parser.parse_args()
    
    if not (psutil_available and pynvml_available):
        logger.warning("psutil or pynvml not found. Resource monitoring will be disabled.")
        logger.warning("Please run 'pip install psutil pynvml' to enable it.")

    try:
        asyncio.run(main(args))
    except Exception as e:
        logger.error(f"Unhandled exception in main: {str(e)}\n{traceback.format_exc()}")
