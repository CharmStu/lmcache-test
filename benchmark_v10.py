#!/usr/bin/env python3
"""vLLM & LMCache Comprehensive Benchmark Tool."""

import asyncio
import argparse
import json
import logging
import random
import time
import traceback
from dataclasses import dataclass, field, asdict
from typing import Optional, Iterator, Any
from contextlib import asynccontextmanager

import aiohttp
import numpy as np

# Optional dependencies for resource monitoring
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    psutil = None

try:
    import pynvml
    pynvml.nvmlInit()
    PYNVML_AVAILABLE = True
except (ImportError, Exception):
    PYNVML_AVAILABLE = False
    pynvml = None

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("vLLM-Benchmark")

# Constants
BYTES_PER_MB = 1024 ** 2
BYTES_PER_GB = 1024 ** 3
MS_PER_SEC = 1000


# --- Data Classes ---
@dataclass
class RequestResult:
    """Result of a single request."""
    success: bool
    latency: float
    ttft: float = -1.0
    tpot: float = 0.0
    output_tokens: int = 0
    status: Optional[int] = None
    error: Optional[str] = None


@dataclass
class ResourceStats:
    """Hardware resource statistics."""
    cpu_avg_perc: float = 0.0
    cpu_max_perc: float = 0.0
    mem_avg_gb: float = 0.0
    mem_max_gb: float = 0.0
    gpu_avg_perc: float = 0.0
    gpu_max_perc: float = 0.0


@dataclass
class InflightStats:
    """vLLM in-flight statistics."""
    running_reqs_avg: float = 0.0
    running_reqs_max: float = 0.0
    waiting_reqs_avg: float = 0.0
    waiting_reqs_max: float = 0.0
    kv_cache_usage_perc_avg: float = 0.0
    kv_cache_usage_perc_max: float = 0.0
    lmcache_local_usage_mb_avg: float = 0.0
    lmcache_local_usage_mb_max: float = 0.0


@dataclass
class BenchmarkConfig:
    """Benchmark configuration."""
    url: str
    model: str
    dataset_path: str
    num_requests: int
    concurrency: int
    max_tokens: int
    sampling_strategy: str
    request_timeout: int = 120
    metrics_timeout: int = 10
    monitor_interval: float = 1.0
    stats_interval: float = 2.0


@dataclass
class MetricsCollector:
    """Collects and aggregates metrics data."""
    data: list = field(default_factory=list)
    
    def append(self, value: float) -> None:
        self.data.append(value)
    
    @property
    def mean(self) -> float:
        return float(np.mean(self.data)) if self.data else 0.0
    
    @property
    def max(self) -> float:
        return float(np.max(self.data)) if self.data else 0.0
    
    def percentile(self, p: float) -> float:
        return float(np.percentile(self.data, p)) if self.data else 0.0


# --- Helper Functions ---
def parse_metric_line(line: str) -> tuple[Optional[str], Optional[float]]:
    """Parse a single Prometheus metric line."""
    if not line or line.startswith("#"):
        return None, None
    if not line.startswith(("vllm:", "lmcache:")):
        return None, None
    
    parts = line.split()
    if len(parts) < 2:
        return None, None
    
    try:
        metric_name = parts[0].split('{')[0]
        value = float(parts[-1])
        return metric_name, value
    except (ValueError, IndexError):
        return None, None


async def fetch_metrics(
    session: aiohttp.ClientSession,
    metrics_url: str,
    timeout: int = 10
) -> Optional[dict[str, float]]:
    """Fetch vLLM and LMCache metrics from the /metrics endpoint."""
    try:
        async with session.get(metrics_url, timeout=timeout) as response:
            response.raise_for_status()
            text = await response.text()
            
            metrics = {}
            for line in text.splitlines():
                name, value = parse_metric_line(line)
                if name is not None:
                    metrics[name] = value
            return metrics
            
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        logger.error(f"Error fetching metrics: {e}")
        return None


def convert_numpy_types(obj: Any) -> Any:
    """Recursively convert NumPy types to native Python types."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    return obj


def round_dict_values(d: dict, decimals: int = 4) -> dict:
    """Round all float values in a dictionary."""
    return {
        k: round(v, decimals) if isinstance(v, float) else v
        for k, v in d.items()
    }


def compute_percentile_stats(values: list[float], name: str, unit: str, scale: float = 1.0) -> dict:
    """Compute common percentile statistics for a list of values."""
    if not values:
        return {
            f"{name}_avg_{unit}": 0.0,
            f"{name}_p50_{unit}": 0.0,
            f"{name}_p95_{unit}": 0.0,
            f"{name}_p99_{unit}": 0.0,
        }
    
    arr = np.array(values) * scale
    return {
        f"{name}_avg_{unit}": float(np.mean(arr)),
        f"{name}_p50_{unit}": float(np.percentile(arr, 50)),
        f"{name}_p95_{unit}": float(np.percentile(arr, 95)),
        f"{name}_p99_{unit}": float(np.percentile(arr, 99)),
    }


# --- Core Functions ---
def load_dataset(path: str) -> list[list[dict]]:
    """Load prompts from a JSONL file."""
    prompts = []
    with open(path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                prompts.append(data["messages"])
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning(f"Skipping invalid line {line_num}: {e}")
    return prompts


def create_prompt_generator(
    prompts: list,
    strategy: str,
    num_requests: int
) -> Iterator:
    """Create a prompt generator based on the sampling strategy."""
    if strategy == 'cycle':
        # Use itertools.islice to limit cycle iterations
        import itertools
        return itertools.islice(itertools.cycle(prompts), num_requests)
    return (random.choice(prompts) for _ in range(num_requests))


async def send_streaming_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    timeout: int = 120
) -> RequestResult:
    """Send a single streaming request and record detailed metrics."""
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": True
    }
    
    request_start = time.monotonic()
    ttft = -1.0
    output_tokens = 0
    
    try:
        async with session.post(url, json=payload, timeout=timeout) as response:
            if response.status != 200:
                error_text = await response.text()
                if "maximum context length" in error_text:
                    logger.warning("Request failed: prompt too large for context window")
                else:
                    logger.warning(f"Request failed with status {response.status}: {error_text[:200]}")
                return RequestResult(
                    success=False,
                    status=response.status,
                    latency=time.monotonic() - request_start
                )
            
            async for chunk in response.content.iter_any():
                if ttft < 0:
                    ttft = time.monotonic() - request_start
                
                try:
                    for line in chunk.decode('utf-8').splitlines():
                        if line.startswith("data:"):
                            content = line[5:].strip()
                            if content and content != "[DONE]":
                                data = json.loads(content)
                                if data.get("choices"):
                                    output_tokens += 1
                except (json.JSONDecodeError, UnicodeDecodeError):
                    pass
            
            total_latency = time.monotonic() - request_start
            tpot = 0.0
            if output_tokens > 0 and ttft >= 0:
                tpot = (total_latency - ttft) / output_tokens
            
            return RequestResult(
                success=True,
                latency=total_latency,
                ttft=ttft,
                tpot=tpot,
                output_tokens=output_tokens
            )
    
    except asyncio.TimeoutError:
        return RequestResult(
            success=False,
            error="Timeout",
            latency=time.monotonic() - request_start
        )
    except aiohttp.ClientError as e:
        return RequestResult(
            success=False,
            error=type(e).__name__,
            latency=time.monotonic() - request_start
        )


class BackgroundMonitor:
    """Base class for background monitoring tasks."""
    
    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self._task: Optional[asyncio.Task] = None
    
    async def _monitor_loop(self) -> Any:
        """Override in subclasses."""
        raise NotImplementedError
    
    def start(self) -> None:
        """Start the monitoring task."""
        self._task = asyncio.create_task(self._monitor_loop())
    
    async def stop(self) -> Any:
        """Stop and return collected data."""
        if self._task:
            self._task.cancel()
            try:
                return await self._task
            except asyncio.CancelledError:
                return await self._get_results()
        return await self._get_results()
    
    async def _get_results(self) -> Any:
        """Override to return final results."""
        raise NotImplementedError


class ResourceMonitor(BackgroundMonitor):
    """Monitor system hardware resource usage."""
    
    def __init__(self, interval: float = 1.0):
        super().__init__(interval)
        self.cpu_util = MetricsCollector()
        self.mem_usage = MetricsCollector()
        self.gpu_util = MetricsCollector()
    
    async def _monitor_loop(self) -> ResourceStats:
        logger.info("Starting hardware resource monitoring...")
        while True:
            try:
                if PSUTIL_AVAILABLE:
                    self.cpu_util.append(psutil.cpu_percent(interval=None))
                    self.mem_usage.append(psutil.virtual_memory().used / BYTES_PER_GB)
                
                if PYNVML_AVAILABLE:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    self.gpu_util.append(util.gpu)
                
                await asyncio.sleep(self.interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Resource monitoring error: {e}")
        
        return await self._get_results()
    
    async def _get_results(self) -> ResourceStats:
        return ResourceStats(
            cpu_avg_perc=self.cpu_util.mean,
            cpu_max_perc=self.cpu_util.max,
            mem_avg_gb=self.mem_usage.mean,
            mem_max_gb=self.mem_usage.max,
            gpu_avg_perc=self.gpu_util.mean,
            gpu_max_perc=self.gpu_util.max
        )


class VLLMStatsMonitor(BackgroundMonitor):
    """Monitor vLLM's and LMCache's internal metrics."""
    
    def __init__(
        self,
        session: aiohttp.ClientSession,
        metrics_url: str,
        interval: float = 2.0
    ):
        super().__init__(interval)
        self.session = session
        self.metrics_url = metrics_url
        self.running = MetricsCollector()
        self.waiting = MetricsCollector()
        self.kv_cache = MetricsCollector()
        self.lmcache_local = MetricsCollector()
    
    async def _monitor_loop(self) -> InflightStats:
        logger.info("Starting vLLM & LMCache in-flight stats monitoring...")
        while True:
            try:
                metrics = await fetch_metrics(self.session, self.metrics_url)
                if metrics:
                    self.running.append(metrics.get("vllm:num_requests_running", 0))
                    self.waiting.append(metrics.get("vllm:num_requests_waiting", 0))
                    self.kv_cache.append(metrics.get("vllm:kv_cache_usage_perc", 0) * 100)
                    self.lmcache_local.append(
                        metrics.get("lmcache:local_cache_usage", 0) / BYTES_PER_MB
                    )
                
                await asyncio.sleep(self.interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"vLLM stats monitoring error: {e}")
        
        return await self._get_results()
    
    async def _get_results(self) -> InflightStats:
        return InflightStats(
            running_reqs_avg=self.running.mean,
            running_reqs_max=self.running.max,
            waiting_reqs_avg=self.waiting.mean,
            waiting_reqs_max=self.waiting.max,
            kv_cache_usage_perc_avg=self.kv_cache.mean,
            kv_cache_usage_perc_max=self.kv_cache.max,
            lmcache_local_usage_mb_avg=self.lmcache_local.mean,
            lmcache_local_usage_mb_max=self.lmcache_local.max
        )


class RequestDispatcher:
    """Dispatch requests with controlled concurrency."""
    
    def __init__(
        self,
        session: aiohttp.ClientSession,
        config: BenchmarkConfig,
        prompts: Iterator
    ):
        self.session = session
        self.config = config
        self.prompts = prompts
        self.completions_url = f"{config.url}/v1/chat/completions"
    
    async def run(self) -> list[RequestResult]:
        """Execute all requests with concurrency control."""
        pending: set[asyncio.Task] = set()
        results: list[RequestResult] = []
        
        for _ in range(self.config.num_requests):
            prompt = next(self.prompts)
            task = asyncio.create_task(
                send_streaming_request(
                    self.session,
                    self.completions_url,
                    self.config.model,
                    prompt,
                    self.config.max_tokens,
                    self.config.request_timeout
                )
            )
            pending.add(task)
            
            if len(pending) >= self.config.concurrency:
                done, pending = await asyncio.wait(
                    pending,
                    return_when=asyncio.FIRST_COMPLETED
                )
                results.extend(t.result() for t in done)
        
        if pending:
            done, _ = await asyncio.wait(pending)
            results.extend(t.result() for t in done)
        
        return results


def calculate_client_metrics(
    results: list[RequestResult],
    duration: float
) -> dict[str, float]:
    """Calculate client-side metrics from results."""
    successful = [r for r in results if r.success]
    
    latencies = [r.latency for r in successful]
    ttfts = [r.ttft for r in successful if r.ttft >= 0]
    tpots = [r.tpot for r in successful if r.tpot > 0]
    
    metrics = {
        "total_requests": len(results),
        "successful": len(successful),
        "failed": len(results) - len(successful),
        "throughput_qps": len(results) / duration if duration > 0 else 0.0,
    }
    
    # Latency stats
    latency_stats = compute_percentile_stats(latencies, "latency", "s")
    metrics.update(latency_stats)
    
    # TTFT stats (in milliseconds)
    if ttfts:
        metrics["ttft_avg_ms"] = float(np.mean(ttfts)) * MS_PER_SEC
        metrics["ttft_p50_ms"] = float(np.percentile(ttfts, 50)) * MS_PER_SEC
        metrics["ttft_p95_ms"] = float(np.percentile(ttfts, 95)) * MS_PER_SEC
    else:
        metrics.update({"ttft_avg_ms": 0.0, "ttft_p50_ms": 0.0, "ttft_p95_ms": 0.0})
    
    # TPOT stats (in milliseconds)
    if tpots:
        metrics["tpot_avg_ms"] = float(np.mean(tpots)) * MS_PER_SEC
        metrics["tpot_p50_ms"] = float(np.percentile(tpots, 50)) * MS_PER_SEC
        metrics["tpot_p95_ms"] = float(np.percentile(tpots, 95)) * MS_PER_SEC
    else:
        metrics.update({"tpot_avg_ms": 0.0, "tpot_p50_ms": 0.0, "tpot_p95_ms": 0.0})
    
    return metrics


def calculate_server_metrics(
    initial: dict[str, float],
    final: dict[str, float],
    duration: float
) -> dict[str, float]:
    """Calculate server-side metrics from before/after snapshots."""
    
    def delta(key: str) -> float:
        return final.get(key, 0) - initial.get(key, 0)
    
    prompt_tokens = delta("vllm:prompt_tokens_total")
    gen_tokens = delta("vllm:generation_tokens_total")
    
    # Prefix cache hit rate
    delta_hits = delta("vllm:prefix_cache_hits_total")
    delta_queries = delta("vllm:prefix_cache_queries_total")
    prefix_cache_hit_rate = (delta_hits / delta_queries * 100) if delta_queries > 0 else 0.0
    
    # LMCache token hit rate
    delta_hit_tokens = delta("lmcache:num_hit_tokens_total")
    delta_requested_tokens = delta("lmcache:num_requested_tokens_total")
    lmcache_hit_rate = (delta_hit_tokens / delta_requested_tokens * 100) if delta_requested_tokens > 0 else 0.0
    
    return {
        "prompt_throughput_tokens_per_s": prompt_tokens / duration if duration > 0 else 0.0,
        "generation_throughput_tokens_per_s": gen_tokens / duration if duration > 0 else 0.0,
        "prefix_cache_hit_rate_perc": prefix_cache_hit_rate,
        "lmcache_token_hit_rate_perc": lmcache_hit_rate,
    }


def log_results(
    client_metrics: dict,
    server_metrics: dict,
    inflight_stats: InflightStats
) -> None:
    """Log benchmark results in a formatted manner."""
    
    logger.info("\n--- Throughput ---")
    logger.info(f"Queries per second (QPS): {client_metrics['throughput_qps']:.2f} reqs/s")
    logger.info(f"Prompt token throughput: {server_metrics['prompt_throughput_tokens_per_s']:.2f} tokens/s")
    logger.info(f"Generation token throughput: {server_metrics['generation_throughput_tokens_per_s']:.2f} tokens/s")
    
    logger.info("\n--- Latency (End-to-End) ---")
    logger.info(
        f"Avg: {client_metrics['latency_avg_s']:.2f} s | "
        f"P50: {client_metrics['latency_p50_s']:.2f} s | "
        f"P95: {client_metrics['latency_p95_s']:.2f} s | "
        f"P99: {client_metrics['latency_p99_s']:.2f} s"
    )
    
    logger.info("\n--- Latency (Per-Request Breakdown) ---")
    logger.info(f"Avg TTFT: {client_metrics['ttft_avg_ms']:.2f} ms | P95: {client_metrics['ttft_p95_ms']:.2f} ms")
    logger.info(f"Avg TPOT: {client_metrics['tpot_avg_ms']:.2f} ms | P95: {client_metrics['tpot_p95_ms']:.2f} ms")
    
    logger.info("\n--- Server In-flight Stats ---")
    logger.info(f"Avg/Max Running Requests: {inflight_stats.running_reqs_avg:.2f} / {inflight_stats.running_reqs_max:.2f}")
    logger.info(f"Avg/Max Waiting Requests: {inflight_stats.waiting_reqs_avg:.2f} / {inflight_stats.waiting_reqs_max:.2f}")
    logger.info(f"Avg/Max GPU KV Cache Usage: {inflight_stats.kv_cache_usage_perc_avg:.2f}% / {inflight_stats.kv_cache_usage_perc_max:.2f}%")
    
    logger.info("\n--- Server Caching ---")
    logger.info(f"Prefix Cache Hit Rate: {server_metrics['prefix_cache_hit_rate_perc']:.2f}%")
    logger.info(f"LMCache Token Hit Rate: {server_metrics['lmcache_token_hit_rate_perc']:.2f}%")
    logger.info(
        f"Avg/Max LMCache Local Usage: {inflight_stats.lmcache_local_usage_mb_avg:.2f} MB / "
        f"{inflight_stats.lmcache_local_usage_mb_max:.2f} MB"
    )


def save_results(
    config: BenchmarkConfig,
    client_metrics: dict,
    server_metrics: dict,
    inflight_stats: InflightStats,
    resource_stats: ResourceStats
) -> None:
    """Save benchmark results to a JSON file."""
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    result_file = f"benchmark_results_{timestamp}.json"
    
    try:
        result_data = {
            "config": asdict(config) if hasattr(config, '__dataclass_fields__') else vars(config),
            "client_metrics": round_dict_values(client_metrics),
            "server_metrics_cumulative": round_dict_values(server_metrics),
            "server_metrics_inflight": round_dict_values(asdict(inflight_stats)),
            "resource_stats": round_dict_values(asdict(resource_stats)),
        }
        
        with open(result_file, 'w') as f:
            json.dump(convert_numpy_types(result_data), f, indent=2)
        
        logger.info(f"\nBenchmark results saved to {result_file}")
    except Exception as e:
        logger.error(f"Failed to save results: {e}\n{traceback.format_exc()}")


# --- Main Logic ---
async def run_benchmark(config: BenchmarkConfig) -> None:
    """Main benchmarking logic."""
    logger.info("--- Starting vLLM Comprehensive Benchmark ---")
    
    prompts = load_dataset(config.dataset_path)
    if not prompts:
        logger.error("No valid prompts loaded from dataset. Exiting.")
        return
    
    logger.info(f"Loaded {len(prompts)} prompts from {config.dataset_path}")
    logger.info(f"Using '{config.sampling_strategy}' sampling strategy")
    
    prompt_iter = create_prompt_generator(prompts, config.sampling_strategy, config.num_requests)
    metrics_url = f"{config.url}/metrics"
    
    async with aiohttp.ClientSession() as session:
        # Start monitors
        resource_monitor = ResourceMonitor(config.monitor_interval)
        stats_monitor = VLLMStatsMonitor(session, metrics_url, config.stats_interval)
        resource_monitor.start()
        stats_monitor.start()
        
        # Capture initial metrics
        initial_metrics = await fetch_metrics(session, metrics_url) or {}
        
        # Run benchmark
        logger.info(f"Starting benchmark: concurrency={config.concurrency}, requests={config.num_requests}")
        start_time = time.monotonic()
        
        dispatcher = RequestDispatcher(session, config, prompt_iter)
        results = await dispatcher.run()
        
        total_duration = time.monotonic() - start_time
        logger.info(f"All requests completed in {total_duration:.2f} seconds")
        
        # Capture final metrics
        final_metrics = await fetch_metrics(session, metrics_url) or initial_metrics
        
        # Stop monitors
        resource_stats = await resource_monitor.stop()
        inflight_stats = await stats_monitor.stop()
    
    # Calculate metrics
    client_metrics = calculate_client_metrics(results, total_duration)
    server_metrics = calculate_server_metrics(initial_metrics, final_metrics, total_duration)
    
    # Output results
    log_results(client_metrics, server_metrics, inflight_stats)
    save_results(config, client_metrics, server_metrics, inflight_stats, resource_stats)


def parse_args() -> BenchmarkConfig:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="vLLM & LMCache Comprehensive Benchmark")
    parser.add_argument(
        "--url", type=str, default="http://localhost:8008",
        help="vLLM server URL (e.g., http://localhost:8008)"
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="Name of the model hosted on vLLM"
    )
    parser.add_argument(
        "--dataset-path", type=str, required=True,
        help="Path to the JSONL dataset file"
    )
    parser.add_argument(
        "--num-requests", type=int, default=200,
        help="Total number of requests to send"
    )
    parser.add_argument(
        "--concurrency", type=int, default=10,
        help="Number of concurrent requests"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=256,
        help="Max new tokens for generation"
    )
    parser.add_argument(
        "--sampling-strategy", type=str, choices=['cycle', 'random'], default='cycle',
        help="Strategy for sampling prompts"
    )
    
    args = parser.parse_args()
    
    return BenchmarkConfig(
        url=args.url,
        model=args.model,
        dataset_path=args.dataset_path,
        num_requests=args.num_requests,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        sampling_strategy=args.sampling_strategy
    )


def main() -> None:
    """Entry point."""
    if not (PSUTIL_AVAILABLE and PYNVML_AVAILABLE):
        logger.warning(
            "psutil or pynvml not found. Resource monitoring will be limited. "
            "Run 'pip install psutil pynvml' to enable full monitoring."
        )
    
    config = parse_args()
    
    try:
        asyncio.run(run_benchmark(config))
    except KeyboardInterrupt:
        logger.info("Benchmark interrupted by user")
    except Exception as e:
        logger.error(f"Unhandled exception: {e}\n{traceback.format_exc()}")
        raise


if __name__ == "__main__":
    main()