import requests
import json
import time

# --- 配置 ---
VLLM_URL = "http://localhost:8000"
METRICS_URL = f"{VLLM_URL}/metrics"
COMPLETIONS_URL = f"{VLLM_URL}/v1/chat/completions"
REQUEST_PAYLOAD = {
    "model": "/container-data/chenjiezhou/models/qwen",
    "messages": [{"role": "user", "content": "Tell me a short story about a brave knight and a wise dragon who become friends."}],
    "max_tokens": 200
}
NUM_REQUESTS = 10

# --- 辅助函数 ---
def get_vllm_metrics():
    """从/metrics端点抓取所有vLLM相关的指标"""
    metrics = {}
    try:
        response = requests.get(METRICS_URL)
        response.raise_for_status()
        for line in response.text.splitlines():
            # 只处理以'vllm:'开头的行，并忽略注释行'#'
            if line.startswith("vllm:") and not line.startswith("#"):
                parts = line.split()
                metric_name = parts[0].split('{')[0]
                value = float(parts[-1])
                metrics[metric_name] = value
    except requests.exceptions.RequestException as e:
        print(f"Error fetching metrics: {e}")
        return None
    return metrics

# --- 主逻辑 ---
print("--- Starting vLLM Comprehensive Benchmark ---")

# 1. 获取测试前的初始指标
initial_metrics = get_vllm_metrics()
if not initial_metrics:
    exit()

start_time = time.time()

# 2. 发送N个请求
for i in range(NUM_REQUESTS):
    print(f"Sending request {i + 1}/{NUM_REQUESTS}...")
    try:
        requests.post(COMPLETIONS_URL, json=REQUEST_PAYLOAD, timeout=60)
    except requests.exceptions.RequestException as e:
        print(f"Request failed: {e}")

# 3. 获取测试后的最终指标
end_time = time.time()
final_metrics = get_vllm_metrics()
if not final_metrics:
    exit()

# 4. 计算并整合输出结果
total_time = end_time - start_time

# -- 计算性能指标 --
requests_processed = final_metrics.get("vllm:e2e_request_latency_seconds_count", 0) - initial_metrics.get("vllm:e2e_request_latency_seconds_count", 0)
prompt_tokens_processed = final_metrics.get("vllm:prompt_tokens_total", 0) - initial_metrics.get("vllm:prompt_tokens_total", 0)
gen_tokens_processed = final_metrics.get("vllm:generation_tokens_total", 0) - initial_metrics.get("vllm:generation_tokens_total", 0)

ttft_sum_diff = final_metrics.get("vllm:time_to_first_token_seconds_sum", 0) - initial_metrics.get("vllm:time_to_first_token_seconds_sum", 0)
ttft_count_diff = final_metrics.get("vllm:time_to_first_token_seconds_count", 0) - initial_metrics.get("vllm:time_to_first_token_seconds_count", 0)

tpot_sum_diff = final_metrics.get("vllm:time_per_output_token_seconds_sum", 0) - initial_metrics.get("vllm:time_per_output_token_seconds_sum", 0)
tpot_count_diff = final_metrics.get("vllm:time_per_output_token_seconds_count", 0) - initial_metrics.get("vllm:time_per_output_token_seconds_count", 0)


print("\n--- Benchmark Performance Results ---")
print(f"Total time taken: {total_time:.2f} seconds")
print(f"Total requests processed: {int(requests_processed)}")
print(f"Total prompt tokens processed: {int(prompt_tokens_processed)}")
print(f"Total generation tokens processed: {int(gen_tokens_processed)}")
print("-------------------------------------")

if requests_processed > 0 and total_time > 0:
    prompt_throughput = prompt_tokens_processed / total_time
    generation_throughput = gen_tokens_processed / total_time
    print(f"🚀 Overall Prompt Throughput: {prompt_throughput:.2f} tokens/s")
    print(f"🚀 Overall Generation Throughput: {generation_throughput:.2f} tokens/s")

    avg_ttft_ms = (ttft_sum_diff / ttft_count_diff * 1000) if ttft_count_diff > 0 else 0
    print(f"⏱️ Average TTFT (Time To First Token): {avg_ttft_ms:.2f} ms")
    
    avg_tpot_ms = (tpot_sum_diff / tpot_count_diff * 1000) if tpot_count_diff > 0 else 0
    print(f"⏱️ Average TPOT (Time Per Output Token): {avg_tpot_ms:.2f} ms")
else:
    print("--- No requests were processed successfully. ---")


# -- 抓取最终的服务状态快照 --
print("\n--- Final Server State Snapshot ---")
running_reqs = final_metrics.get("vllm:num_requests_running", 0)
waiting_reqs = final_metrics.get("vllm:num_requests_waiting", 0)
kv_cache_usage = final_metrics.get("vllm:kv_cache_usage_perc", 0)

prefix_hits = final_metrics.get("vllm:prefix_cache_hits_total", 0)
prefix_queries = final_metrics.get("vllm:prefix_cache_queries_total", 0)
prefix_hit_rate = (prefix_hits / prefix_queries * 100) if prefix_queries > 0 else 0

print(f"📊 Running Requests: {int(running_reqs)}")
print(f"📊 Waiting Requests: {int(waiting_reqs)}")
print(f"🧠 GPU KV Cache Usage: {kv_cache_usage * 100:.2f}%")
print(f"🎯 Cumulative Prefix Cache Hit Rate: {prefix_hit_rate:.2f}%")