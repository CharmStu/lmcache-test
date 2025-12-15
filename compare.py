import json
import argparse
from tabulate import tabulate

def compare_results(file1, file2, label1="标准vLLM", label2="vLLM+LM Cache"):
    """
    比较两个由 benchmark_v7.py 生成的 JSON 结果文件。
    """
    
    # 安装 tabulate 库的提示
    try:
        from tabulate import tabulate
    except ImportError:
        print("错误: 'tabulate' 库未安装。请运行 'pip install tabulate'。")
        return

    # 读取结果文件
    try:
        with open(file1, 'r') as f:
            results1 = json.load(f)
        
        with open(file2, 'r') as f:
            results2 = json.load(f)
    except FileNotFoundError as e:
        print(f"错误: 找不到文件 {e.filename}")
        return
    except json.JSONDecodeError:
        print("错误: 文件不是有效的 JSON 格式。")
        return

    # 准备比较数据
    comparison_data = []
    
    # 定义所有需要比较的指标
    # 格式: (json_key, display_name, unit, higher_is_better)
    metric_definitions = {
        "客户端指标": [
            ("throughput_qps", "QPS (请求/秒)", "reqs/s", True),
            ("latency_avg_s", "平均延迟", "s", False),
            ("latency_p95_s", "P95延迟", "s", False),
            ("ttft_avg_ms", "平均TTFT", "ms", False),
            ("ttft_p95_ms", "P95 TTFT", "ms", False),
            ("tpot_avg_ms", "平均TPOT", "ms", False),
            ("successful", "成功请求数", "", True),
            ("failed", "失败请求数", "", False)
        ],
        "服务端指标": [
            ("prompt_throughput_tokens_per_s", "提示词吞吐量", "tokens/s", True),
            ("generation_throughput_tokens_per_s", "生成吞吐量", "tokens/s", True),
            ("prefix_cache_hit_rate_perc", "前缀缓存命中率", "%", True)
        ],
        "资源使用": [
            ("cpu_avg_perc", "CPU平均使用率", "%", False),
            ("mem_avg_gb", "内存平均使用", "GB", False),
            ("gpu_avg_perc", "GPU平均使用率", "%", False)
        ]
    }

    # 循环处理每一类指标
    for category, metrics in metric_definitions.items():
        # 添加类别分隔行
        if comparison_data:
            comparison_data.append(['---'] * 4)
        comparison_data.append([f"--- {category} ---", '---', '---', '---'])

        # 确定从哪个 JSON 字典中获取数据
        if category == "服务端指标":
            res1_dict = results1.get("server_metrics_cumulative", {})
            res2_dict = results2.get("server_metrics_cumulative", {})
        elif category == "资源使用":
            res1_dict = results1.get("resource_stats", {})
            res2_dict = results2.get("resource_stats", {})
        else: # 客户端指标
            res1_dict = results1.get("client_metrics", {})
            res2_dict = results2.get("client_metrics", {})

        for metric, name, unit, higher_is_better in metrics:
            if metric in res1_dict and metric in res2_dict:
                value1 = res1_dict[metric]
                value2 = res2_dict[metric]
                
                # 计算提升百分比
                if value1 is not None and value2 is not None and isinstance(value1, (int, float)) and isinstance(value2, (int, float)):
                    if abs(value1) < 1e-9: # 避免除零错误
                        improvement_str = "N/A" # 如果基准为0，无法计算百分比
                    else:
                        improvement = ((value2 - value1) / abs(value1)) * 100
                        # 对于延迟等指标，负数代表提升，我们反转符号使其更直观
                        if not higher_is_better:
                            improvement *= -1
                        improvement_str = f"{improvement:+.2f}%"
                else:
                    improvement_str = "N/A"

                comparison_data.append([
                    name, 
                    f"{value1:.2f} {unit}" if isinstance(value1, float) else f"{value1} {unit}", 
                    f"{value2:.2f} {unit}" if isinstance(value2, float) else f"{value2} {unit}", 
                    improvement_str
                ])

    # 打印比较结果
    print(f"\n=== 性能比较: {label1} vs {label2} ===")
    print(tabulate(
        comparison_data, 
        headers=["指标", label1, label2, "提升率"], 
        tablefmt="grid",
        stralign="right"
    ))
    
    # # 打印总结
    # print("\n=== 总结 ===")
    # try:
    #     qps_improvement = next((float(item[3].strip('%')) for item in comparison_data if item[0] == "QPS (请求/秒)"), 0)
    #     # **BUG 修复**: 不再对已经标准化的提升率进行符号反转
    #     latency_improvement = next((float(item[3].strip('%')) for item in comparison_data if item[0] == "平均延迟"), 0)
        
    #     print(f"QPS 提升率: {qps_improvement:+.2f}%")
    #     # **逻辑优化**: 根据提升率的正负，显示“降低率”或“增加率”
    #     if latency_improvement > 0:
    #         print(f"平均延迟降低率: {latency_improvement:+.2f}%")
    #     else:
    #         print(f"平均延迟增加率: {abs(latency_improvement):.2f}%")

    #     # **逻辑优化**: 更智能的结论判断
    #     if qps_improvement > 5 and latency_improvement > 5:
    #          print("\n✅ 结论: LMCache 带来了显著的性能提升。")
    #     elif qps_improvement < -5 and latency_improvement < -5:
    #          print("\n❌ 结论: LMCache 带来了全面的性能下降。")
    #     elif qps_improvement > 0 or latency_improvement > 0:
    #          print("\n🟡 结论: LMCache 带来了混合或不显著的效果，请仔细评估各项指标。")
    #     else:
    #          print("\n⚠️ 结论: 在当前测试负载下，LMCache 效果不明显或带来了负面影响。")
    # except (ValueError, StopIteration):
    #     print("无法生成自动总结。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="比较两个vLLM基准测试结果的JSON文件")
    parser.add_argument("file1", help="第一个结果文件路径 (通常是基准)")
    parser.add_argument("file2", help="第二个结果文件路径 (通常是测试对象)")
    parser.add_argument("--label1", default="标准vLLM", help="第一个结果的标签")
    parser.add_argument("--label2", default="vLLM+LMCache", help="第二个结果的标签")
    
    args = parser.parse_args()
    
    compare_results(args.file1, args.file2, args.label1, args.label2)