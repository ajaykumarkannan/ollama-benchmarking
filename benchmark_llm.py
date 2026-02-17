#!/usr/bin/env python3
"""
LLM Benchmark Script for Mac Silicon
Benchmarks local models via Ollama with automatic hardware detection.
"""

import subprocess
import json
import time
import argparse
import sys
import platform
import re
import csv
import signal
from datetime import datetime
from dataclasses import dataclass
from typing import Optional

# Global state for Ctrl-C handling
_last_interrupt_time = 0
_current_process: Optional[subprocess.Popen] = None


class SkipModelException(Exception):
    """Raised when user presses Ctrl-C to skip current model."""
    pass


def _signal_handler(signum, frame):
    """Handle Ctrl-C: single press skips model, double press exits."""
    global _last_interrupt_time, _current_process
    
    current_time = time.time()
    time_since_last = current_time - _last_interrupt_time
    _last_interrupt_time = current_time
    
    # Double Ctrl-C within 2 seconds = exit
    if time_since_last < 2.0:
        print("\n\nDouble Ctrl-C detected. Exiting...")
        # Terminate any running process
        if _current_process and _current_process.poll() is None:
            _current_process.terminate()
        sys.exit(1)
    
    # Single Ctrl-C = skip current model
    print("\n  [Ctrl-C] Skipping model... (Press Ctrl-C again within 2s to exit)")
    
    # Terminate current running process
    if _current_process and _current_process.poll() is None:
        _current_process.terminate()
    
    raise SkipModelException()

# Default models optimized for Mac Silicon (various sizes)
DEFAULT_MODELS = [
    "llama3.2:3b",           # Fast, good quality
    "phi3:mini",             # Microsoft's efficient model
    "mistral:7b",            # Great balance of speed/quality
    "gemma2:2b",             # Google's small model
    "qwen2.5:7b",            # Alibaba's capable model
    "deepseek-coder:6.7b",   # Code-focused
]

# News article summarization prompts of varying lengths
PROMPTS = [
    {
        "name": "short", 
        "prompt": """Summarize this news article in 2-3 sentences:

Tech giant announces new AI chip designed for edge computing. The processor features 40% better performance per watt compared to previous generation. Initial shipments expected in Q3 2026 with major cloud providers as first customers.""",
        "max_tokens": 100
    },
    {
        "name": "medium",
        "prompt": """Summarize this news article in one paragraph:

Global climate summit concludes with mixed results as nations debate carbon reduction targets. Developed countries committed to $100 billion annual climate fund for developing nations, but disagreements remain on fossil fuel phase-out timelines. Environmental groups praised progress on renewable energy commitments while criticizing lack of binding enforcement mechanisms. The agreement includes provisions for technology transfer and adaptation funding, with next review scheduled for 2027. Scientists warn current pledges still fall short of limiting warming to 1.5°C target.""",
        "max_tokens": 200
    },
    {
        "name": "long",
        "prompt": """Summarize this news article, highlighting key points:

Major pharmaceutical company announces breakthrough in Alzheimer's treatment following successful Phase 3 clinical trials. The new drug, which targets amyloid plaques in the brain, showed 35% reduction in cognitive decline over 18-month study period involving 1,800 participants across 15 countries. Results published in leading medical journal indicate treatment most effective when administered in early disease stages.

Company executives stated the drug could be available by late 2026 pending regulatory approval from FDA and European Medicines Agency. Treatment involves monthly infusions with estimated annual cost of $26,000, raising concerns about accessibility and insurance coverage. Patient advocacy groups welcomed the development while urging manufacturers to ensure affordable access.

Medical experts caution that while promising, the treatment is not a cure and works best alongside lifestyle interventions. Side effects observed in trials included temporary brain swelling in 12% of participants, though most cases resolved without intervention. Independent researchers note this represents most significant advancement in Alzheimer's treatment in two decades, though long-term efficacy data still needed.""",
        "max_tokens": 300
    },
]


@dataclass
class HardwareInfo:
    chip: str
    cores_performance: int
    cores_efficiency: int
    gpu_cores: int
    memory_gb: float
    os_version: str


def get_hardware_info() -> HardwareInfo:
    """Auto-detect Mac Silicon hardware configuration."""
    # Get chip info
    try:
        chip_info = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True
        ).stdout.strip()
    except:
        chip_info = "Unknown"
    
    # Get detailed chip info from system_profiler
    try:
        sp_output = subprocess.run(
            ["system_profiler", "SPHardwareDataType", "-json"],
            capture_output=True, text=True
        ).stdout
        sp_data = json.loads(sp_output)
        hw_info = sp_data.get("SPHardwareDataType", [{}])[0]
        chip_name = hw_info.get("chip_type", chip_info)
    except:
        chip_name = chip_info
    
    # Get CPU core counts
    try:
        perf_cores = int(subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.logicalcpu"],
            capture_output=True, text=True
        ).stdout.strip())
    except:
        perf_cores = 0
    
    try:
        eff_cores = int(subprocess.run(
            ["sysctl", "-n", "hw.perflevel1.logicalcpu"],
            capture_output=True, text=True
        ).stdout.strip())
    except:
        eff_cores = 0
    
    # Fallback to total if per-level not available
    if perf_cores == 0 and eff_cores == 0:
        try:
            total_cores = int(subprocess.run(
                ["sysctl", "-n", "hw.ncpu"],
                capture_output=True, text=True
            ).stdout.strip())
            perf_cores = total_cores
        except:
            perf_cores = 8
    
    # Get GPU cores (Apple Silicon specific)
    gpu_cores = 0
    try:
        gpu_info = subprocess.run(
            ["system_profiler", "SPDisplaysDataType", "-json"],
            capture_output=True, text=True
        ).stdout
        gpu_data = json.loads(gpu_info)
        displays = gpu_data.get("SPDisplaysDataType", [])
        for display in displays:
            cores_str = display.get("sppci_cores", "")
            if cores_str:
                match = re.search(r"(\d+)", cores_str)
                if match:
                    gpu_cores = int(match.group(1))
                    break
    except:
        pass
    
    # Get memory
    try:
        mem_bytes = int(subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True, text=True
        ).stdout.strip())
        memory_gb = mem_bytes / (1024**3)
    except:
        memory_gb = 0
    
    # Get OS version
    os_version = platform.mac_ver()[0]
    
    return HardwareInfo(
        chip=chip_name,
        cores_performance=perf_cores,
        cores_efficiency=eff_cores,
        gpu_cores=gpu_cores,
        memory_gb=memory_gb,
        os_version=os_version
    )


def check_ollama() -> bool:
    """Check if Ollama is installed and running."""
    try:
        result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
        return result.returncode == 0
    except FileNotFoundError:
        return False


def get_process_memory() -> float:
    """Get current memory usage of ollama process in MB."""
    try:
        result = subprocess.run(
            "ps -o rss= -p $(pgrep -x ollama)",
            capture_output=True, text=True, shell=True
        )
        if result.returncode == 0 and result.stdout.strip():
            # Sum all RSS values (there may be multiple lines)
            total_kb = sum(int(line.strip()) for line in result.stdout.strip().split('\n') if line.strip().isdigit())
            return total_kb / 1024
    except:
        pass
    return 0


def get_model_size(model: str) -> float:
    """Get model size in MB from ollama list."""
    try:
        result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
        for line in result.stdout.strip().split("\n")[1:]:  # Skip header
            if line.strip():
                parts = line.split()
                if parts and parts[0] == model:
                    # Size is typically in column 3 (e.g., "4.7 GB" or "1.2 GB")
                    for i, part in enumerate(parts):
                        if part in ("GB", "MB", "KB"):
                            try:
                                size_val = float(parts[i-1])
                                if part == "GB":
                                    return size_val * 1024  # Convert to MB
                                elif part == "MB":
                                    return size_val
                                elif part == "KB":
                                    return size_val / 1024
                            except (ValueError, IndexError):
                                pass
    except:
        pass
    return 0


def get_installed_models() -> list[str]:
    """Get list of locally installed models (excluding cloud/remote models)."""
    try:
        result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
        models = []
        for line in result.stdout.strip().split("\n")[1:]:  # Skip header
            if line.strip():
                parts = line.split()
                if parts:
                    name = parts[0]
                    # Skip cloud models (those with "-" as size or "cloud" in name)
                    if len(parts) >= 3:
                        size = parts[2]
                        if size != "-" and "cloud" not in name.lower():
                            models.append(name)
        return models
    except:
        return []


def pull_model(model: str) -> bool:
    """Pull a model from Ollama registry."""
    print(f"  Pulling {model}...")
    try:
        result = subprocess.run(
            ["ollama", "pull", model],
            capture_output=False,
            text=True
        )
        return result.returncode == 0
    except Exception as e:
        print(f"  Error pulling {model}: {e}")
        return False


def benchmark_model(model: str, prompt: str, max_tokens: int) -> Optional[dict]:
    """Run a single benchmark on a model."""
    global _current_process
    
    try:
        start_time = time.perf_counter()
        first_token_time = None
        
        process = subprocess.Popen(
            ["ollama", "run", model, prompt],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        _current_process = process
        
        output = ""
        for char in iter(lambda: process.stdout.read(1), ''):
            if not first_token_time and char.strip():
                first_token_time = time.perf_counter()
            output += char
        
        process.wait(timeout=120)
        end_time = time.perf_counter()
        _current_process = None
        
        if process.returncode != 0:
            return None
        
        output = output.strip()
        total_time = end_time - start_time
        ttft = (first_token_time - start_time) if first_token_time else 0
        output_tokens = len(output.split())
        
        # Use model size as memory indicator (more reliable than process memory diff)
        model_size_mb = get_model_size(model)
        
        return {
            "total_time": total_time,
            "ttft": ttft,
            "output_tokens": output_tokens,
            "tokens_per_sec": output_tokens / total_time if total_time > 0 else 0,
            "memory_mb": model_size_mb,
            "output_preview": output[:100] + "..." if len(output) > 100 else output
        }
    except subprocess.TimeoutExpired:
        _current_process = None
        return {"error": "timeout"}
    except SkipModelException:
        _current_process = None
        raise  # Re-raise to be caught by run_benchmarks
    except Exception as e:
        _current_process = None
        return {"error": str(e)}


def run_benchmarks(models: list[str], prompts: list[dict], runs: int = 3, hardware: Optional[HardwareInfo] = None, 
                   csv_file: Optional[str] = None, md_file: Optional[str] = None) -> dict:
    """Run benchmarks on all models with all prompts.
    
    Ctrl-C once to skip current model, twice within 2 seconds to exit.
    """
    results = {}
    
    for model in models:
        print(f"\nBenchmarking: {model}")
        results[model] = {}
        model_skipped = False
        
        try:
            for prompt_info in prompts:
                prompt_name = prompt_info["name"]
                prompt = prompt_info["prompt"]
                max_tokens = prompt_info["max_tokens"]
                
                print(f"  Prompt: {prompt_name}", end=" ", flush=True)
                
                run_results = []
                for i in range(runs):
                    result = benchmark_model(model, prompt, max_tokens)
                    if result and "error" not in result:
                        run_results.append(result)
                    print(".", end="", flush=True)
                
                if run_results:
                    avg_time = sum(r["total_time"] for r in run_results) / len(run_results)
                    avg_tps = sum(r["tokens_per_sec"] for r in run_results) / len(run_results)
                    avg_ttft = sum(r["ttft"] for r in run_results) / len(run_results)
                    avg_mem = sum(r["memory_mb"] for r in run_results) / len(run_results)
                    results[model][prompt_name] = {
                        "avg_time": round(avg_time, 2),
                        "avg_tokens_per_sec": round(avg_tps, 1),
                        "avg_ttft": round(avg_ttft, 3),
                        "avg_memory_mb": round(avg_mem, 1),
                        "runs": len(run_results)
                    }
                    print(f" {avg_tps:.1f} tok/s")
                else:
                    results[model][prompt_name] = {"error": "all runs failed"}
                    print(" FAILED")
        
        except SkipModelException:
            model_skipped = True
            results[model]["skipped"] = True
            print(f"  Skipped remaining benchmarks for {model}")
        
        # Write incremental reports after each model (even if skipped)
        if hardware and csv_file and md_file:
            export_to_csv(results, hardware, csv_file)
            export_to_markdown(results, hardware, md_file)
    
    return results


def print_results(results: dict, hardware: HardwareInfo):
    """Print formatted benchmark results."""
    print("\n" + "="*70)
    print("BENCHMARK RESULTS")
    print("="*70)
    
    print(f"\nHardware: {hardware.chip}")
    print(f"CPU: {hardware.cores_performance}P + {hardware.cores_efficiency}E cores")
    if hardware.gpu_cores:
        print(f"GPU: {hardware.gpu_cores} cores")
    print(f"Memory: {hardware.memory_gb:.0f} GB")
    print(f"macOS: {hardware.os_version}")
    
    print("\n" + "-"*70)
    print(f"{'Model':<30} {'Short':<12} {'Medium':<12} {'Long':<12}")
    print(f"{'':30} {'(tok/s)':<12} {'(tok/s)':<12} {'(tok/s)':<12}")
    print("-"*70)
    
    for model, prompts in results.items():
        short = prompts.get("short", {}).get("avg_tokens_per_sec", "-")
        medium = prompts.get("medium", {}).get("avg_tokens_per_sec", "-")
        long = prompts.get("long", {}).get("avg_tokens_per_sec", "-")
        
        short_str = f"{short}" if isinstance(short, (int, float)) else short
        medium_str = f"{medium}" if isinstance(medium, (int, float)) else medium
        long_str = f"{long}" if isinstance(long, (int, float)) else long
        
        print(f"{model:<30} {short_str:<12} {medium_str:<12} {long_str:<12}")
    
    print("="*70)


def export_to_csv(results: dict, hardware: HardwareInfo, filename: str):
    """Export results to CSV file."""
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Model', 'Short_100t_OTPS', 'Short_TTFT', 'Medium_200t_OTPS', 'Medium_TTFT', 
                        'Long_300t_OTPS', 'Long_TTFT', 'Model_Size_MB'])
        
        for model, prompts in results.items():
            short = prompts.get("short", {})
            medium = prompts.get("medium", {})
            long = prompts.get("long", {})
            
            # Model size is the same across all prompts, just use the first available
            model_size = short.get("avg_memory_mb", 0) or medium.get("avg_memory_mb", 0) or long.get("avg_memory_mb", 0)
            
            writer.writerow([
                model,
                short.get("avg_tokens_per_sec", "N/A"),
                short.get("avg_ttft", "N/A"),
                medium.get("avg_tokens_per_sec", "N/A"),
                medium.get("avg_ttft", "N/A"),
                long.get("avg_tokens_per_sec", "N/A"),
                long.get("avg_ttft", "N/A"),
                round(model_size, 1)
            ])


def export_to_markdown(results: dict, hardware: HardwareInfo, filename: str):
    """Export results to Markdown file."""
    with open(filename, 'w') as f:
        f.write(f"# LLM Benchmark Results\n\n")
        f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"## Hardware\n\n")
        f.write(f"- **Chip:** {hardware.chip}\n")
        f.write(f"- **CPU:** {hardware.cores_performance}P + {hardware.cores_efficiency}E cores\n")
        if hardware.gpu_cores:
            f.write(f"- **GPU:** {hardware.gpu_cores} cores\n")
        f.write(f"- **Memory:** {hardware.memory_gb:.0f} GB\n")
        f.write(f"- **macOS:** {hardware.os_version}\n\n")
        
        f.write(f"## Results\n\n")
        f.write(f"| Model | Short (100t) OTPS | Short TTFT | Medium (200t) OTPS | Medium TTFT | Long (300t) OTPS | Long TTFT | Model Size (MB) |\n")
        f.write(f"|-------|-------------------|------------|-----------------------|-------------|------------------|-----------|------------------|\n")
        
        for model, prompts in results.items():
            short = prompts.get("short", {})
            medium = prompts.get("medium", {})
            long = prompts.get("long", {})
            
            # Model size is the same across all prompts, just use the first available
            model_size = short.get("avg_memory_mb", 0) or medium.get("avg_memory_mb", 0) or long.get("avg_memory_mb", 0)
            
            f.write(f"| {model} | {short.get('avg_tokens_per_sec', 'N/A')} | "
                   f"{short.get('avg_ttft', 'N/A')}s | {medium.get('avg_tokens_per_sec', 'N/A')} | "
                   f"{medium.get('avg_ttft', 'N/A')}s | {long.get('avg_tokens_per_sec', 'N/A')} | "
                   f"{long.get('avg_ttft', 'N/A')}s | {model_size:.1f} |\n")
        
        f.write(f"\n*OTPS = Output Tokens Per Second, TTFT = Time To First Token*\n")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark local LLMs on Mac Silicon via Ollama"
    )
    parser.add_argument(
        "--pull-defaults", action="store_true",
        help="Pull default recommended models before benchmarking"
    )
    parser.add_argument(
        "--models", nargs="+",
        help="Specific models to benchmark (default: all installed local models)"
    )
    parser.add_argument(
        "--runs", type=int, default=3,
        help="Number of runs per prompt (default: 3)"
    )
    parser.add_argument(
        "--list-defaults", action="store_true",
        help="List default recommended models and exit"
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Output results as JSON"
    )
    
    args = parser.parse_args()
    
    # List defaults and exit
    if args.list_defaults:
        print("Default models optimized for Mac Silicon:")
        for model in DEFAULT_MODELS:
            print(f"  - {model}")
        sys.exit(0)
    
    # Check Ollama
    if not check_ollama():
        print("Error: Ollama is not installed or not running.")
        print("Install from: https://ollama.ai")
        sys.exit(1)
    
    # Get hardware info
    hardware = get_hardware_info()
    print(f"Detected: {hardware.chip} with {hardware.memory_gb:.0f}GB RAM")
    
    # Pull defaults if requested
    if args.pull_defaults:
        print("\nPulling default models...")
        for model in DEFAULT_MODELS:
            pull_model(model)
    
    # Determine which models to benchmark
    if args.models:
        models = args.models
    else:
        models = get_installed_models()
        if not models:
            print("\nNo local models found. Use --pull-defaults to download recommended models.")
            sys.exit(1)
    
    print(f"\nModels to benchmark: {', '.join(models)}")
    print("  (Press Ctrl-C to skip model, double Ctrl-C to exit)")
    
    # Register signal handler for Ctrl-C
    signal.signal(signal.SIGINT, _signal_handler)
    
    # Setup report files
    import os
    os.makedirs("reports", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_file = f"reports/benchmark_{timestamp}.csv"
    md_file = f"reports/benchmark_{timestamp}.md"
    
    # Run benchmarks
    results = run_benchmarks(models, PROMPTS, args.runs, hardware, csv_file, md_file)
    
    # Output results
    if args.json:
        output = {
            "hardware": {
                "chip": hardware.chip,
                "perf_cores": hardware.cores_performance,
                "eff_cores": hardware.cores_efficiency,
                "gpu_cores": hardware.gpu_cores,
                "memory_gb": hardware.memory_gb,
                "os_version": hardware.os_version
            },
            "results": results
        }
        print(json.dumps(output, indent=2))
    else:
        print_results(results, hardware)
    
    # Final export message
    print(f"\nResults exported to:\n  {csv_file}\n  {md_file}")


if __name__ == "__main__":
    main()
