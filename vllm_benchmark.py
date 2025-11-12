import subprocess
import re
import csv
import socket
import sys
import time
import os
from rich.console import Console
from rich.table import Table

# Define the parameters for the benchmark
MODEL = "Kwaipilot/KAT-Dev-72B-Exp"
DATASET = "random"
NUM_PROMPTS = 10
REQUEST_RATES = [16, 32, float('inf')]
MAX_CONCURRENCY_VALUES = [16, 64, 128]
OUTPUT_FILE = "benchmark_results.csv"
VLLM_PORT = 8000

console = Console()

def is_port_in_use(port: int) -> bool:
    """Checks if a port is in use on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("localhost", port))
            return False
        except OSError:
            return True

def parse_output(output):
    """Parses the output of the vLLM benchmark command to extract metrics."""
    metrics = {}
    patterns = {
        "successful_requests": r"Successful requests:\s+(\d+)",
        "max_concurrency_out": r"Maximum request concurrency:\s+(\d+)",
        "request_rate_out": r"Request rate configured \(RPS\):\s+([\d\.]+)",
        "benchmark_duration": r"Benchmark duration \(s\):\s+([\d\.]+)",
        "total_input_tokens": r"Total input tokens:\s+(\d+)",
        "total_generated_tokens": r"Total generated tokens:\s+(\d+)",
        "request_throughput": r"Request throughput \(req/s\):\s+([\d\.]+)",
        "output_token_throughput": r"Output token throughput \(tok/s\):\s+([\d\.]+)",
        "peak_output_token_throughput": r"Peak output token throughput \(tok/s\):\s+([\d\.]+)",
        "peak_concurrent_requests": r"Peak concurrent requests:\s+(\d+)",
        "total_token_throughput": r"Total Token throughput \(tok/s\):\s+([\d\.]+)",
        "mean_ttft": r"Mean TTFT \(ms\):\s+([\d\.]+)",
        "median_ttft": r"Median TTFT \(ms\):\s+([\d\.]+)",
        "p99_ttft": r"P99 TTFT \(ms\):\s+([\d\.]+)",
        "mean_tpot": r"Mean TPOT \(ms\):\s+([\d\.]+)",
        "median_tpot": r"Median TPOT \(ms\):\s+([\d\.]+)",
        "p99_tpot": r"P99 TPOT \(ms\):\s+([\d\.]+)",
        "mean_itl": r"Mean ITL \(ms\):\s+([\d\.]+)",
        "median_itl": r"Median ITL \(ms\):\s+([\d\.]+)",
        "p99_itl": r"P99 ITL \(ms\):\s+([\d\.]+)",
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, output)
        if match:
            metrics[key] = match.group(1)
        else:
            metrics[key] = ""

    return metrics

def run_benchmark(request_rate, max_concurrency):
    """Runs the benchmark and returns the parsed metrics."""
    console.print(f"Running benchmark with Request Rate: {request_rate}, Max Concurrency: {max_concurrency}")

    cmd = [
        "vllm", "bench", "serve",
        "--backend", "vllm",
        "--model", MODEL,
        "--dataset-name", DATASET,
        "--num-prompts", str(NUM_PROMPTS),
        "--request-rate", str(request_rate),
        "--max-concurrency", str(max_concurrency)
    ]

    env = os.environ.copy()
    env["TRANSFORMERS_CACHE"] = "/home/brathinam_google_com/vLLM/models_folder"

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
        output = result.stdout
    except subprocess.CalledProcessError as e:
        console.print(f"[bold red]Error running benchmark for Request Rate: {request_rate}, Max Concurrency: {max_concurrency}[/bold red]")
        console.print(e.stderr)
        return {key: "" for key in METRIC_KEYS}

    return parse_output(output)

# Define the header for the CSV file
METRIC_KEYS = [
    "request_rate", "max_concurrency", "successful_requests", "max_concurrency_out",
    "request_rate_out", "benchmark_duration", "total_input_tokens",
    "total_generated_tokens", "request_throughput", "output_token_throughput",
    "peak_output_token_throughput", "peak_concurrent_requests",
    "total_token_throughput", "mean_ttft", "median_ttft", "p99_ttft",
    "mean_tpot", "median_tpot", "p99_tpot", "mean_itl", "median_itl", "p99_itl"
]

def main():
    """Main function to run the benchmark."""
    # Create the CSV file and write the header
    with open(OUTPUT_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(METRIC_KEYS)

        # Run the benchmarks for all combinations
        for rate in REQUEST_RATES:
            for concurrency in MAX_CONCURRENCY_VALUES:
                metrics = run_benchmark(rate, concurrency)
                row = [rate, concurrency] + [metrics.get(key, "") for key in METRIC_KEYS[2:]]
                writer.writerow(row)

    # Print the results in a formatted table using rich
    console.print("\n[bold blue]Benchmark Results:[/bold blue]")
    with open(OUTPUT_FILE, "r") as f:
        reader = csv.reader(f)
        data = list(reader)

    if len(data) < 2:
        console.print("[yellow]No benchmark data to display.[/yellow]")
    else:
        table = Table(show_header=True, header_style="bold magenta")
        for column in data[0]:
            table.add_column(column)

        for row in data[1:]:
            table.add_row(*row)
        
        console.print(table)

    console.print(f"\n[bold green]Benchmark script finished. Results saved to {OUTPUT_FILE}[/bold green]")

if __name__ == "__main__":
    main()
