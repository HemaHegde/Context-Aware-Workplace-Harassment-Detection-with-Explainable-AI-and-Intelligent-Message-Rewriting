"""
Energy & Performance Benchmark for Workplace Harassment Detection Model.
Measures model size, inference latency, and CPU utilization to estimate energy consumption.
"""

import os
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""

import sys
import time
import statistics
import torch
import psutil

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transformers import BertTokenizer
from src.models.harassment_model import MultiTaskHarassmentModel
from src.config import MODEL_DIR, MAX_SEQ_LENGTH, DEVICE

def run_benchmark():
    model_path = os.path.join(MODEL_DIR, "best_model.pt")

    print("=" * 60)
    print("  HARDWARE SPECS")
    print("=" * 60)
    cpu = psutil.cpu_count(logical=False)
    logical = psutil.cpu_count(logical=True)
    ram = psutil.virtual_memory().total / (1024**3)
    print(f"CPU cores (physical / logical): {cpu} / {logical}")
    print(f"RAM total: {ram:.1f} GB")
    print(f"Compute device: {DEVICE}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    print("\n" + "=" * 60)
    print("  MODEL INFO")
    print("=" * 60)
    model = MultiTaskHarassmentModel()
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()

    params = model.get_num_parameters()
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"Total parameters:     {params['total']:>12,}")
    print(f"Trainable parameters: {params['trainable']:>12,}")
    print(f"BERT backbone params: {params['bert_backbone']:>12,}")
    print(f"Toxicity head params: {params['toxicity_head']:>12,}")
    print(f"Intent head params:   {params['intent_head']:>12,}")
    print(f"Model file size:      {model_size_mb:.1f} MB")

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    print("\n" + "=" * 60)
    print("  INFERENCE LATENCY BENCHMARK")
    print("=" * 60)

    test_texts = [
        "Could we schedule a meeting to review the Q3 report?",
        "You are an absolute idiot and this work is trash.",
        "Per my last email, I already explained this three times.",
        "Oh wonderful, another brilliant idea from the team.",
        "I appreciate your detailed analysis of the project metrics.",
        "Your performance has been consistently below expectations.",
        "Thanks for sharing the updated budget spreadsheet.",
        "Some people just get lucky with promotions I guess.",
        "Nice presentation today with the clown emojis really useful.",
        "Could you help me understand the new deployment process?",
    ]

    latencies_ms = []
    for text in test_texts:
        enc = tokenizer(
            text, return_tensors="pt",
            padding="max_length", max_length=MAX_SEQ_LENGTH, truncation=True
        )
        # Warmup pass
        with torch.no_grad():
            _ = model(enc["input_ids"], enc["attention_mask"])
        # Timed pass
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(enc["input_ids"], enc["attention_mask"])
        t1 = time.perf_counter()
        ms = (t1 - t0) * 1000
        latencies_ms.append(ms)
        print(f"  {ms:6.1f} ms  |  {text[:55]}")

    mean_lat = statistics.mean(latencies_ms)
    median_lat = statistics.median(latencies_ms)
    std_lat = statistics.stdev(latencies_ms)
    min_lat = min(latencies_ms)
    max_lat = max(latencies_ms)

    print(f"\n  Mean latency:   {mean_lat:.1f} ms")
    print(f"  Median latency: {median_lat:.1f} ms")
    print(f"  Std deviation:  {std_lat:.1f} ms")
    print(f"  Min / Max:      {min_lat:.1f} / {max_lat:.1f} ms")

    # --- CPU utilization during a burst of 50 inferences ---
    print("\n" + "=" * 60)
    print("  CPU UTILIZATION DURING INFERENCE BURST (50 samples)")
    print("=" * 60)
    cpu_before = psutil.cpu_percent(interval=None)
    burst_start = time.perf_counter()
    for _ in range(50):
        enc = tokenizer(
            "You are an idiot and this report is terrible.",
            return_tensors="pt", padding="max_length",
            max_length=MAX_SEQ_LENGTH, truncation=True
        )
        with torch.no_grad():
            _ = model(enc["input_ids"], enc["attention_mask"])
    burst_end = time.perf_counter()
    cpu_after = psutil.cpu_percent(interval=0.5)
    burst_dur = burst_end - burst_start
    throughput = 50 / burst_dur

    print(f"  Burst duration:    {burst_dur:.2f} seconds")
    print(f"  Throughput:        {throughput:.1f} samples/sec")
    print(f"  CPU before burst:  {cpu_before:.1f}%")
    print(f"  CPU during burst:  {cpu_after:.1f}%")

    # --- Energy estimation ---
    print("\n" + "=" * 60)
    print("  ENERGY CONSUMPTION ESTIMATES")
    print("=" * 60)
    # Intel Core Ultra 5 125H: base TDP 28W, max turbo ~115W
    # For CPU-only ML workloads, typical sustained draw is 35-55W
    CPU_TDP_W = 28           # Base TDP
    CPU_INFERENCE_W = 38     # Estimated sustained power during inference (light load)
    CPU_TRAINING_W = 55      # Estimated sustained power during training (heavy compute)
    SYSTEM_OVERHEAD_W = 15   # RAM + SSD + display + peripherals baseline

    # Inference energy
    single_inference_sec = mean_lat / 1000
    inference_energy_J = (CPU_INFERENCE_W + SYSTEM_OVERHEAD_W) * single_inference_sec
    inference_energy_mJ = inference_energy_J * 1000
    print(f"  --- Inference (single message) ---")
    print(f"  Estimated CPU power draw:     ~{CPU_INFERENCE_W}W (sustained)")
    print(f"  System overhead:              ~{SYSTEM_OVERHEAD_W}W")
    print(f"  Total system draw:            ~{CPU_INFERENCE_W + SYSTEM_OVERHEAD_W}W")
    print(f"  Time per inference:           {single_inference_sec*1000:.1f} ms")
    print(f"  Energy per inference:         ~{inference_energy_mJ:.2f} mJ")
    print(f"  Energy per 1000 inferences:   ~{inference_energy_J * 1000 / 1000:.3f} Wh")

    # Training energy estimate
    # BERT fine-tuning on ~35k samples, batch=16, 4 epochs on CPU
    TRAIN_SAMPLES = 35000
    TRAIN_BATCH_SIZE = 16
    TRAIN_EPOCHS = 4
    steps_per_epoch = TRAIN_SAMPLES // TRAIN_BATCH_SIZE
    total_steps = steps_per_epoch * TRAIN_EPOCHS
    # Each training step: forward + backward + optimizer update
    # CPU BERT training step is approx 4-8x inference time (backprop)
    step_time_sec = (mean_lat / 1000) * 6  # ~6x inference time for training step
    total_train_sec = total_steps * step_time_sec
    total_train_hours = total_train_sec / 3600
    training_energy_Wh = (CPU_TRAINING_W + SYSTEM_OVERHEAD_W) * total_train_hours
    training_energy_kWh = training_energy_Wh / 1000

    print(f"\n  --- Training (full pipeline, CPU) ---")
    print(f"  Training samples:             ~{TRAIN_SAMPLES:,}")
    print(f"  Batch size:                   {TRAIN_BATCH_SIZE}")
    print(f"  Epochs:                       {TRAIN_EPOCHS}")
    print(f"  Total training steps:         ~{total_steps:,}")
    print(f"  Estimated CPU power draw:     ~{CPU_TRAINING_W}W (sustained)")
    print(f"  System total draw:            ~{CPU_TRAINING_W + SYSTEM_OVERHEAD_W}W")
    print(f"  Estimated training duration:  ~{total_train_hours:.1f} hours")
    print(f"  Estimated energy consumed:    ~{training_energy_Wh:.1f} Wh  (~{training_energy_kWh:.3f} kWh)")
    co2_grams = training_energy_kWh * 486  # India grid avg: ~486 gCO2/kWh
    print(f"  Estimated CO2 equivalent:     ~{co2_grams:.1f} gCO2 (India grid avg)")

    # Evaluation energy
    eval_samples = 7000
    eval_steps = eval_samples // TRAIN_BATCH_SIZE
    eval_sec = eval_steps * (mean_lat / 1000)
    eval_Wh = (CPU_INFERENCE_W + SYSTEM_OVERHEAD_W) * (eval_sec / 3600)
    print(f"\n  --- Evaluation (test set) ---")
    print(f"  Test set samples:             ~{eval_samples:,}")
    print(f"  Estimated evaluation time:    ~{eval_sec/60:.1f} minutes")
    print(f"  Estimated energy consumed:    ~{eval_Wh*1000:.1f} mWh  (~{eval_Wh:.4f} Wh)")

    print("\n" + "=" * 60)
    print("  BENCHMARK COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    run_benchmark()
