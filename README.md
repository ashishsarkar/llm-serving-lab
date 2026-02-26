# llm-infra-forge — Complete Project Specs
> Feed each section to Cursor AI to generate the corresponding file. Every spec is written with enough context, intent, and edge cases for Cursor to produce production-grade code.

---

# 00-setup/

---

## `gpu-env-setup.sh`

**Purpose:** Bootstrap a bare Linux machine (Ubuntu 20.04/22.04) into a fully functional GPU-enabled ML inference environment. This script should be idempotent — running it twice should not break anything.

**What it must do, in order:**
1. Detect the OS version and GPU vendor (NVIDIA assumed). If no GPU is found, exit with a clear error message — do not silently continue.
2. Add the NVIDIA package repository and install the correct CUDA version (12.1 or later). Pin the CUDA version so apt upgrades don't silently break it.
3. Install `nvidia-container-toolkit` so Docker containers can access the GPU. Restart Docker daemon after install.
4. Verify the installation by running `nvidia-smi` and printing GPU name, VRAM, and driver version. If this fails, the script must exit non-zero.
5. Install Python 3.10+ with pip, virtualenv, and the following packages: `torch` (CUDA-enabled), `transformers`, `vllm`, `tgi`, `tritonclient`, `nvitop`, `py3nvml`.
6. Install system-level benchmarking tools: `htop`, `nvtop`, `iotop`, `nethogs`.
7. Set persistent environment variables: `CUDA_VISIBLE_DEVICES`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce memory fragmentation.
8. Print a final summary table: GPU model, VRAM, CUDA version, Python version, vLLM version.

**Error handling philosophy:** Every step that can fail must check its exit code. Use `set -euo pipefail` at the top. Print coloured output (green = success, red = failure) so the user knows where things stand.

**Expected runtime:** 10-15 minutes on a fresh machine.

---

## `runpod-provisioner.sh`

**Purpose:** Automate spinning up a GPU instance on RunPod or vast.ai via their CLI/API. The goal is to go from zero to a running GPU box in under 3 minutes without clicking through a UI.

**What it must do:**
1. Accept arguments: `--provider` (runpod or vastai), `--gpu` (A100, A10G, RTX3090), `--duration` (hours), `--disk` (GB).
2. Check if the provider's CLI tool is installed. If not, install it automatically.
3. Query available instances matching the GPU type and print a table of options: price/hour, VRAM, location, availability.
4. Prompt the user to confirm before provisioning (show estimated total cost).
5. Once the instance is up, automatically: SSH in, upload `gpu-env-setup.sh`, and run it.
6. Print the SSH command to connect and the instance ID for later termination.
7. Include a `--destroy` flag that takes an instance ID and tears it down cleanly.

**Cost awareness:** Always show the running cost prominently. Include a warning if estimated cost exceeds $10.

---

## `benchmarking-tools.sh`

**Purpose:** Install and configure a suite of load-testing and profiling tools needed throughout this project. These tools measure real latency and throughput — no guessing.

**Tools to install and configure:**
- **k6**: For HTTP load testing with custom metrics. Install via official binary, not apt (apt version is outdated).
- **locust**: Python-based load tester. Better for complex scenarios with variable prompt lengths.
- **wrk2**: Constant-throughput HTTP benchmarking. Critical for measuring true p99 at a given RPS target.
- **vegeta**: HTTP load testing with rate control. Good for quick steady-state latency measurements.
- **nvitop**: Real-time GPU utilisation monitor. Install as system-wide CLI tool.
- **py-spy**: Python profiler for profiling vLLM's Python process under load.
- **perf**: Linux perf for CPU profiling during inference.

**After install, run a smoke test for each tool** — a simple command that confirms the tool works. Print pass/fail for each.

---

# 01-serving-layer/

---

## `vllm/serve_basic.py`

**Purpose:** The absolute minimum viable LLM server using vLLM. No optimisations. No clever config. Just get a model running and responding to requests. This is your baseline — you will break this and improve it in subsequent files.

**What it must do:**
1. Load Mistral 7B Instruct (or Llama 3 8B if preferred) using vLLM's `LLM` class.
2. Expose an OpenAI-compatible `/v1/completions` and `/v1/chat/completions` endpoint using vLLM's built-in FastAPI server.
3. Accept a `--model` argument to switch models without code changes.
4. Accept a `--port` argument (default 8000).
5. On startup, print: model name, GPU memory allocated, number of GPU layers, and the endpoint URLs.
6. Handle a single test request on startup to confirm the server is healthy before accepting traffic.

**What it must NOT do:** No quantisation, no batching tuning, no custom config. Vanilla. The point is to establish a baseline you can measure against.

**Test it manually with:** `curl -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "mistral-7b", "messages": [{"role": "user", "content": "Hello"}]}'`

---

## `vllm/serve_optimized.py`

**Purpose:** The production-tuned version of the basic server. You've read the vLLM docs, run experiments, and now you're applying every legitimate configuration knob that improves throughput or latency without sacrificing correctness.

**Configuration to tune and explain with comments:**
- `gpu_memory_utilization`: Start at 0.85, explain why not 0.95 (risk of OOM under burst), explain why not 0.7 (wasteful).
- `max_num_seqs`: Maximum concurrent sequences. Explain the relationship between this and memory. Start at 256, benchmark.
- `max_num_batched_tokens`: Total tokens across all sequences in one forward pass. Tune based on your GPU's memory bandwidth.
- `tensor_parallel_size`: For multi-GPU setups. Explain when to use vs not use.
- `enable_prefix_caching`: Boolean. Explain what prefix caching does and when it helps (repeated system prompts).
- `quantization`: Leave as None here — that's in the quantization module. But add a comment explaining why.
- `max_model_len`: Context window limit. Shorter = more sequences fit in memory. Explain the tradeoff.
- `block_size`: KV cache block size in tokens. Explain what changing this does.

**Each config value must have a comment explaining:** what it does, what happens if you increase it, what happens if you decrease it, and what the "danger zone" looks like.

**After startup, print a config summary** showing all tuned values vs defaults and the expected impact.

---

## `vllm/benchmark_throughput.py`

**Purpose:** Systematically measure vLLM performance across different load levels. This is not a one-shot test — it's a sweep that gives you a performance profile of your deployment.

**What it must measure:**
- Throughput: tokens/second (input tokens + output tokens separately)
- Latency percentiles: p50, p90, p95, p99 — not just average (averages lie)
- Time to First Token (TTFT): How long until the first token arrives. Critical for user experience.
- Time Between Tokens (TBT): Inter-token latency during streaming. Determines perceived smoothness.
- GPU memory utilisation: Peak and average during the test run.
- Queue depth over time: How many requests are waiting vs being processed.

**Test matrix to run:**
- Concurrency levels: 1, 4, 8, 16, 32, 64 concurrent requests
- Prompt lengths: short (50 tokens), medium (500 tokens), long (2000 tokens)
- Output lengths: short (50 tokens), long (500 tokens)
- Duration per test: minimum 60 seconds to get stable p99

**Output format:** A CSV file with all results, plus a printed ASCII table showing the key metrics. Flag any test where p99 exceeds 5 seconds as a warning.

**Why this matters:** You need real numbers to talk about in an interview. "Our p99 was 340ms at 32 concurrent requests with 500-token prompts" is infinitely more credible than "it was fast."

---

## `vllm/stress_test.py`

**Purpose:** Find the breaking point of your vLLM deployment. Push it until it falls over, then understand *why* it fell over. This is how you learn what the real limits are — not from documentation, but from empirical failure.

**Test scenarios:**
1. **Ramp test**: Linearly increase RPS from 1 to 100 over 5 minutes. Find the inflection point where latency starts degrading.
2. **Spike test**: Send 10x normal load for 30 seconds, then back to normal. Does the system recover gracefully? How long does recovery take?
3. **Long prompt flood**: Send 100 requests each with 4000-token prompts simultaneously. What happens to memory? Does vLLM queue, reject, or OOM?
4. **Mixed workload**: Simultaneously send short/fast requests and long/slow requests. Does the long request block the short ones? (This is the head-of-line blocking problem.)
5. **Memory exhaustion**: Gradually increase batch size until OOM. Record the exact sequence of events leading to the crash.

**After each test, record:**
- What failed first (memory, CPU, queue overflow, timeout)
- The exact error message or behaviour
- The system state at failure (GPU utilisation, memory usage, queue depth)

**Output:** A `failure_report.md` summarising what broke and at what load level. This is gold for interviews.

---

## `tgi/docker-compose.yml`

**Purpose:** A Docker Compose file that runs Text Generation Inference (TGI) from HuggingFace with full GPU access. Must be ready to serve the same model you used in the vLLM tests for a fair comparison.

**Configuration requirements:**
- GPU passthrough using the NVIDIA runtime. Must specify which GPUs to expose.
- Mount a model cache directory so the model isn't re-downloaded on every restart.
- Set environment variables for: model ID, quantisation (none by default), max batch size, max input length, max total tokens.
- Health check endpoint that Docker can use to determine when the container is ready.
- Resource limits: set memory limits to prevent the container from OOMing the host.
- Logging configuration: structured JSON logs with timestamp, request ID, latency.
- Port mapping with a comment explaining which ports TGI uses internally.

**Include comments explaining** what each TGI-specific environment variable does and what happens if you set it wrong.

---

## `tgi/serve_tgi.sh`

**Purpose:** A shell script that starts TGI for a given model with the optimal flags for that model size. Wraps the Docker Compose complexity into a simple interface.

**Arguments:** `--model` (HuggingFace model ID), `--quantize` (none/bitsandbytes/gptq), `--max-batch-tokens`, `--num-shard` (for tensor parallelism).

**What it must do:**
1. Validate that Docker is running and the NVIDIA runtime is available.
2. Pull the TGI Docker image if not already present (specify exact version, not `latest`).
3. Calculate appropriate `max-batch-total-tokens` based on available VRAM automatically.
4. Start TGI and tail the logs until the "Connected" message appears (indicating the model is loaded).
5. Run a quick smoke test: send a simple request and verify a response comes back.
6. Print the endpoint URL and example curl command.

---

## `tgi/benchmark_tgi.py`

**Purpose:** Run the exact same benchmark suite as `vllm/benchmark_throughput.py` but against TGI. The test parameters must be identical so the comparison is valid.

**Critical requirement:** Use the same prompts, same concurrency levels, same output length targets. If you change anything between the vLLM and TGI tests, the comparison is meaningless.

**Additional TGI-specific metrics to capture:**
- TGI's internal queue wait time (available via its metrics endpoint)
- Prefill vs decode time breakdown (TGI exposes this separately)
- Whether TGI uses continuous batching or not for this model

**Output to `comparison/results.csv` automatically** in a format that makes the comparison analysis easy.

---

## `comparison/results.csv`

**Purpose:** A structured CSV file containing all benchmark results from both vLLM and TGI tests. This file feeds the analysis in `analysis.md`.

**Required columns:** `framework`, `model`, `quantization`, `concurrency`, `prompt_tokens`, `output_tokens`, `throughput_tokens_per_sec`, `latency_p50_ms`, `latency_p90_ms`, `latency_p99_ms`, `ttft_p50_ms`, `ttft_p99_ms`, `gpu_util_avg_pct`, `gpu_mem_used_gb`, `test_duration_sec`, `timestamp`.

**Data integrity rules:** Never manually edit this file. All data must come from actual benchmark runs. If a test failed or was inconclusive, mark it with a `status` column value of `failed` with a `failure_reason`.

---

## `comparison/analysis.md`

**Purpose:** Your written analysis of the vLLM vs TGI comparison. This is not a copy of the numbers — it's your interpretation of what the numbers mean and what decisions they inform.

**Structure:**

**Executive Summary** (3 sentences max): Which framework won, in what scenario, and what's the practical implication.

**Methodology**: How tests were run, what hardware was used, what model, what the test conditions were. Be specific enough that someone else could reproduce your results.

**Results by Scenario**:
- Low concurrency (1-4 requests): Which performs better? Why?
- High concurrency (32-64 requests): Which performs better? Why?
- Long prompt handling: Any difference in how they handle large inputs?
- TTFT comparison: Which delivers the first token faster?

**Where vLLM Wins**: Be specific. "vLLM outperforms TGI at high concurrency due to PagedAttention's more efficient memory management" is good. "vLLM is faster" is useless.

**Where TGI Wins**: Same requirement for specificity.

**When to Choose Each**: A decision framework. What factors should drive the choice?

**Surprises**: What did you find that contradicted your expectations? This shows genuine investigation.

---

# 02-inference-optimization/

---

## `kv-cache/kv_cache_baseline.py`

**Purpose:** Measure KV cache behaviour in its default, untuned state. You need this to understand what you're optimising before you start tuning.

**What to measure and record:**
1. Memory breakdown: How much VRAM goes to model weights vs KV cache vs activations? Use `torch.cuda.memory_stats()` to get precise numbers.
2. Cache hit rate: For a workload with repeated prefixes (like a shared system prompt), what percentage of KV computations are cache hits? Instrument this by logging vLLM's scheduler stats.
3. Memory fragmentation: How much VRAM is "allocated" but not usable? The difference between `reserved_bytes` and `allocated_bytes` in torch memory stats.
4. Per-token memory cost: Calculate how many bytes each additional context token costs in the KV cache. Formula: `2 * num_layers * num_heads * head_dim * bytes_per_element`.
5. Maximum achievable context length: Given your VRAM, what's the longest sequence you can process? Run a binary search to find the exact limit.

**Output:** A `baseline_report.json` with all measurements. This is your before state for the optimisation comparison.

---

## `kv-cache/kv_cache_tuned.py`

**Purpose:** Apply every legitimate KV cache optimisation available in vLLM and measure the improvement over baseline.

**Optimisations to implement and measure individually:**

**Block size tuning:** vLLM allocates KV cache in fixed-size blocks. The default is 16 tokens. Experiment with 8, 16, 32, 64. Measure: fragmentation at each size, maximum batch size achievable, throughput at optimal block size. Explain in comments: smaller blocks = less fragmentation but more overhead; larger blocks = more fragmentation but less overhead.

**`enable_prefix_caching`:** Enable vLLM's automatic prefix caching. Design a test workload that simulates real usage: 80% of requests share the same 200-token system prompt, 20% are unique. Measure cache hit rate and TTFT reduction.

**`swap_space`:** Configure CPU RAM as a KV cache overflow tier. Understand when blocks get swapped out (when GPU is full) and measure the latency penalty of a cache miss to CPU swap. This is a tradeoff — more "capacity" but with a latency cliff when you hit it.

**`max_model_len` reduction:** If your use case doesn't need 32K context, cap it at 4K. Calculate the exact VRAM savings and translate that into additional concurrent sequences.

**Output:** Side-by-side comparison table: baseline vs each optimisation. Show the metric delta, not just the final number.

---

## `kv-cache/memory_profiler.sh`

**Purpose:** A shell script that runs continuous GPU memory profiling during an inference workload and produces a timeline you can analyse.

**Tools to combine:**
- `nvidia-smi dmon`: Poll GPU stats every second (utilisation, memory, temperature, power). Write to a timestamped CSV.
- `nvidia-smi pmon`: Per-process memory breakdown. Which processes own which memory allocations.
- PyTorch memory snapshot: Trigger a `torch.cuda.memory._snapshot()` at peak load to get the full allocation tree.
- DCGM (if available): More granular metrics including memory bandwidth utilisation.

**Script behaviour:**
1. Start the monitoring processes in the background.
2. Run the configured workload (accept workload script as argument).
3. Stop monitoring when workload ends.
4. Generate a simple ASCII chart showing GPU memory usage over time with annotations for when requests were sent.

**What to look for and document in comments:** Memory growth that doesn't shrink (leak), fragmentation (reserved vs allocated gap growing), OOM events and what preceded them.

---

## `quantization/quantize_awq.py`

**Purpose:** Apply AWQ (Activation-aware Weight Quantization) to Mistral 7B to produce a 4-bit quantised model. Understand the process, not just the result.

**What the script must do:**
1. Load the full FP16 model and record its VRAM footprint.
2. Apply AWQ quantisation using the `autoawq` library. Use a calibration dataset (a sample of real prompts, not random data — random data produces worse calibration).
3. Save the quantised model to disk with a clear naming convention: `mistral-7b-awq-4bit-g128`.
4. Verify the quantised model loads correctly and produces coherent output.
5. Record: original model size (GB), quantised model size (GB), quantisation time, VRAM usage of quantised model.

**Comments must explain:** What AWQ does differently from naive quantisation (it scales weights to minimise the impact of outlier activations), what `group_size` means (128 means weights are quantised in groups of 128, smaller = better quality, larger = more compression), why calibration data matters.

---

## `quantization/quantize_gptq.py`

**Purpose:** Apply GPTQ quantisation to the same model using the `auto-gptq` library. Same structure as the AWQ script to enable direct comparison.

**Key differences from AWQ to highlight in comments:**
- GPTQ is a post-training quantisation method based on second-order information (Hessian approximation).
- AWQ focuses on preserving salient weights; GPTQ minimises layer-wise reconstruction error.
- GPTQ typically has slower quantisation time but is more widely supported.
- Different `bits` options: 4-bit is standard, 3-bit possible but quality degrades significantly.

**Same output requirements as AWQ script.** The naming convention must be consistent: `mistral-7b-gptq-4bit-g128`.

---

## `quantization/serve_quantized.py`

**Purpose:** Serve both the AWQ and GPTQ quantised models using vLLM and measure their inference performance. This is where you find out if the quantisation tradeoff is worth it.

**Metrics to compare across FP16, AWQ-4bit, GPTQ-4bit:**
- VRAM usage (GB)
- Throughput at fixed concurrency (tokens/second)
- p99 latency at fixed concurrency
- Time to first token
- Maximum achievable concurrency before quality degrades

**Run the benchmark in this order:** FP16 first (your gold standard), then AWQ, then GPTQ. Each at the same concurrency level for fair comparison.

**Output a `quantization_comparison.json`** with all metrics. This feeds `quality_benchmark.py`.

---

## `quantization/quality_benchmark.py`

**Purpose:** Measure the quality degradation caused by quantisation. Throughput and latency metrics are meaningless if the model starts generating garbage.

**Quality measurement approach:**
1. **MMLU subset**: Run 200 questions from the MMLU benchmark against each model variant. Calculate accuracy. Any accuracy drop greater than 3% is significant.
2. **Perplexity on a text sample**: Lower perplexity = better language model. Measure on a 5000-token Wikipedia article.
3. **Vibe check (manual)**: Run 10 specific prompts that test reasoning, instruction following, and factual accuracy. Record outputs from all three variants side by side.

**Output:** A `quality_report.md` that shows the quality vs efficiency tradeoff for each quantisation approach. This becomes the decision framework: "AWQ 4-bit costs 3.1% accuracy but reduces VRAM by 47% and increases throughput by 1.8x."

---

## `speculative-decoding/spec_decode_setup.py`

**Purpose:** Implement speculative decoding with Mistral 7B as the target model and a smaller draft model (Mistral 1B or similar). Understand the mechanism, not just flip a configuration flag.

**What the script must set up:**
1. Load both models: target (7B) and draft (1B). Explain memory requirements for running both simultaneously.
2. Configure the speculation parameters: `num_speculative_tokens` (how many tokens the draft model generates before the target verifies). Start with 4, experiment with 2, 4, 8.
3. Run side-by-side inference: speculative decoding vs standard decoding on the same prompts.
4. Instrument the acceptance rate: what percentage of draft tokens does the target model accept without modification? Record this per-request.

**Comments must explain the mechanism:** The draft model generates K tokens fast. The target model then verifies all K tokens in parallel (one forward pass instead of K). If the target accepts N of the K tokens, you've done 1 target pass but generated N tokens — better than 1 token per pass.

**Critical insight to surface:** Speculative decoding is only beneficial when the draft model's acceptance rate is high. If the prompt is complex or out-of-distribution, the draft model guesses wrong constantly and you waste compute. Measure when this happens.

---

## `speculative-decoding/measure_speedup.py`

**Purpose:** Rigorously measure the actual speedup from speculative decoding under realistic conditions.

**Test scenarios (run all of these — not just the best case):**
1. **Simple factual prompts** (e.g., "What is the capital of France?"): Expect high acceptance rate, high speedup.
2. **Complex reasoning** (e.g., multi-step math problems): Expect lower acceptance rate.
3. **Creative writing**: Acceptance rate is highly variable.
4. **Code generation**: Draft model often accurate for boilerplate, wrong for logic.
5. **Long context with specific constraints**: Draft model likely to diverge.

**Metrics per scenario:** Acceptance rate (%), actual tokens/second, speedup ratio vs baseline, VRAM overhead of running both models.

**Output:** A `speedup_matrix.csv` and a written `findings.md` that gives honest guidance on when to enable speculative decoding.

---

## `speculative-decoding/when_it_fails.md`

**Purpose:** A brutally honest document about the failure modes of speculative decoding. Written from your experiments. Not from documentation.

**Must cover:**
- **Scenarios where it hurts performance** (negative speedup): When the draft model's acceptance rate drops below roughly 50%, the overhead of running two models outweighs the benefit. Document the exact prompts or scenarios where this happens.
- **Memory overhead impact**: Running two models reduces the batch size you can sustain. At what point does the reduced batch size negate the per-request speedup?
- **Latency tail behaviour**: Does speculative decoding improve p50 but worsen p99? (It can, because worst-case speculative decoding has higher overhead than standard decoding.)
- **Model family dependency**: Speculative decoding works best when the draft model is from the same family as the target model. What happens with mismatched families?
- **The acceptance rate monitoring requirement**: In production, you must monitor acceptance rate and automatically fall back to standard decoding if it drops. Describe how you'd implement this.

---

## `batching/static_batching.py`

**Purpose:** Implement the old-fashioned way of batching LLM inference requests. Not because you'll use it in production — but because you need to understand why it's bad before you can appreciate continuous batching.

**How static batching works:**
Collect N requests, pad them all to the length of the longest request in the batch, run one forward pass for all N, return all results. Repeat.

**The fundamental problems to demonstrate empirically:**
1. **Padding waste**: If one request in a batch of 8 needs 2000 tokens output, all 8 requests must wait until that one finishes. Calculate how much GPU compute is wasted on padding.
2. **Head-of-line blocking**: A single slow request blocks the entire batch. Measure the tail latency impact.
3. **Underutilisation**: When short requests finish early, their GPU slots sit idle until the batch completes. Measure GPU utilisation during a mixed-length workload.

**Deliberately construct a worst-case workload:** Mix requests with output lengths of 50, 500, and 2000 tokens. Show that the short requests suffer a 40x latency penalty due to static batching.

---

## `batching/continuous_batching.py`

**Purpose:** Implement continuous batching (also called iteration-level scheduling) and demonstrate why it solves the problems of static batching.

**The key insight (must be explained in comments):** In continuous batching, the batch is not fixed. After each forward pass (each generated token), the scheduler can add new requests and remove completed ones. A request that finishes early immediately frees its slot for a new request.

**What to implement:**
1. A simple scheduler that manages a pool of active sequences.
2. After each token generation step, check for completed sequences and add pending ones.
3. Demonstrate that the 50-token request no longer waits for the 2000-token request.

**Metrics to compare against static batching:**
- GPU utilisation (should be significantly higher)
- Average waiting time for short requests
- Throughput at the same concurrency level
- p99 latency for short requests specifically

**Note in comments:** This is essentially what vLLM does internally. The purpose of this implementation is understanding, not production use. After writing this, you will understand vLLM's scheduler design.

---

## `batching/dynamic_batching.py`

**Purpose:** Implement Triton Inference Server's style of dynamic batching, which adds a time-based dimension to continuous batching.

**How it differs from continuous batching:** Dynamic batching adds requests to the batch up to a maximum delay (`max_queue_delay_microseconds`). If a batch isn't full but the delay has elapsed, it sends the partial batch anyway.

**Parameters to expose and experiment with:**
- `preferred_batch_size`: Target batch sizes (can be a list, e.g., [1, 2, 4, 8])
- `max_queue_delay_microseconds`: How long to wait for a full batch before sending
- `max_batch_size`: Hard limit

**The fundamental tradeoff to demonstrate:** Higher delay = better GPU utilisation (fuller batches) but worse latency. Lower delay = better latency but worse throughput. Run experiments that show where the optimal point is for different QPS levels.

**Output:** A `batching_tradeoff_curve.csv` showing latency vs throughput at different delay settings. This is the kind of analysis that impresses interviewers.

---

# 03-kubernetes-gpu/

---

## `cluster-setup/gpu-node-pool.tf`

**Purpose:** Terraform configuration to provision a GPU node pool in either GKE or EKS. Parameterised so it works with both clouds with minimal changes.

**Resources to define:**
- Node pool with GPU instance type (e.g., `g5.xlarge` on AWS or `n1-standard-4 + nvidia-tesla-a10` on GCP)
- Auto-scaling configuration: min 0 nodes (scale to zero when idle), max based on budget
- Node labels and taints: label nodes with `gpu=true` and `gpu-type=a10g`; taint with `nvidia.com/gpu=:NoSchedule` so only GPU-requesting pods land on GPU nodes
- Node local SSD for model caching (models are large — fast local disk matters)
- Preemptible/spot instances configuration for cost savings with a comment explaining the interruption handling requirement

**Variables to expose:** cloud provider, region, GPU type, min/max node count, disk size, preemptible flag.

**Comments must explain:** Why GPU nodes need taints (to prevent non-GPU pods from wasting the expensive GPU instances), what happens if you forget the taint (every pod lands on GPU nodes, you waste money), how auto-scaling works with GPU nodes (it's slower than CPU — typically 3-5 minutes to provision a GPU node).

---

## `cluster-setup/nvidia-device-plugin.yaml`

**Purpose:** Kubernetes DaemonSet that runs the NVIDIA device plugin on every GPU node. Without this, Kubernetes does not know GPU resources exist and pods cannot request `nvidia.com/gpu`.

**What the manifest must include:**
- DaemonSet targeting GPU nodes via `nodeSelector` matching the label set in the Terraform config
- Tolerations for the GPU taint
- Correct image version (pin to a specific version, never `latest`)
- Resource requests/limits for the plugin pod itself (it should be minimal — 100m CPU, 100Mi memory)
- MIG strategy configuration comment (for A100s that support MIG — Multi-Instance GPU)
- `hostPath` volume mounts required for the plugin to communicate with the NVIDIA driver

**Include a validation command in a comment:** `kubectl get nodes -o json | jq '.items[].status.capacity["nvidia.com/gpu"]'` — this should show the GPU count on each node after the plugin is running.

---

## `cluster-setup/node-affinity-rules.yaml`

**Purpose:** A reusable Kubernetes ConfigMap containing node affinity and anti-affinity rules for LLM serving workloads. Import these rules into deployment manifests rather than repeating them.

**Rules to define:**
1. **Required affinity**: LLM pods must land on GPU nodes (hard requirement).
2. **Preferred affinity**: Prefer nodes with more VRAM when multiple GPU types are available.
3. **Anti-affinity**: Spread LLM pods across different physical nodes (so a single node failure doesn't take down all capacity).
4. **Topology spread**: Distribute pods across availability zones for resilience.

**Include comments explaining** the difference between `requiredDuringSchedulingIgnoredDuringExecution` (hard requirement — pod won't schedule without it) and `preferredDuringSchedulingIgnoredDuringExecution` (soft preference — pod schedules even if not met).

---

## `serving-manifests/vllm-deployment.yaml`

**Purpose:** Production-ready Kubernetes Deployment manifest for running vLLM as a service on your GPU cluster.

**Must include:**
- Resource requests and limits: `nvidia.com/gpu: 1` (or more for large models), CPU requests (vLLM uses CPU for scheduling), memory requests/limits
- Environment variables for vLLM configuration (model path, max model len, etc.) — pulled from a ConfigMap, not hardcoded
- Liveness probe: HTTP GET on `/health` — but with a long `initialDelaySeconds` (120+) because model loading takes time
- Readiness probe: separate from liveness — only mark ready after a test request succeeds
- Anti-affinity rules referencing the ConfigMap above
- `terminationGracePeriodSeconds`: Long enough for in-flight requests to complete (300 seconds is reasonable for LLM requests)
- Image pull policy: `IfNotPresent` to avoid re-pulling large images
- Security context: non-root user, read-only root filesystem where possible

**Include a comment explaining `terminationGracePeriodSeconds`:** Kubernetes sends SIGTERM when a pod is being evicted. If the grace period is too short, in-flight requests get killed. For LLMs with 30-second response times, you need at least 60 seconds of grace, ideally more.

---

## `serving-manifests/vllm-hpa.yaml`

**Purpose:** Horizontal Pod Autoscaler that scales vLLM pods based on GPU workload, not CPU usage (default HPA metric). CPU-based HPA is useless for GPU workloads.

**Custom metric approach:**
- Expose vLLM's queue depth (number of waiting requests) as a Prometheus metric
- Use the Prometheus Adapter to expose this metric to the Kubernetes metrics API
- Configure HPA to scale up when queue depth per pod exceeds a threshold (e.g., scale up when queue_depth/pod > 5)

**HPA configuration:**
- `minReplicas`: 1 (never scale to zero for synchronous serving — startup time is too long)
- `maxReplicas`: Budget-based limit
- Scale up quickly (1-2 minutes), scale down slowly (10+ minutes) to avoid thrashing
- `stabilizationWindowSeconds`: 300 for scale-down to prevent premature scale-down

**Include comments explaining:** Why CPU metrics don't work for GPU workloads (GPU can be at 99% while CPU is at 5%), why queue depth is a better signal than GPU utilisation (queue depth is forward-looking — it tells you demand is outpacing capacity before latency explodes), the cold start problem (new pods take 3+ minutes to load the model — scale-up needs to be proactive, not reactive).

---

## `serving-manifests/vllm-pdb.yaml`

**Purpose:** PodDisruptionBudget to ensure rolling deployments and node maintenance don't take down all inference capacity simultaneously.

**Configuration:** `minAvailable: 1` — always keep at least one pod running during voluntary disruptions (deployments, node drains, cluster upgrades).

**Include comments explaining:** What a PDB does (prevents Kubernetes from voluntarily evicting too many pods at once), the difference between voluntary and involuntary disruptions (PDB only protects against voluntary), why `minAvailable` vs `maxUnavailable` (for small replica counts, `minAvailable: 1` is more intuitive), and what happens without a PDB during a cluster upgrade (all pods can be evicted simultaneously, causing complete service outage).

---

## `kserve/inference-service.yaml`

**Purpose:** KServe InferenceService manifest for serving an LLM model using vLLM as the serving runtime.

**What to configure:**
- Custom serving runtime pointing to vLLM image
- Resource requests with GPU
- Storage URI for model (S3, GCS, or PVC)
- Autoscaling annotations: scale based on RPS or concurrency
- Scale-to-zero configuration (useful for dev/staging, dangerous for prod — explain why)
- Canary traffic split (10% to new model version, 90% to stable)

**Include a comment explaining the KServe abstraction:** KServe provides a standardised InferenceService API that abstracts away the underlying serving runtime. This lets you swap vLLM for TGI without changing how your application calls the inference endpoint.

---

## `kserve/canary-rollout.yaml`

**Purpose:** KServe configuration for a safe canary rollout of a new model version with an automatic quality gate.

**Rollout stages to define:**
1. Deploy new version at 5% traffic
2. Monitor for 10 minutes: if p99 latency increases by more than 20% vs baseline, automatic rollback
3. If healthy, increase to 25%, monitor for 10 minutes
4. If healthy, increase to 50%, monitor for 10 minutes
5. If healthy, promote to 100%, retire old version

**Monitoring integration:** The quality gate checks Prometheus metrics. Define the exact PromQL queries used as the gate conditions.

**Include a comment explaining why canary matters for LLMs specifically:** A new model version might have subtly different latency characteristics (different output length distribution, different TTFT), which won't be obvious from functional tests but will show up under production load.

---

## `kserve/autoscaling-config.yaml`

**Purpose:** Knative Serving configuration for autoscaling the KServe InferenceService.

**Configuration to include:**
- `autoscaling.knative.dev/metric`: Use `rps` (requests per second) not `concurrency` for LLM workloads
- Target RPS per pod: Calibrate based on your benchmark results — if a single pod handles 10 RPS at acceptable latency, set target to 8 (20% headroom)
- Scale-up rate: Aggressive (allow doubling pod count per minute)
- Scale-down rate: Conservative (10% per minute to avoid oscillation)
- Scale-to-zero delay: 30 minutes minimum for prod (cold start is expensive), 5 minutes for dev

---

## `chaos/node-kill-test.sh`

**Purpose:** Simulate a GPU node failure during active inference traffic. Understand what your system does when hardware dies under load.

**Test procedure:**
1. Start a background load generator sending 5 RPS to the inference endpoint.
2. Identify the node running the inference pod.
3. Cordon and drain the node (simulating maintenance) while traffic is flowing.
4. Observe: how many requests fail? What's the error type (timeout, 503, connection reset)?
5. Time how long until the replacement pod is running and serving traffic.
6. Measure the "blast radius": total failed requests, total degraded-latency requests, time to recovery.

**What to look for and document:** Whether the PDB prevented complete outage, whether the load balancer quickly stopped routing to the dying pod, whether in-flight requests completed or were abruptly terminated, and whether the new pod came up fast enough.

---

## `chaos/oom-simulation.py`

**Purpose:** Deliberately trigger a GPU Out-of-Memory condition and observe the system's recovery behaviour.

**How to trigger OOM:**
1. Send a flood of requests with extremely long prompts (max_model_len - 100 tokens each).
2. Gradually increase concurrency until GPU memory is exhausted.
3. Record the exact sequence of events: first latency spike, first error, OOM error message, pod restart, recovery time.

**Questions this test must answer:**
- Does vLLM crash the entire process or does it gracefully reject new requests when memory is low?
- Does Kubernetes restart the pod automatically and how long does restart take?
- Do requests queue up and succeed after restart, or are they lost?
- Is there a way to prevent OOM through configuration (yes — `gpu_memory_utilization`)?

---

## `chaos/network-partition.sh`

**Purpose:** Simulate a network partition between inference pods and their dependencies (model storage, dependent services) and measure the impact.

**Scenarios:**
1. Block traffic to the model registry/storage — what happens to new pod startups?
2. Introduce 500ms network latency between the load balancer and inference pods — how does this affect p99?
3. Simulate an availability zone failure by labelling pods from one AZ as unschedulable.

**Tools to use:** `tc` (traffic control) for latency injection, `iptables` for traffic blocking, `kubectl` for AZ simulation.

---

# 04-caching-layer/

---

## `semantic-cache/cache_server.py`

**Purpose:** Build a semantic caching layer that sits in front of your LLM serving endpoint. When a new request comes in, check if a semantically similar request has been answered before. If yes, return the cached answer instead of calling the LLM.

**Architecture:**
1. Accept incoming request
2. Embed the user's prompt using a fast embedding model (e.g., `sentence-transformers/all-MiniLM-L6-v2`)
3. Search Redis (using Redis Vector Search / RediSearch) for similar prompts with cosine similarity
4. If similarity score exceeds threshold (e.g., 0.95): return cached response, log cache HIT
5. If below threshold: forward to LLM, cache the response and embedding, log cache MISS
6. Return response to caller

**Critical design decisions to explain in comments:**
- Why 0.95 similarity threshold (not 0.99 or 0.90)? 0.99 = almost never hits, 0.90 = too many false positives (similar but different intent questions get the same answer).
- Why Redis over a dedicated vector DB? Lower latency for this use case. The semantic similarity search only needs to be fast, not infinitely scalable.
- Embedding model choice: Tradeoff between embedding quality and embedding latency. A 100ms embedding step defeats the purpose of caching for a 200ms LLM.

**Expose Prometheus metrics:** cache_hit_total, cache_miss_total, embedding_latency_seconds, cache_lookup_latency_seconds.

---

## `semantic-cache/cache_hit_benchmark.py`

**Purpose:** Measure the actual latency reduction from semantic caching under realistic conditions.

**Test setup:**
- Create a test dataset of 1000 prompts: 200 unique prompts, each repeated 5 times with slight paraphrasing (different wording, same intent).
- Send all 1000 prompts through the cache server.
- Measure: end-to-end latency for cache hits vs misses, hit rate, embedding latency overhead on misses.

**The brutal reality to surface:** Semantic caching only helps if your workload has significant repetition. For fully unique prompts (like a coding assistant), cache hit rate will be near zero and the embedding overhead adds ~50ms to every request. Include this finding prominently.

---

## `semantic-cache/eviction_strategy.py`

**Purpose:** Implement and compare three cache eviction strategies. When the cache is full, what do you remove?

**Strategies to implement:**

**LRU (Least Recently Used):** Evict the entry that was last accessed longest ago. Best for workloads with temporal locality (recent questions more likely to repeat).

**TTL (Time-To-Live):** Evict entries after a fixed time (e.g., 1 hour). Best for time-sensitive content where stale answers are worse than a cache miss.

**Similarity-threshold eviction:** When cache is full, find and evict clusters of highly similar entries (keep only the most recent of each cluster). Best for gradually-shifting topic distributions.

**Test workload to run against each strategy:** Simulate 24 hours of chat traffic with morning/afternoon/evening topic shifts. Measure hit rate and answer freshness for each strategy.

---

## `prompt-cache/prefix_caching.py`

**Purpose:** Leverage vLLM's built-in prefix caching to avoid recomputing KV cache for shared prompt prefixes (e.g., system prompts).

**What to implement:**
1. Design a multi-turn conversation workload where every request starts with the same 300-token system prompt.
2. Enable vLLM's `enable_prefix_caching` flag.
3. Measure TTFT with prefix caching disabled vs enabled.
4. Instrument how many tokens are "cached" vs "computed" per request using vLLM's usage stats.

**What to explain in comments:** Prefix caching only works when the prefix tokens are identical in byte-for-byte equality (not semantic similarity — that's the semantic cache layer). Even a single different token in the prefix invalidates the cache. This is why system prompts should be identical across all requests in a session.

---

## `prompt-cache/measure_ttft_improvement.py`

**Purpose:** Rigorously measure Time to First Token improvement from prefix caching across different prefix lengths.

**Test matrix:** Prefix lengths of 0, 100, 500, 1000, 2000 tokens. At each prefix length, measure TTFT with caching enabled and disabled. Calculate the speedup ratio.

**Expected finding to validate:** TTFT improvement should scale roughly linearly with prefix length (longer prefix = more tokens to skip recomputation of = larger absolute TTFT reduction). If it doesn't, something is wrong with your cache configuration.

---

# 05-cost-optimization/

---

## `cost_model.py`

**Purpose:** Build a cost calculator that answers the question every engineering manager will ask: "How much does it cost to serve one million tokens?"

**Inputs the model must accept:**
- GPU type and hourly cost (parameterised for AWS/GCP instance types)
- Model size and quantisation (affects tokens/second)
- Average utilisation percentage (GPU is rarely at 100% — realistic utilisation matters)
- Average prompt/completion token ratio for your workload

**What to calculate:**
- Cost per 1M input tokens
- Cost per 1M output tokens (output is more expensive — requires autoregressive decode)
- Cost per API call at different prompt/completion lengths
- Break-even utilisation (the utilisation percentage below which you're losing money vs on-demand APIs like OpenAI)

**Scenario comparison table:** Calculate costs for: A10G spot, A10G on-demand, A100 spot, A100 on-demand, H100 on-demand. At what scale does self-hosting beat OpenAI API pricing?

**This is the conversation that gets you hired.** Being able to say "At 500K tokens/day, self-hosting on A10G spot instances is 60% cheaper than the OpenAI API, but below 200K tokens/day the operational overhead isn't justified" demonstrates business-level thinking.

---

## `gpu_utilization_tracker.py`

**Purpose:** A daemon that continuously tracks GPU utilisation and correlates it with your inference traffic. High GPU utilisation isn't always good — you need to understand what the GPU is doing.

**Metrics to track:**
- SM utilisation (streaming multiprocessors — this is the "real" GPU compute utilisation, not the misleading top-level number)
- Memory bandwidth utilisation (LLM inference is memory-bandwidth bound, not compute bound for small batches)
- Memory occupancy (% of VRAM in use)
- NVLink/PCIe bandwidth (for multi-GPU setups)
- Power draw (higher power = higher cost, but also higher throughput — understand the tradeoff)

**Correlate with:** Request rate, batch size, model layer being computed. Build a heatmap showing which request patterns cause GPU utilisation spikes.

**Write metrics to Prometheus** and include the Grafana dashboard definition.

---

## `spot_instance_handler.py`

**Purpose:** Handle GPU spot/preemptible instance interruptions gracefully. Spot instances are 60-80% cheaper but can be terminated with 2 minutes notice.

**What needs to happen when a spot interruption notice arrives:**
1. Detect the interruption notice (poll AWS instance metadata endpoint or GCP metadata server every 5 seconds)
2. Stop accepting new requests immediately
3. Allow in-flight requests to complete (or reject them with a retryable error code — 503)
4. Drain the current KV cache to CPU memory or shared storage if possible
5. Signal the load balancer to stop routing to this instance
6. Log the interruption event with current load statistics

**Design for failure:** This code *will* fail sometimes. The spot instance can be terminated before the drain completes. The system must be resilient to that — callers should implement retry logic, and your serving infrastructure should have enough redundancy to survive losing one node.

---

## `rightsizing_calculator.py`

**Purpose:** Given a QPS target and latency SLO, recommend the optimal GPU type and count.

**Input parameters:**
- Target QPS
- p99 latency SLO (e.g., 500ms)
- Average prompt tokens
- Average completion tokens
- Budget limit ($/hour)
- Required availability (single instance vs N+1 redundancy)

**Calculation approach:**
1. From your benchmark results, look up tokens/second for each GPU type
2. Calculate minimum GPUs needed to meet QPS target
3. Add N+1 for availability
4. Calculate cost for each GPU type combination
5. Filter by budget constraint
6. Rank by cost efficiency

**Output:** A recommendation table with reasoning. "For 50 RPS at p99 < 300ms with N+1 availability, recommend 3x A10G spot instances at $2.10/hour total. A100 would be 2.3x faster but 4x more expensive — overkill for this QPS target."

---

# 06-observability/

---

## `metrics/custom_metrics.py`

**Purpose:** Expose LLM-specific business metrics as Prometheus metrics. Standard infrastructure metrics (CPU, memory, request count) are not enough for LLM serving — you need metrics that reflect the LLM-specific performance characteristics.

**Metrics to expose:**

`llm_ttft_seconds` (histogram): Time to First Token. The most important user-experience metric. Bucket boundaries: 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0 seconds.

`llm_tbt_seconds` (histogram): Time Between Tokens during streaming. Measures perceived output smoothness. Sudden spikes indicate batch scheduling delays.

`llm_tokens_per_second` (gauge): Current throughput, updated every 10 seconds. Separate metrics for input tokens (prefill) and output tokens (decode).

`llm_queue_depth` (gauge): Number of requests waiting for a GPU slot. The leading indicator of latency degradation — rises before latency does.

`llm_kv_cache_usage_ratio` (gauge): Fraction of KV cache blocks in use. When this approaches 1.0, new requests get queued. Critical capacity planning metric.

`llm_request_tokens` (histogram): Distribution of request sizes (prompt tokens, completion tokens). Essential for capacity planning and anomaly detection.

`llm_request_errors_total` (counter): With labels for error type: oom, timeout, context_exceeded, model_error.

**Instrumentation pattern:** Wrap the vLLM inference call with a context manager that records start time, TTFT, completion time, and token counts. Push to Prometheus via the Python client's `push_to_gateway` or expose on `/metrics` endpoint.

---

## `metrics/gpu_metrics.yaml`

**Purpose:** DCGM (Data Center GPU Manager) Exporter configuration for Kubernetes. Exposes GPU metrics to Prometheus that `nvidia-smi` alone can't provide.

**Metrics to enable (not all DCGM metrics — just the ones that matter for LLM serving):**
- `DCGM_FI_DEV_GPU_UTIL`: Overall GPU utilisation (coarse, but useful for alerting)
- `DCGM_FI_DEV_SM_ACTIVE`: Fraction of SMs active (better measure of compute utilisation)
- `DCGM_FI_DEV_FB_USED`: GPU framebuffer (VRAM) used in MB
- `DCGM_FI_DEV_FB_FREE`: GPU framebuffer free in MB
- `DCGM_FI_DEV_POWER_USAGE`: Power draw in watts (for cost tracking)
- `DCGM_FI_DEV_MEM_CLOCK`: Memory clock frequency (throttling indicator)
- `DCGM_FI_DEV_NVLINK_BANDWIDTH_TOTAL`: NVLink bandwidth (for multi-GPU)
- `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`: Tensor core utilisation (the metric that actually tells you if the GPU is doing ML work)

**Include a comment explaining why tensor core utilisation matters:** An LLM inference workload should have high tensor core utilisation during the prefill phase (matrix multiplication) and lower during decode (autoregressive, memory-bandwidth bound). Monitoring both reveals whether your batching strategy is efficient.

---

## `metrics/slo_definitions.yaml`

**Purpose:** Formally define Service Level Objectives for your LLM serving system. SLOs are the contracts that define what "working correctly" means. Without them, you can't know if your system is degraded.

**SLOs to define:**

**Latency SLO:** p99 TTFT < 500ms over a 1-hour rolling window, measured only on requests that did not error. Error budget: 0.1% (allowed to miss this SLO for 0.1% of the rolling window).

**Throughput SLO:** System processes at least 80% of target QPS without queuing. If queue depth exceeds 10 requests for more than 2 minutes, SLO is being violated.

**Availability SLO:** At least one inference pod healthy and serving for 99.5% of time, measured monthly.

**Quality SLO (novel):** Less than 5% of requests return a completion shorter than 10 tokens when a longer response was expected. This catches model errors, OOM truncations, and silent failures.

**For each SLO, define:** The PromQL query that measures it, the alerting threshold (warn before SLO is breached), and the error budget burn rate alert (PagerDuty when burning error budget 14x faster than expected — the "fast burn" multiwindow alert pattern).

---

## `dashboards/inference_dashboard.json`

**Purpose:** Grafana dashboard definition (JSON) for monitoring LLM inference performance in real time.

**Panels to include (in order of importance):**

Row 1 — "Are we meeting SLOs?": Traffic light panels for each SLO (green/yellow/red). Current p99 TTFT. Current queue depth. Request success rate.

Row 2 — "Latency Deep Dive": TTFT heatmap (shows distribution over time, not just average). TBT distribution. Latency by request size bucket (short/medium/long prompts separately — they have very different profiles).

Row 3 — "Throughput": Requests per second (actual vs capacity). Tokens per second (input and output). Queue depth over time.

Row 4 — "GPU Health": GPU utilisation per GPU. VRAM usage with "danger zone" threshold line. Tensor core utilisation. Power draw.

Row 5 — "Capacity Planning": KV cache utilisation trend. Projected time to capacity. Cost per 1000 tokens (calculated metric).

**Dashboard design principle:** The most important panels at the top. An on-call engineer should be able to understand the system state in 10 seconds by looking at Row 1.

---

## `dashboards/cost_dashboard.json`

**Purpose:** Grafana dashboard focused on cost efficiency, not just performance. This is for engineering leadership and FinOps teams.

**Panels to include:**

Cost per 1M tokens (calculated from GPU cost and token throughput). GPU cost per hour vs actual tokens served per hour (efficiency ratio). Comparison vs OpenAI API equivalent cost (calculated). Spot instance savings vs on-demand. GPU idle time (time when GPU is provisioned but utilisation < 20%). Weekly and monthly cost trend.

---

## `alerting/latency_alerts.yaml`

**Purpose:** Prometheus alerting rules that fire before SLOs are breached, not after.

**Alerts to define:**

`LLMLatencyWarning`: p99 TTFT exceeds 300ms for 5 minutes. Severity: warning. Runbook link.

`LLMLatencyCritical`: p99 TTFT exceeds 500ms for 2 minutes (SLO breach imminent). Severity: critical. PagerDuty.

`LLMQueueDepthHigh`: Queue depth exceeds 10 for 2 minutes. Severity: warning (scale-up may not have triggered yet).

`LLMErrorBudgetBurningFast`: Error budget burn rate exceeds 14x expected rate over 1-hour window. Severity: critical. This is the most important alert — it means you're burning your monthly error budget in hours.

**For each alert, include in annotations:** A `summary` (one sentence), a `description` (what this means), a `runbook_url` (link to the runbook), and a `dashboard_url` (link to the relevant Grafana panel).

---

## `alerting/gpu_oom_alerts.yaml`

**Purpose:** Alerts specifically for GPU memory pressure and OOM conditions.

**Alerts to define:**

`GPUMemoryPressure`: VRAM usage exceeds 85% for 3 minutes. Severity: warning. This is when vLLM starts queuing new requests due to memory pressure.

`GPUMemoryCritical`: VRAM usage exceeds 95% for 1 minute. Severity: critical. OOM imminent.

`GPUOOMOccurred`: `llm_request_errors_total{error_type="oom"}` rate exceeds 0 for 1 minute. Severity: critical. This is an OOM happening right now.

`GPUPodRestarted`: Pod restart count increased. Severity: warning. Usually caused by OOM killing the process.

---

# 07-multi-region/

---

## `global_load_balancer.tf`

**Purpose:** Terraform configuration for latency-based global load balancing across two or more regions. Requests are routed to the nearest healthy inference endpoint.

**Resources to define:**
- AWS Global Accelerator or GCP Cloud Load Balancing global forwarding rule
- Health checks with LLM-specific thresholds: unhealthy if p99 > 1 second OR error rate > 1%
- Latency-based routing: route to lowest-latency region, not just geographically nearest (they're not the same thing)
- Failover configuration: if primary region is unhealthy, route to secondary within 30 seconds

**Terraform modules to use:** Separate modules for AWS and GCP implementations. The module interface (inputs/outputs) should be identical so you can swap providers.

**Variables:** List of regions and their inference endpoint URLs, health check thresholds, failover timeout.

---

## `region_failover.py`

**Purpose:** Active monitoring daemon that detects regional inference degradation and triggers failover before the load balancer's health check catches it.

**Why this is needed:** Cloud load balancer health checks are binary (up/down). A region where p99 latency has tripled is technically "up" but should receive less traffic. This daemon implements a more nuanced failover.

**What it monitors:** p99 latency per region (from Prometheus), error rate per region, queue depth per region.

**Failover logic:**
- If region A's p99 exceeds 2x region B's p99 for 3 consecutive minutes: shift 50% of traffic from A to B
- If region A's p99 exceeds 3x or error rate exceeds 5%: shift 100% of traffic to B
- Once region A recovers (p99 within 20% of B for 10 minutes): gradually shift traffic back

**Integration:** Updates the load balancer weights via cloud provider API. Emits Prometheus metrics for all decisions. Writes a structured log entry for every traffic weight change with the reason.

---

## `traffic_split.yaml`

**Purpose:** Configuration file defining traffic distribution rules across regions. Human-readable and version-controlled so traffic split changes are auditable.

**Configuration format:**
- Default split (normal operations)
- Scheduled split overrides (e.g., shift more traffic to US regions during US business hours)
- Emergency splits (used by the failover daemon)
- Per-model-version splits (for canary deployments spanning regions)

**Include a comment explaining:** Why traffic splits should be in version control (auditability, rollback capability), why percentage-based splits should always sum to exactly 100%, and why you need a separate "emergency" split configuration that bypasses the normal change management process.

---

## `benchmark_cross_region.py`

**Purpose:** Measure inference latency as experienced by users in different geographic locations, not just from within the cloud provider's network.

**Test from multiple vantage points:** Use a VPN or cloud instances in different regions to measure latency from: US East, US West, EU West, Asia Pacific.

**Metrics to measure:**
- DNS resolution time (how quickly does the global load balancer resolve to the correct endpoint?)
- TLS handshake time
- Time to first token (TTFT) as seen by the client — this includes all network latency, not just inference latency
- End-to-end request latency

**The honest finding this test usually reveals:** "We optimised inference to 200ms TTFT, but users in Asia Pacific experience 800ms TTFT due to 600ms of network latency. The inference optimisation is irrelevant for those users — we need a regional endpoint."

---

# 08-system-design/

---

## `design_10k_rpm.md`

**Purpose:** Your written system design for an LLM inference system serving 10,000 requests per minute at p99 < 100ms. This is the most common interview question for this role. Write it before the interview.

**Structure your design as follows:**

**Clarifying questions you would ask (and the assumed answers):** What model size? (Assume 7B parameter model.) What's the average prompt/completion length? (Assume 200/100 tokens.) What's the consistency requirement? (No multi-turn state needed.) What's the budget?

**Back-of-envelope calculations:** 10,000 RPM = ~167 RPS. At 200 prompt + 100 completion tokens = 300 tokens per request. Total throughput needed = 167 × 300 = ~50,000 tokens/second. A single A100 with vLLM serving Mistral 7B achieves approximately 2,000-4,000 tokens/second at acceptable latency. Therefore, you need roughly 15-25 A100 GPUs. Show your work.

**Architecture decisions and trade-offs:**

Load balancing strategy: Use a queue-based router that routes to the inference pod with the shortest queue, not random round-robin. Explain why: round-robin sends requests to overloaded pods just as readily as idle ones.

Caching strategy: Add semantic cache in front. Estimate hit rate for this use case. Calculate the GPU capacity reduction from caching.

Auto-scaling strategy: Scale on queue depth, not CPU. Explain warm pool (keep N pre-warmed pods ready) vs cold scaling (scale from zero).

Model serving choice: vLLM with continuous batching. Explain why static batching won't meet the p99 target.

**The hardest part — achieving p99 < 100ms for a 7B LLM:** This is extremely challenging. Be honest about when it's achievable: small output lengths only, prefix caching enabled, low queue depth. Explain what "p99 < 100ms" actually means here: it likely means TTFT < 100ms (first token), not total completion time.

---

## `design_cost_reduction.md`

**Purpose:** Written design for reducing cost-per-token by 40% without degrading user experience. This tests your ability to think about efficiency holistically.

**Frame this as a prioritised list of interventions with expected impact:**

**Tier 1 — Zero quality impact (implement first):**
- Right-size GPU instances: Many teams run A100s when A10Gs would suffice. Calculate if your throughput requirement fits A10Gs.
- Spot/preemptible instances: 60-70% cost reduction with proper interruption handling.
- Increase GPU utilisation: If average GPU utilisation is 40%, doubling utilisation halves cost per token. Improve batching.

**Tier 2 — Minimal quality impact:**
- Quantisation: AWQ 4-bit reduces VRAM by ~50%, allowing more concurrent sequences on same hardware. Quality drop < 3% on most benchmarks.
- Prompt caching: For applications with shared system prompts, prefix caching eliminates repeated prefill computation.
- Scale to zero for non-production environments: Dev/staging deployments run 24/7 for no reason. Save 70% of non-prod costs.

**Tier 3 — Quality tradeoffs to consider carefully:**
- Smaller model: A 3B model at sufficient quality may serve some use cases at 3x lower cost.
- Aggressive output length limiting: If users rarely need more than 500 tokens, cap it and reduce decode cost.

**Show cumulative impact:** If Tier 1 achieves 40%, say so and stop. Don't implement Tier 3 if you don't need to.

---

## `design_multi_tenant.md`

**Purpose:** Written design for running inference for multiple tenants (customers or internal teams) on shared GPU infrastructure, with proper isolation and fair resource allocation.

**Problems to solve and your proposed solutions:**

**Isolation:** Tenant A's expensive requests shouldn't starve Tenant B. Solution: Per-tenant request queues with weighted fair queuing (not FIFO). Higher-tier tenants get priority.

**Cost attribution:** Know which tenant consumed which GPU resources for billing. Solution: Add tenant ID to all metrics. Track token consumption per tenant. Build a cost attribution dashboard.

**Rate limiting:** Prevent a single tenant from consuming all capacity. Solution: Token bucket rate limiter per tenant, enforced at the API gateway layer before requests reach the inference pods.

**SLA differentiation:** Platinum tier gets p99 < 200ms, Standard tier gets best-effort. Solution: Separate inference pools for different SLA tiers, or priority queuing with preemption.

**Data isolation:** Some tenants require that their prompts never share a GPU with other tenants' data (compliance requirement). Solution: Dedicated GPU nodes for these tenants. More expensive but necessary for some regulated industries.

**The honest tradeoff to acknowledge:** Strict isolation and high utilisation are in tension. You can have either, not both. Shared infrastructure is more cost-efficient; dedicated infrastructure is more isolated. Document how you'd let tenants choose.

---

# 09-war-stories/

---

## `incident_01_gpu_oom.md`

**Purpose:** A written post-mortem of the GPU OOM incident you triggered in `03-kubernetes-gpu/chaos/oom-simulation.py`. Write this as if it were a real production incident. This is your interview story.

**Format:**

**Summary:** One paragraph. What happened, when, what was the impact, what fixed it.

**Timeline:** Minute-by-minute reconstruction of what happened. Use the metrics you captured during the chaos test.

**Root cause:** The specific technical reason. Not "GPU ran out of memory" — that's the symptom. The root cause might be: "The `gpu_memory_utilization` parameter was set to 0.95, leaving insufficient headroom for the KV cache to accommodate burst traffic. When concurrent requests spiked from 20 to 45, the KV cache allocation exceeded available VRAM."

**Contributing factors:** What made this worse? (No memory pressure alerting, max_num_seqs too high, no rate limiting)

**Resolution:** What you did to stop the bleeding. Then what you did to fix the root cause.

**Action items with owners and due dates:** Real post-mortems have these. Write realistic ones even for your learning project.

**Lessons learned:** The most important part. What you now understand that you didn't before. This is what interviewers want to hear.

---

## `incident_02_latency_spike.md`

**Purpose:** Post-mortem of an unexpected latency spike you encountered during your benchmarking. Every benchmark run has at least one surprising result — document the most interesting one.

**What to include:** What the latency looked like before and after the spike. What changed. The debugging process (what you looked at, what misled you, what finally revealed the cause).

**Common root causes you might have discovered:**
- KV cache thrashing: When the cache fills up, vLLM starts swapping blocks between GPU and CPU, causing latency to spike non-linearly.
- CPU bottleneck in the scheduler: vLLM's scheduler runs on CPU. At very high concurrency, the scheduler itself becomes a bottleneck.
- Thermal throttling: GPUs throttle when they get too hot. If your cloud instance's cooling is inadequate, you'll see periodic latency spikes correlated with temperature.
- Batch size imbalance: A few very long requests in a batch slow down all other requests in that batch (head-of-line blocking).

**The debugging story is more important than the resolution.** Show how you thought through the problem.

---

## `lessons_learned.md`

**Purpose:** A living document of everything non-obvious you learned during this project. Not the documentation-version of knowledge — the hard-earned version that only comes from breaking things and fixing them.

**Format: numbered lessons, each with three parts: what you believed before, what you discovered, and why it matters.**

Example format:
*"Before: I thought GPU utilisation % was the key metric for efficiency. Discovered: SM utilisation and tensor core utilisation are what matter — overall GPU utilisation can be high while tensor cores are idle (e.g., during memory copies). Matters: We were reporting 80% GPU utilisation as a success metric, but tensor core utilisation was only 30%. We were leaving significant throughput on the table."*

**Aim for at least 15 lessons.** Topics to cover: KV cache behaviour, batching surprises, the actual cost of quantisation (both the savings and the hidden costs), what p99 latency actually tells you vs hides, when caching hurts rather than helps, the operational overhead nobody talks about.

**This document is your interview differentiator.** Every engineer can read the vLLM documentation. Not every engineer has these battle-tested lessons.

---

> **Final instruction to Cursor:** When generating code for each file, treat the spec above as the authoritative requirements document. Every bullet point is a requirement, not a suggestion. Every comment instruction means: write that comment in the generated code. Every "measure and output" instruction means: the code must actually produce that output, not just claim to. Do not skip requirements for brevity.
