import os
import tempfile
import torch
import torch.nn as nn
from torch.optim import AdamW

import ray
import ray.train
import ray.train.torch
from ray.train.torch import TorchTrainer

from accelerate import Accelerator
from accelerate.utils import DeepSpeedPlugin

from src.model.muse import MuseModel  # type: ignore
from src.data.pipeline import build_training_dataset  # type: ignore
from src.eval.evaluate import run_evaluation  # type: ignore

@ray.remote
def mount_node(storage_path):
    import os
    os.system("curl -fsSL https://raw.githubusercontent.com/huggingface/hf-mount/main/install.sh | sh")
    ret = os.system(f"export PATH=$PATH:$HOME/.local/bin:/usr/local/bin && python src/data/download_datasets.py --storage_path {storage_path}")
    if ret != 0:
        raise RuntimeError(f"Failed to mount datasets on node. Exit code: {ret}")

def mount_on_all_nodes(storage_path):
    import ray.util.scheduling_strategies
    print("Mounting datasets on all nodes...")
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
    nodes = ray.nodes()
    alive_nodes = [node for node in nodes if node["Alive"]]
    refs = []
    for node in alive_nodes:
        node_id = node["NodeID"]
        refs.append(mount_node.options(
            scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
        ).remote(storage_path))
    ray.get(refs)
    print("Mounted datasets on all nodes.")

# HF bucket where OUR trained checkpoints are stored (separate from NVIDIA's AF3 weights)
# audio-flamingo-3-bucket = NVIDIA's pre-trained reference weights (read-only)
# muse-training-bucket    = our fine-tuned checkpoints per curriculum stage
HF_WEIGHTS_BUCKET = "hf://buckets/Visionboxx/muse-training-bucket"

# Stage configurations based on music.pdf Table 12
STAGE_CONFIGS = {
    "1":   {"epochs": 1, "batch_size": 64, "lr": 1e-3,  "grad_accum": 1, "dataset": "audio_skills"},
    "2":   {"epochs": 1, "batch_size": 16, "lr": 2e-5,  "grad_accum": 2, "dataset": "audio_skills"},
    "3":   {"epochs": 1, "batch_size": 4,  "lr": 2e-5,  "grad_accum": 4, "dataset": "audio_skills"},
    "3.5": {"epochs": 2, "batch_size": 4,  "lr": 5e-5,  "grad_accum": 4, "dataset": "long_audio"},
    "4":   {"epochs": 2, "batch_size": 2,  "lr": 5e-5,  "grad_accum": 8, "dataset": "af_chat"},
}

def train_loop_per_worker(config: dict):
    """
    The training loop executed on each Ray worker (GPU).
    Handles DDP setup, data loading, checkpointing, and gradient updates.
    """
    # Setup DeepSpeed ZeRO-3 via Accelerate
    deepspeed_plugin = DeepSpeedPlugin(
        zero_stage=3,
        gradient_accumulation_steps=config.get("grad_accum", 1),
        offload_optimizer_device="cpu",
        offload_param_device="cpu",
        zero3_init_flag=True,
    )
    accelerator = Accelerator(deepspeed_plugin=deepspeed_plugin)

    # 1. Setup PyTorch DDP Model
    with accelerator.main_process_first():
        model = MuseModel()
    
    stage = config.get("stage", "1")
    
    # Implement parameter freezing based on curriculum stage
    if stage == "1":
        # Stage 1: Adaptor training only. Whisper + LLM frozen.
        model.whisper.requires_grad_(False)
        model.llm.requires_grad_(False)
        model.adaptor.requires_grad_(True)
    elif stage == "2":
        # Stage 2: Audio encoder + adaptor training. LLM frozen.
        model.whisper.requires_grad_(True)
        model.llm.requires_grad_(False)
        model.adaptor.requires_grad_(True)
    elif stage == "3":
        # Stage 3: Full Fine-Tuning. All weights are trainable.
        model.whisper.requires_grad_(True)
        model.llm.requires_grad_(True)
        model.adaptor.requires_grad_(True)
    elif stage == "3.5":
        # Stage 3.5: Context Extension and Thinking. LoRA for LLM.
        model.whisper.requires_grad_(False)
        model.adaptor.requires_grad_(False)
        model.inject_lora()  # PEFT freezes base LLM; only LoRA adapters are trainable
    elif stage == "4":
        # Stage 4: Chat and Voice Fine-Tuning. We fine-tune the entire model.
        model.whisper.requires_grad_(True)
        model.llm.requires_grad_(True)
        model.adaptor.requires_grad_(True)
            
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Stage {stage}] Trainable parameters: {trainable_params:,}")
    
    base_lr = config.get("lr", 1e-4)
    optimizer = AdamW(model.parameters(), lr=base_lr, weight_decay=0.0, eps=1e-8, betas=(0.9, 0.95))

    # Prepare model and optimizer with Accelerate
    model, optimizer = accelerator.prepare(model, optimizer)

    # 2. Setup Data Loader
    # Ray Data handles partitioning the dataset across workers.
    # We fetch the shard for this specific worker.
    dataset_shard = ray.train.get_dataset_shard("train")
    
    batch_size = config.get("per_device_batch_size", 4)
    
    # iter_torch_batches directly yields PyTorch tensors dicts
    dataloader = dataset_shard.iter_torch_batches(
        batch_size=batch_size, 
        prefetch_batches=2
    )

    # 3. Fault Tolerance: Load Checkpoint if available
    start_epoch = 0
    checkpoint = ray.train.get_checkpoint()
    if checkpoint:
        with checkpoint.as_directory() as ckpt_dir:
            accelerator.load_state(ckpt_dir)
            if os.path.exists(os.path.join(ckpt_dir, "extra_state.pt")):
                extra_state = torch.load(os.path.join(ckpt_dir, "extra_state.pt"), map_location="cpu")
                start_epoch = extra_state["epoch"] + 1

    # 4. Training Loop
    num_epochs = config.get("num_epochs", 1)
    grad_accum_steps = config.get("grad_accum", 1)
    
    # Use CrossEntropyLoss ignoring padding tokens
    # Dynamically fetch the pad_token_id from the tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-31B-it")
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)  # type: ignore
    
    for epoch in range(start_epoch, num_epochs):
        model.train()
        total_loss = 0.0
        steps = 0
        
        optimizer.zero_grad()
        
        for i, batch in enumerate(dataloader):
            # Move to device
            device = ray.train.torch.get_device()
            
            # The pipeline outputs 'audio_features' and 'text_tokens'
            audio_features = batch["audio_features"].to(device, dtype=torch.bfloat16)
            text_tokens = batch["text_tokens"].to(device, dtype=torch.long)
            
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                # Forward pass
                outputs = model(audio_features=audio_features, text_tokens=text_tokens)
                
                # Extract logits 
                logits = outputs.logits if hasattr(outputs, "logits") else outputs
                
                seq_audio = logits.shape[1] - text_tokens.shape[1]
                
                # Create full labels by prepending padding for the audio portion
                audio_labels = torch.full((text_tokens.shape[0], seq_audio), pad_token_id, dtype=torch.long, device=device)
                full_labels = torch.cat([audio_labels, text_tokens], dim=1)
                
                # Autoregressive next-token prediction loss
                # Shift logits and targets for next-token prediction
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = full_labels[..., 1:].contiguous()
                
                loss = criterion(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                
                # Scale loss by accumulation steps
                loss = loss / grad_accum_steps
            accelerator.backward(loss)
            
            if (i + 1) % grad_accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
            
            total_loss += loss.item() * grad_accum_steps
            steps += 1
            
        avg_loss = total_loss / max(1, steps)
        
        # 5. Checkpointing & Reporting
        metrics = {"loss": avg_loss, "epoch": epoch}
        
        with tempfile.TemporaryDirectory() as temp_ckpt_dir:
            # save_state handles ZeRO-3 safely across all processes
            accelerator.save_state(temp_ckpt_dir)
            if accelerator.is_main_process:
                torch.save({"epoch": epoch}, os.path.join(temp_ckpt_dir, "extra_state.pt"))
                ckpt = ray.train.Checkpoint.from_directory(temp_ckpt_dir)
            else:
                ckpt = None
                
            ray.train.report(metrics, checkpoint=ckpt)

def run_training_stage(stage: str, stage_config: dict, storage_path: str = "/mnt/cluster_storage"):
    """
    Runs a single stage of the 5-stage curriculum.
    """
    print(f"--- Starting Stage {stage} ---")
    
    # Guard ray.init() — Anyscale manages the cluster; calling init inside
    # a submitted job causes a double-init warning. Only init for local runs.
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
    
    from src.data.pipeline import get_datasets
    datasets_registry = get_datasets()
    dataset_key = stage_config["dataset"]
    dataset_info = datasets_registry[dataset_key]

    # Dataset path: mounted HF bucket at /mnt/cluster_storage/muse_data/<mount_name>/<subdir>
    # The hf-mount job mounts the bucket to /mnt/cluster_storage/muse_data/<mount_name>
    dataset_path = os.path.join(
        storage_path, "muse_data",
        dataset_info["mount_name"],
        dataset_info["annotations_subdir"]
    )
    audio_asset_base = os.path.join(
        storage_path, "muse_data",
        dataset_info["mount_name"],
        "assets"
    )

    # Build dataset streaming pipeline
    train_dataset = build_training_dataset(dataset_path, audio_asset_base=audio_asset_base)
    
    # Configure resources
    # Map to 4 workers for a single a10g x4 node
    scaling_config = ray.train.ScalingConfig(
        num_workers=4, 
        use_gpu=True,
    )
    
    # Fault tolerance configuration
    failure_config = ray.train.FailureConfig(max_failures=3)

    # Keep only 2 best checkpoints to avoid filling cluster storage.
    # Scored by lowest loss.
    checkpoint_config = ray.train.CheckpointConfig(
        num_to_keep=2,
        checkpoint_score_attribute="loss",
        checkpoint_score_order="min",
    )

    # Checkpoints are written to cluster storage during training,
    # then pushed to the HF bucket after each stage (see post-training block below).
    run_config = ray.train.RunConfig(
        name=f"muse-foundation-stage-{stage}",
        storage_path=os.path.join(storage_path, "checkpoints"),
        failure_config=failure_config,
        checkpoint_config=checkpoint_config,
    )
    
    # Calculate effective global batch size.
    # Per music.pdf: global = per_device * num_workers * grad_accum_steps
    global_batch_size = stage_config["batch_size"] * scaling_config.num_workers * stage_config["grad_accum"]
    
    # Launch Trainer
    trainer = TorchTrainer(
        train_loop_per_worker=train_loop_per_worker,
        train_loop_config={
            "stage": str(stage),
            "num_epochs": stage_config["epochs"],
            "per_device_batch_size": stage_config["batch_size"],
            "global_batch_size": global_batch_size,
            "grad_accum": stage_config["grad_accum"],
            "lr": stage_config["lr"],
        },
        datasets={"train": train_dataset},
        scaling_config=scaling_config,  # type: ignore
        run_config=run_config  # type: ignore
    )
    
    result = trainer.fit()
    print(f"Stage {stage} completed. Best checkpoint: {result.checkpoint}")
    return result.checkpoint

if __name__ == "__main__":
    storage_path = "/tmp/muse_data"
    
    # Pre-mount HF datasets on all alive nodes before training starts
    mount_on_all_nodes(storage_path)

    for stage, config in STAGE_CONFIGS.items():
        # 1. Run the training stage
        checkpoint = run_training_stage(stage, config, storage_path)

        # 2. Push stage checkpoint weights to the HF bucket (no local weight storage)
        if checkpoint is not None:
            import subprocess
            with checkpoint.as_directory() as ckpt_dir:
                hf_dest = f"{HF_WEIGHTS_BUCKET}/stage{stage}/"
                print(f"Pushing Stage {stage} weights to {hf_dest} ...")
                ret = subprocess.run(
                    ["hf", "buckets", "sync", ckpt_dir, hf_dest],
                    capture_output=True, text=True
                )
                if ret.returncode == 0:
                    print(f"Stage {stage} weights pushed successfully.")
                else:
                    print(f"Push failed: {ret.stderr}")

        # 3. Run evaluation and benchmark
        if checkpoint is not None:
            run_evaluation(
                test_dataset_path=os.path.join(storage_path, "muse_data", "AudioSkills-XL", "audioskills_xl"),
                checkpoint_path=checkpoint.path
            )
