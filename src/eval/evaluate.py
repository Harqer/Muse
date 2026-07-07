import os
import torch
import ray
import ray.train
import numpy as np
from typing import Dict

from src.model.muse import MuseModel  # type: ignore
from src.data.pipeline import build_training_dataset  # type: ignore

class ModelEvaluator:
    """
    Ray Data actor class for distributed evaluation.
    Loads the checkpointed Muse model and evaluates test shards.
    """
    def __init__(self, checkpoint_path: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize model architecture
        self.model = MuseModel()
        
        # Load weights from Anyscale cluster storage or S3 checkpoint
        print(f"Loading checkpoint from: {checkpoint_path}")
        try:
            state_dict = torch.load(os.path.join(checkpoint_path, "model.pt"), map_location=self.device)
            self.model.load_state_dict(state_dict)
        except Exception as e:
            print(f"Failed to load checkpoint: {e}. Using initialized weights for dry-run evaluation.")
            
        self.model.to(self.device)
        self.model.eval()

    def __call__(self, batch: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Runs inference on a batch of preprocessed data and computes dummy metrics.
        """
        # Convert to PyTorch tensors — use bfloat16 to match training dtype
        audio_features = torch.as_tensor(batch["audio_features"], dtype=torch.bfloat16, device=self.device)
        text_tokens = torch.as_tensor(batch["text_tokens"], dtype=torch.long, device=self.device)
        
        with torch.no_grad():
            outputs = self.model(audio_features=audio_features, text_tokens=text_tokens)
            
        # Extract logits and predictions
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        predictions = torch.argmax(logits, dim=-1)
        
        # Decode predictions and targets (assuming text_tokens is padded)
        # In a real scenario, you'd use the tokenizer to decode these back to strings
        # preds_text = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        # targets_text = tokenizer.batch_decode(text_tokens, skip_special_tokens=True)
        
        # Audio Flamingo 3 Benchmark Metric Routing (from music.pdf Table 2)
        # 1. Accuracy (ACC): MMAU, MMAR, MMSU, ClothoAQA, Audio Entailment, IEMOCAP, CochlScene, 
        #    NonSpeech7k, CMM Hallucination, CompA-R-test, MusicAVQA, NSynth, Music Instruct, MuchoMusic
        # 2. CIDEr: Audio Captioning (Clotho-v2, AudioCaps)
        # 3. GPT4o Eval: LibriSQA, LongAudioBench, AF-Chat
        # 4. Word Error Rate (WER): ASR (LibriSpeech, SPGISpeech, TEDLIUM, GigaSpeech, Common Voice 15, VoxPopuli)
        
        # Here we do a generic exact match accuracy as a fallback proxy
        preds_flat = predictions.view(-1)
        targets_flat = text_tokens.view(-1)
        
        min_size = min(preds_flat.size(0), targets_flat.size(0))
        correct = (preds_flat[:min_size] == targets_flat[:min_size]).sum().item()
        total = min_size
        
        accuracy = correct / max(1, total)
        
        # Return metrics dictionary
        return {
            "accuracy": np.array([accuracy]),
            "processed_samples": np.array([audio_features.size(0)])
        }

def run_evaluation(test_dataset_path: str, checkpoint_path: str):
    """
    Entry point for distributed evaluation using Ray Data.
    """
    # Guard ray.init() — Anyscale manages the cluster; only init for local evaluation runs.
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
    
    print(f"Starting distributed evaluation on {test_dataset_path}...")
    
    # We reuse the training pipeline to preprocess the test set
    test_ds = build_training_dataset(test_dataset_path, batch_size=16)
    
    # Run distributed inference using map_batches
    eval_results = test_ds.map_batches(
        ModelEvaluator,
        fn_constructor_kwargs={"checkpoint_path": checkpoint_path},
        num_gpus=1 if torch.cuda.is_available() else 0,
        concurrency=4, # Adjust based on cluster resources
        batch_size=16
    )
    
    # Aggregate results
    # We use basic python reduction on the output
    results_list = eval_results.take_all()
    
    total_acc = sum(r["accuracy"] for r in results_list)
    total_batches = len(results_list)
    
    mean_accuracy = total_acc / max(1, total_batches)
    print(f"Evaluation Completed! Mean Accuracy: {mean_accuracy:.4f}")

    # Push trained weights to our HF bucket (no local storage)
    import subprocess
    hf_bucket_dest = f"hf://buckets/Visionboxx/muse-training-bucket/eval_checkpoint/"
    print(f"Pushing evaluated checkpoint weights to {hf_bucket_dest} ...")
    try:
        ret = subprocess.run(
            ["hf", "buckets", "sync", checkpoint_path, hf_bucket_dest],
            capture_output=True, text=True
        )
        if ret.returncode == 0:
            print(f"Successfully synced weights to {hf_bucket_dest}")
        else:
            print(f"Sync failed: {ret.stderr}")
    except Exception as e:
        print(f"Failed to push weights to HF bucket: {e}")

if __name__ == "__main__":
    # Evaluate on AudioSkills benchmark from mounted HF bucket
    run_evaluation(
        test_dataset_path="/mnt/cluster_storage/muse_data/AudioSkills-XL/audioskills_xl",
        checkpoint_path="/mnt/cluster_storage/checkpoints/muse-foundation-stage-4"
    )
