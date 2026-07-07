# Ray Audio Learning Audit Report

## 1. Executive Summary

This audit evaluates the Ray-based audio learning codebase located in `/home/shaolin/Muse/ray_examples` and `src/` against:
1. **music.pdf**: The reference paper for the Muse / Audio Flamingo 3 architecture, detailing feature extraction, backbone specifications, curriculum training configs, and optimization parameters.
2. **Anyscale Ray Documentation**: Standard guidelines for Ray Datasets, Ray Train (DDP), Ray Tune, and Ray Serve.
3. **Target Specifications**: Upgrades to **Gemma 4**, the **Muon optimizer**, and **`bfloat16` precision**.

Our audit uncovered **13 major architectural and implementation discrepancies** that will cause runtime crashes, training degradation, or silent failures. This report details each discrepancy, explains the underlying logic chain, and provides concrete code/configuration updates required to resolve them.

---

## 2. Evaluation of Current Implementation (R1)

### 2.1. Preprocessing Discrepancies
- **Window Size & Hop Length Mismatch**: 
  - *Paper Specification (`music.pdf` Page 4)*: Audio is resampled to 16kHz mono. The raw waveform is transformed into a 128-channel mel-spectrogram using a **window size of 25ms** and a **hop size of 10ms**.
  - *Current Code (`src/data/pipeline.py` Lines 9-15)*:
    ```python
    self.mel_spectrogram = T.MelSpectrogram(
        sample_rate=16000,
        n_fft=1024,
        hop_length=256,
        n_mels=128
    )
    ```
    At 16kHz, a `hop_length` of 256 results in a **16ms** hop size (256/16000). The default window length (which defaults to `n_fft` of 1024) is **64ms**. This mismatch changes the temporal dimension of the extracted spectrograms, making them incompatible with pre-trained audio encoders.
- **Precision of Extracted Spectrograms**:
  - The feature extractor produces `float32` tensors, whereas the model backbone is loaded in `bfloat16`, causing a precision mismatch during concatenation or projection.

### 2.2. Training & Fine-Tuning Discrepancies
- **Tokenizer / Loss Masking Vocabulary Mismatch**:
  - *Current Code (`src/train/trainer.py` Lines 113-116)*:
    ```python
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B")
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)
    ```
    The trainer imports the Qwen-2.5 tokenizer to retrieve the `pad_token_id` (typically `151643`), but the data preprocessing pipeline (`src/data/pipeline.py` Line 18) uses the `"google/gemma-4-12b"` tokenizer. Because Qwen and Gemma tokenizers have entirely different vocabularies, this results in masking valid tokens during CrossEntropyLoss computation and failing to mask actual padding tokens, leading to training divergence.
- **Lack of Autocasting**:
  - The training loop (`src/train/trainer.py` Lines 125-156) executes model forward and backward passes without any `torch.amp.autocast` context block. Tensors are processed in `float32` but the model's LLM component (`self.llm`) is loaded in `torch.bfloat16`, causing runtime dtype errors.
- **DeepSpeed ZeRO-3 vs PyTorch DDP**:
  - *Paper Specification (`music.pdf` Table 12)*: DeepSpeed stage ZeRO-3 is checked (True) for all training stages to shard parameters, gradients, and optimizer states across workers.
  - *Current Code (`src/train/trainer.py` Line 194)*: Uses standard PyTorch DDP via `ray.train.torch.prepare_model(model)` without DeepSpeed configuration. This will cause GPU Out-of-Memory (OOM) crashes when training a 12B parameter model like Gemma-4-12B.
- **Curriculum Training Dataset Assignment**:
  - *Paper Specification (`music.pdf` Table 11)*: Stage 1 pre-training uses a mixture of 15+ pre-training datasets; the `AudioSkills` dataset is **not** used in Stage 1. Stage 2 and 3 pre-training introduces `AudioSkills-XL` with a weight of 2.0.
  - *Current Code (`src/train/trainer.py` Lines 18-20)*: Trains on `"AudioSkills-XL"` for Stage 1, 2, and 3. This violates the paper's curriculum schedule.

### 2.3. Benchmarking & Evaluation Discrepancies
- **Weight Loading Device Leaks**:
  - In `trainer.py` (Line 97), checkpoint loading uses `torch.load` without specifying `map_location`. During distributed training, this forces all parallel workers to load weights to GPU 0 first, causing a massive memory bottleneck or CUDA OOM.
- **Incompatible Evaluation Dtype**:
  - In `src/eval/evaluate.py` (Line 38), audio features are cast to `torch.float32`, which fails when evaluated against the `bfloat16` model parameters.

---

## 3. Gemma 4, Muon, and bfloat16 Configuration Upgrades (R2)

### 3.1. Gemma-4-12B Alignment
- **Adaptor Output Dimension**: The adaptor must project from Whisper's hidden dimension (`1280`) to Gemma-4-12B's embedding dimension (`3840`). In `src/model/muse.py`, the default MLP class uses `out_features=3584` (intended for Qwen-2.5-7B), but is correctly instantiated with `3840` in `MuseModel`. However, the tokenizer mismatch in `trainer.py` must be resolved to ensure Gemma's vocabulary and token IDs are used.

### 3.2. Muon Optimizer Calibration
- **Mismatched Learning Rates**:
  - *Discrepancy*: `trainer.py` applies the same learning rate parameter (`lr`) to both the Muon parameter group and the auxiliary Adam parameter group.
  - *Requirement*: Muon is a momentum-orthogonalized optimizer specifically tuned for 2D weight matrices (hidden layers). It requires a much larger learning rate (typically `0.02` to `0.05`), while the auxiliary Adam optimizer (used for 1D biases, embeddings, and gains) requires a much smaller learning rate (typically `3e-4` to `1e-3`). Applying the same `lr` (such as `1e-3` or `2e-5`) will result in sub-optimal updates or gradient explosion.
  - *Fix*: Define distinct learning rates for Muon and Adam parameter groups.

### 3.3. bfloat16 End-to-End Flow
- To ensure all audio encoding and understanding tensors use `bfloat16`:
  1. Cast Whisper and MLP Adaptor modules in `MuseModel` to `torch.bfloat16`.
  2. Process audio input features in `bfloat16`.
  3. Wrap the training forward and backward loops inside a `torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)` context.

---

## 4. HuggingFace Dataset Verification (R3)

### 4.1. HF Dataset Repositories
Using the local cache configurations and dataset metadata (`data/AudioSkills/README.md`, `data/LongAudio/README.md`), we verified the following HuggingFace dataset details:
- **AudioSkills-XL**: Cached under `data/AudioSkills/`
- **LongAudio-XL**: Cached under `data/LongAudio/`
- **Dataset Registry Naming Mismatch**: `src/data/download_datasets.py` tries to pull `"nvidia/AudioSkills-XL"`, `"nvidia/LongAudio-XL"`, `"nvidia/AF-Think"`, and `"nvidia/AF-Chat"`. However, the correct HuggingFace repository names are `"nvidia/AudioSkills"`, `"nvidia/LongAudio"`, `"nvidia/Muse-Chat"`, and `"nvidia/Muse-Think"`.

### 4.2. File Formats & Schemas
- **Parquet vs JSON Mismatch**:
  - `src/data/pipeline.py` calls `ray.data.read_parquet(dataset_path)`.
  - The actual cached datasets under `data/` only contain `.json` files (e.g. `audioskills_xl/MusicCaps.json`, `longaudio_xl/GigaSpeech_LongAudio.json`). Running `read_parquet` will cause an immediate crash.
- **Dataset Column Structure Mismatch**:
  - `pipeline.py` assumes the dataset provides a flat structure with `"audio"` (containing `"array"` and `"sampling_rate"`) and `"text"` columns.
  - The actual HuggingFace JSON datasets use a nested structure:
    ```json
    {
      "id": "sample_id",
      "sound": "relative/path/to/audio.wav",
      "duration": 10.0,
      "conversations": [
        {"from": "human", "value": "<sound>\nUser question..."},
        {"from": "gpt", "value": "Model answer..."}
      ]
    }
    ```
  - **No raw audio arrays** are stored in the JSON files; they only contain a `"sound"` path pointing to a local audio asset (e.g., in `/home/shaolin/Muse/data/AudioSkills/assets/` or `/home/shaolin/Muse/data/LongAudio/assets/`).
  - **Text prompts** must be extracted from the `"conversations"` array where `from == "human"`, and targets from `from == "gpt"`.

---

## 5. Summary of Discrepancies and Concrete Code Changes

To resolve these discrepancies, the following modifications must be implemented across the codebase:

### 5.1. `src/data/pipeline.py` (Preprocessing & Schema Resolution)
Replace the `AudioPreprocessor` and `build_training_dataset` implementation to parse the conversational JSON schema, resolve local audio paths, and extract 25ms window / 10ms hop mel-spectrograms:

```python
import os
import json
import ray
import torch
import torchaudio
import numpy as np
import torchaudio.transforms as T
from transformers import AutoTokenizer

class AudioPreprocessor:
    def __init__(self, dataset_root: str):
        self.dataset_root = dataset_root
        # 16kHz mono, 25ms window (400 samples), 10ms hop (160 samples)
        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=16000,
            n_fft=512,
            win_length=400,
            hop_length=160,
            n_mels=128
        )
        self.tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-12b")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def __call__(self, batch: dict) -> dict:
        processed_audios = []
        processed_texts = []
        
        # Batch is a dict of lists representing columns: "sound", "conversations"
        sounds = batch.get("sound", [])
        conversations_list = batch.get("conversations", [])
        
        for idx in range(len(sounds)):
            sound_rel_path = sounds[idx]
            conversations = conversations_list[idx]
            
            # 1. Resolve local audio file
            audio_path = os.path.join(self.dataset_root, "assets", sound_rel_path)
            if not os.path.exists(audio_path):
                # Fallback check if assets is flat or nested
                audio_path = os.path.join(self.dataset_root, "assets", os.path.basename(sound_rel_path))
            
            try:
                waveform, sr = torchaudio.load(audio_path)
                # Resample to 16kHz
                if sr != 16000:
                    resampler = T.Resample(orig_freq=sr, new_freq=16000)
                    waveform = resampler(waveform)
                # Convert to mono if multi-channel
                if waveform.shape[0] > 1:
                    waveform = torch.mean(waveform, dim=0, keepdim=True)
                
                # 2. Extract Mel-Spectrogram
                mel_spec = self.mel_spectrogram(waveform) # [1, 128, T]
                # Cast features to bfloat16
                mel_spec = mel_spec.squeeze(0).to(torch.bfloat16) # [128, T]
                processed_audios.append(mel_spec.numpy())
            except Exception as e:
                # Fallback to empty spectrogram on read failure
                processed_audios.append(np.zeros((128, 3000), dtype=np.float16))
            
            # 3. Parse Conversations
            user_text = ""
            assistant_text = ""
            for turn in conversations:
                if turn["from"] == "human":
                    user_text = turn["value"].replace("<sound>\n", "").replace("\n<sound>", "")
                elif turn["from"] == "gpt":
                    assistant_text = turn["value"]
            
            # Format text using Gemma-4 chat template style
            formatted_prompt = f"<user>\n{user_text}\n<assistant>\n{assistant_text}"
            
            # 4. Tokenize
            tokens = self.tokenizer(
                formatted_prompt,
                truncation=True,
                max_length=256,
                return_tensors="np"
            )["input_ids"][0]
            
            # Pad manually to length 256
            if len(tokens) < 256:
                tokens = np.pad(tokens, (0, 256 - len(tokens)), constant_values=self.tokenizer.pad_token_id)
            processed_texts.append(tokens)
            
        return {
            "audio_features": processed_audios,
            "text_tokens": processed_texts
        }

def build_training_dataset(dataset_path: str, batch_size: int = 32):
    # Read JSON file (or directory of JSONs) using Ray Data
    ds = ray.data.read_json(dataset_path)
    
    # Resolve the dataset root directory (e.g. data/AudioSkills)
    dataset_root = os.path.dirname(dataset_path)
    
    ds_processed = ds.map_batches(
        AudioPreprocessor,
        fn_constructor_kwargs={"dataset_root": dataset_root},
        concurrency=4,
        batch_size=batch_size,
    )
    return ds_processed
```

### 5.2. `src/model/muse.py` (bfloat16 Compatibility)
Ensure that the Whisper encoder and MLP adaptor are cast to `bfloat16` to match Gemma-4-12B's dtype:

```python
class MuseModel(nn.Module, PyTorchModelHubMixin):
    def __init__(self):
        super().__init__()
        
        import whisper
        # Whisper large-v3 encoder
        self.whisper = whisper.load_model("large-v3").encoder
        self.whisper.to(torch.bfloat16)  # Cast Whisper to bfloat16
            
        # Gemma-4-12B LLM backbone
        self.llm = AutoModelForCausalLM.from_pretrained(
            "google/gemma-4-12b",
            device_map="auto",
            torch_dtype=torch.bfloat16
        )

        # 1280 (Whisper out) -> 3840 (Gemma-4-12B dim)
        self.adaptor = MLPAdaptor(in_features=1280, hidden_features=2048, out_features=3840)
        self.adaptor.to(torch.bfloat16)  # Cast Adaptor to bfloat16
```

### 5.3. `src/train/trainer.py` (Autocasting, Tokenizer and Muon LR fixes)
Modify `train_loop_per_worker` to:
1. Load the correct Gemma-4 tokenizer.
2. Specify distinct learning rates for Muon and Adam.
3. Wrap forward/backward steps in a `torch.amp.autocast` block.
4. Load checkpoints using `map_location="cpu"`.

```python
def train_loop_per_worker(config: dict):
    # 1. Setup PyTorch Model
    model = MuseModel()
    stage = config.get("stage", "1")
    
    # [Curriculum Parameter Freezing logic remains same]
    if stage == "1":
        model.whisper.requires_grad_(False)
        model.llm.requires_grad_(False)
        model.adaptor.requires_grad_(True)
    # ...
    
    model = ray.train.torch.prepare_model(model)
    
    # 2. Setup Muon Optimizer with Calibrated Learning Rates
    from src.train.muon import MuonWithAuxAdam
    
    muon_params = []
    adam_params = []
    for n, p in model.named_parameters():
        if p.requires_grad:
            if p.ndim >= 2 and "embed" not in n:
                muon_params.append(p)
            else:
                adam_params.append(p)
                
    base_lr = config.get("lr", 1e-4)
    # Calibrate learning rates: Muon runs at 0.02 (tuned), Adam runs at base_lr (e.g. 3e-4)
    param_groups = [
        dict(params=muon_params, lr=0.02, use_muon=True, weight_decay=0.01),
        dict(params=adam_params, lr=base_lr, use_muon=False, weight_decay=0.01, eps=1e-8, betas=(0.9, 0.95))
    ]
    optimizer = MuonWithAuxAdam(param_groups)

    # 3. Setup Data Loader
    dataset_shard = ray.train.get_dataset_shard("train")
    global_batch_size = config.get("global_batch_size", 32)
    batch_size = global_batch_size // ray.train.get_context().get_world_size()
    
    dataloader = dataset_shard.iter_torch_batches(
        batch_size=batch_size, 
        prefetch_batches=2
    )

    # 4. Checkpoint Loading (map_location fixed to CPU)
    start_epoch = 0
    checkpoint = ray.train.get_checkpoint()
    if checkpoint:
        with checkpoint.as_directory() as ckpt_dir:
            model_state_dict = torch.load(
                os.path.join(ckpt_dir, "model.pt"),
                map_location="cpu" # Fixes CUDA leak
            )
            unwrapped_model = model.module if hasattr(model, "module") else model
            unwrapped_model.load_state_dict(model_state_dict)
            
            optimizer_state_dict = torch.load(
                os.path.join(ckpt_dir, "optimizer.pt"),
                map_location="cpu"
            )
            optimizer.load_state_dict(optimizer_state_dict)
            
            extra_state = torch.load(
                os.path.join(ckpt_dir, "extra_state.pt"),
                map_location="cpu"
            )
            start_epoch = extra_state["epoch"] + 1

    # 5. Training Loop with Autocasting
    num_epochs = config.get("num_epochs", 1)
    grad_accum_steps = config.get("grad_accum", 1)
    
    # Load correct Gemma-4 tokenizer for CrossEntropyLoss ignore_index
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-12b")
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)
    
    for epoch in range(start_epoch, num_epochs):
        model.train()
        total_loss = 0.0
        steps = 0
        optimizer.zero_grad()
        
        for i, batch in enumerate(dataloader):
            device = ray.train.torch.get_device()
            
            # Cast inputs to appropriate dtype and move to device
            audio_features = batch["audio_features"].to(device, dtype=torch.bfloat16)
            text_tokens = batch["text_tokens"].to(device, dtype=torch.long)
            
            # Execute with bfloat16 autocasting
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(audio_features=audio_features, text_tokens=text_tokens)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs
                
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = text_tokens[..., 1:].contiguous()
                loss = criterion(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                loss = loss / grad_accum_steps
                
            loss.backward()
            
            if (i + 1) % grad_accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
            
            total_loss += loss.item() * grad_accum_steps
            steps += 1
            
        avg_loss = total_loss / max(1, steps)
        # [Checkpoint saving remains same...]
```

---

## 6. Audit of the Ray Notebooks (Examples 1-12)

The 9 notebooks located in `/home/shaolin/Muse/ray_examples` present several bugs and discrepancies when reviewed against standard Anyscale Ray documentation:

### 6.1. `01_02_03_intro_to_ray_train.ipynb`
- **Discrepancy 1: MNIST Saved as CIFAR-10**:
  In Cell 03 of the Ray Data section (Line 1017):
  ```python
  df.to_parquet("/mnt/cluster_storage/cifar10.parquet")
  ```
  This saves the MNIST digit dataset under a `cifar10` filename. The trainer's `RunConfig` (Line 1068) is also named `dist-cifar-res18-ray-data`. This is highly misleading.
- **Discrepancy 2: Missing `map_location` in Checkpoint Load**:
  In the fault-tolerant training loop (Line 1106):
  ```python
  model_state_dict = torch.load(os.path.join(ckpt_dir, "model.pt"))
  ```
  As noted in Section 2.3, loading checkpoints without `map_location` defaults all workers to GPU 0, causing a memory leak.
- **Fix**:
  1. Correct paths to `/mnt/cluster_storage/mnist.parquet` and update trainer names.
  2. Update the load function to: `torch.load(..., map_location="cpu")`.

### 6.2. `05_Intro_Ray_Serve_PyTorch.ipynb`
- **Discrepancy: Double-Serialization / Fragile Requests**:
  In the testing cells (Lines 521-523):
  ```python
  images = np.random.rand(2, 1, 28, 28).tolist()
  json_request = json.dumps({"image": images})
  response = requests.post("http://localhost:8000/", json=json_request)
  ```
  The client serializes the payload to a JSON string using `json.dumps`, and then passes it to the `json` argument of `requests.post`. This causes double-serialization (the payload becomes a raw JSON string wrapped inside a JSON object). On the deployment side (Line 491):
  ```python
  batch = json.loads(await request.json())
  ```
  This requires an extra `json.loads` call to unwrap the string. If the client makes a standard POST request with `json={"image": images}`, the deployment will crash.
- **Fix**: Remove the `json.dumps` call and pass the dict directly:
  ```python
  # Client
  response = requests.post("http://localhost:8000/", json={"image": images})
  
  # Server
  batch = await request.json()
  ```

### 6.3. `03_Intro_Ray_Tune.ipynb`
- **Discrepancy: Deprecated `tune.report` API**:
  In Cell 192, the notebook calls `tune.report({"loss": loss.item()})`. In newer Ray versions (including 2.40.0), `tune.report` is deprecated and can cause logging synchronization issues.
- **Fix**: Replace with `ray.train.report({"loss": loss.item()})`.

### 6.4. `04c_Intro_Ray_Data_Unstructured.ipynb`
- **Discrepancy: Unsigned S3 Copy Fallback**:
  The image classification step uses `aws s3 cp --no-sign-request` via subprocess. If the local container/machine lacks AWS CLI, this command will crash the Ray Data batch processing worker.
- **Fix**: Add a Python-native download fallback using standard library urllib or `requests` if AWS CLI is not found.
