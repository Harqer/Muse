# Ray Codebase Auditor Handoff Report

## 1. Observation

### Observation 1.1: Mel-Spectrogram Extraction Discrepancy
- **music.pdf Page 4 (Feature Extraction)**:
  > "Given an audio input A, we first resample it to 16kHz mono. The raw waveform is then transformed into a 128-channel mel-spectrogram using a window size of 25ms and a hop size of 10ms."
- **src/data/pipeline.py Lines 9-15**:
  ```python
  9:         self.mel_spectrogram = T.MelSpectrogram(
  10:             sample_rate=16000,
  11:             n_fft=1024,
  12:             hop_length=256,
  13:             n_mels=128
  14:         )
  ```
  *At a sample rate of 16kHz, a hop_length of 256 corresponds to a 16ms hop size (256/16000), not the 10ms specified. The window size (omitted, defaulting to `n_fft` of 1024) is 64ms, not 25ms (which should be 400 samples).*

---

### Observation 1.2: Model Backbone Mismatch
- **music.pdf Page 4 (Large Language Model (LLM))**:
  > "Large Language Model (LLM). We employ Qwen-2.5-7B [118] as our backbone, a decoder-only causal LLM with 7B parameters, 36 hidden layers, and 16 attention heads."
- **src/model/muse.py Lines 36-41**:
  ```python
  36:         # Gemma-4-12B LLM backbone
  37:         self.llm = AutoModelForCausalLM.from_pretrained(
  38:             "google/gemma-4-12b",
  39:             device_map="auto",
  40:             torch_dtype=torch.bfloat16
  41:         )
  ```
- **src/data/pipeline.py Lines 17-18**:
  ```python
  17:         # Initialize the Gemma-4-12B tokenizer for text tokens
  18:         self.tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-12b")
  ```

---

### Observation 1.3: Tokenizer and Pad Token ID Mismatch
- **src/train/trainer.py Lines 113-116**:
  ```python
  113:     from transformers import AutoTokenizer
  114:     tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B")
  115:     pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
  116:     criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)
  ```
  *The training loop imports the Qwen/Qwen2.5-7B tokenizer to read the `ignore_index` ID (e.g. 151643), while the actual data pipeline uses the `"google/gemma-4-12b"` tokenizer. This causes pad tokens to be incorrectly processed in training, failing to ignore the padding tokens in loss calculation.*

---

### Observation 1.4: Optimizer Architecture Mismatch
- **music.pdf Page 19 (Appendix A.1 Training Details)**:
  > "During training, we use an effective batch size of 1024, the AdamW optimizer (learning rate = 10^−4, weight decay = 0.1), and train using fp16 precision."
- **src/train/trainer.py Lines 59-76**:
  ```python
  59:     # Use Muon for 2D+ hidden weights and Adam for the rest
  60:     from src.train.muon import MuonWithAuxAdam
  ...
  72:     param_groups = [
  73:         dict(params=muon_params, lr=lr, use_muon=True, weight_decay=0.01),
  74:         dict(params=adam_params, lr=lr, use_muon=False, weight_decay=0.01, eps=1e-8, betas=(0.9, 0.95))
  75:     ]
  76:     optimizer = MuonWithAuxAdam(param_groups)
  ```
  *The optimizer uses the Muon optimizer variant (`MuonWithAuxAdam` from `src/train/muon.py`) rather than the standard AdamW optimizer described in the paper. Further, the same learning rate (`lr`) is applied to both the Muon and Adam parameter groups.*

---

### Observation 1.5: Curriculum Training Dataset Composition Mismatch
- **music.pdf Section 5 (Page 7) & Table 11 (Page 33)**:
  - *Stage 1 is alignment pre-training. It uses a mixture of 15+ datasets (with `AudioSkills-XL` excluded, marked `-`).*
  - *Stage 2 & 3 use a mixture of 25+ datasets (with `AudioSkills-XL` weighted at 2.0).*
  - *Stage 3.5 uses a mixture including `LongAudio-XL` and `AF-Think`.*
- **src/train/trainer.py Lines 17-23 (STAGE_CONFIGS)**:
  ```python
  17: STAGE_CONFIGS = {
  18:     "1": {"epochs": 1, "batch_size": 64, "lr": 1e-3, "grad_accum": 1, "dataset": "AudioSkills-XL"},
  19:     "2": {"epochs": 1, "batch_size": 16, "lr": 2e-5, "grad_accum": 2, "dataset": "AudioSkills-XL"},
  20:     "3": {"epochs": 1, "batch_size": 4, "lr": 2e-5, "grad_accum": 4, "dataset": "AudioSkills-XL"},
  21:     "3.5": {"epochs": 2, "batch_size": 4, "lr": 5e-5, "grad_accum": 4, "dataset": "LongAudio-XL"},
  22:     "4": {"epochs": 2, "batch_size": 2, "lr": 5e-5, "grad_accum": 8, "dataset": "AF-Chat"}
  23: }
  ```
  *The codebase trains on a single dataset per stage. Most critically, Stage 1 is trained on `"AudioSkills-XL"`, which is not used in Stage 1 according to the paper's dataset composition table (Table 11).*

---

### Observation 1.6: DeepSpeed ZeRO-3 vs PyTorch DDP Mismatch
- **music.pdf Table 12 (Page 34)**:
  > "DeepSpeed stage: Zero3"
- **src/train/trainer.py Line 57 & Line 194**:
  ```python
  57:     model = ray.train.torch.prepare_model(model)
  ...
  194:     scaling_config = ray.train.ScalingConfig(
  195:         num_workers=4, 
  196:         use_gpu=True,
  197:     )
  ```
  *The codebase uses standard PyTorch DDP without any DeepSpeed Stage 3 configuration, which will cause Out-Of-Memory (OOM) errors during training since Gemma-4-12B cannot fit on standard single GPU nodes.*

---

### Observation 1.7: Precision & Autocasting Mismatch
- **music.pdf Table 12**:
  - *Specifies `bf16` is checked (True) for all stages.*
- **src/train/trainer.py Lines 130-156**:
  *There is no autocasting or bfloat16 cast context block in the training loop. Tensors are processed in float32. Since `self.llm` in `MuseModel` is loaded in `torch.bfloat16`, this will cause type mismatch crashes in model forward execution.*

---

### Observation 1.8: Dataset Naming Discrepancies
- **README.md Lines 12-15 & 553-556**:
  - Lists HuggingFace dataset names as:
    - `"nvidia/AudioSkills"`
    - `"nvidia/LongAudio"`
    - `"nvidia/Muse-Chat"`
    - `"nvidia/Muse-Think"`
- **src/data/download_datasets.py Lines 7-12**:
  ```python
  7:     datasets = [
  8:         "nvidia/AudioSkills-XL",
  9:         "nvidia/LongAudio-XL",
  10:         "nvidia/AF-Think",
  11:         "nvidia/AF-Chat"
  12:     ]
  ```
  *The dataset loader tries to pull `-XL` and `AF-` prefixes instead of using the standard repository names.*

---

### Observation 1.9: Ray Dataset Read Format Mismatch
- **src/data/pipeline.py Line 69**:
  ```python
  69:     ds = ray.data.read_parquet(dataset_path)
  ```
- **data/AudioSkills/README.md Line 264**:
  > "Dataset Format: Modality: Audio (WAV/MP3/FLAC) + Text (JSON)"
- **data/AudioSkills/audioskills_xl/ and data/LongAudio/longaudio_xl/**:
  *Only contain `.json` files (e.g. `MusicCaps.json`, `DailyTalk_LongAudio.json`). No parquet files are present. Therefore, `read_parquet` will fail.*

---

### Observation 1.10: Dataset Schema Feature Mismatch
- **src/data/pipeline.py Lines 25-46**:
  ```python
  25:         # We assume the dataset provides 'audio' (dict with 'array' and 'sampling_rate') and 'text'
  26:         for i in range(len(batch.get("text", []))):
  27:             audio_array = torch.tensor(batch["audio"][i]["array"], dtype=torch.float32)
  ...
  39:             text_prompt = batch["text"][i]
  ```
- **data/AudioSkills/README.md Lines 267-286 (JSON Schema Example)**:
  ```json
  [
    {
      "id": "ID",
      "sound": "Name of the wav file.",
      "duration": "The duration in floating point.",
      "conversations": [
        {"from": "human", "value": "<sound>\nThe Question."},
        {"from": "gpt", "value": "The Answer."}
      ]
    }
  ]
  ```
  *The dataset schema consists of `"id"`, `"sound"`, `"duration"`, and `"conversations"`. There are no `"audio"` or `"text"` columns. The text prompt and target answers are nested in a conversational array. In addition, the raw dataset contains no audio arrays, only audio file name strings (meaning audio files must be resolved locally).*

---

### Observation 1.11: Ray Checkpoint Loading Without Device Map
- **src/train/trainer.py Line 97**:
  `model_state_dict = torch.load(os.path.join(ckpt_dir, "model.pt"))`
- **ray_examples/01_02_03_intro_to_ray_train.ipynb (Line 1106)**:
  `model_state_dict = torch.load(os.path.join(ckpt_dir, "model.pt"))`
  *Loading PyTorch weights in distributed training without `map_location` results in loading onto GPU 0 for all workers, causing a memory leak/OOM.*

---

### Observation 1.12: MNIST vs CIFAR-10 Naming Inconsistency in Ray Train Notebook
- **ray_examples/01_02_03_intro_to_ray_train.ipynb (Line 1017-1018)**:
  ```python
  df.to_parquet("/mnt/cluster_storage/cifar10.parquet")
  ```
  *MNIST is converted to parquet but saved with `cifar10` name. The training run config also uses the name `dist-cifar-res18-ray-data`.*

---

### Observation 1.13: Double-Serialization / Fragile Requests in Ray Serve Notebook
- **ray_examples/05_Intro_Ray_Serve_PyTorch.ipynb Lines 521-524**:
  ```python
  521: images = np.random.rand(2, 1, 28, 28).tolist()
  522: json_request = json.dumps({"image": images})
  523: response = requests.post("http://localhost:8000/", json=json_request)
  ```
- **OnlineMNISTClassifier.__call__ (Line 491)**:
  ```python
  491:         batch = json.loads(await request.json())
  ```
  *The client double-serializes the JSON payload. This is a fragile request handling flow.*

---

## 2. Logic Chain

1. **Model Backbone & Mismatched Tokenizer**:
   - The paper specifically uses Qwen-2.5-7B as the base LLM.
   - However, the `MuseModel` implementation in `muse.py` loads `google/gemma-4-12b`.
   - The `trainer.py` code imports `Qwen/Qwen2.5-7B` just to extract the `pad_token_id`.
   - Since Qwen and Gemma tokenizers have entirely different vocabularies and token assignments, using Qwen's pad token ID to mask Gemma's tokens causes correct tokens to be masked out and padding tokens to be included in loss calculation.

2. **Feature Extractor Incompatibility**:
   - The paper specifies 25ms window and 10ms hop for the audio spectrograms.
   - `pipeline.py` uses PyTorch defaults which yield a 64ms window and 16ms hop. This mismatch changes the temporal dimension and frequency patterns of audio embeddings, deviating from the paper's representations.

3. **Data Loading Crash (Parquet vs JSON)**:
   - The Ray training pipeline relies on `ray.data.read_parquet` to load datasets.
   - The Hugging Face datasets and the local caches under `data/` only contain `.json` files.
   - Running `read_parquet` on JSON files will cause an immediate crash.

4. **Schema & Feature Incompatibility**:
   - Even if parquet format was used, `pipeline.py` assumes columns `"audio"` (with arrays and samplerate) and `"text"`.
   - The actual datasets under `nvidia/AudioSkills` and `nvidia/LongAudio` have a nested conversation structure and no audio arrays (only audio file name strings).
   - This schema mismatch ensures that the map_batches step in `pipeline.py` crashes due to missing keys or indices.

5. **Memory Management / Scale Deficiencies**:
   - The training configuration is set to DDP with zero-sharding on large models (Gemma-4-12B), contrary to the paper's configuration of DeepSpeed ZeRO-3.
   - The checkpoint loading does not use `map_location`, causing CUDA out-of-memory errors on GPU 0.

---

## 3. Caveats

- Direct API query calls to Hugging Face Hub using HF CLI were not executed due to network-only execution restrictions and timed-out terminal approval prompts. However, the exact formats and metadata were verified by reading the local caches (`data/AudioSkills/README.md`, `data/LongAudio/README.md`) and the workspace `README.md`.
- No modifications were written to source files in `src/`, adhering to the read-only exploration constraint.

---

## 4. Conclusion

The current codebase contains critical mismatches and bugs that would prevent successful execution and training:
- Incompatible dataset loading and format (reads Parquet but datasets are JSON; expects `"audio"`/`"text"` columns but dataset has `"conversations"`/`"sound"`).
- Architectural discrepancies (backbone is Gemma-4-12B but tokenizer loaded for training padding is Qwen-2.5-7B; optimizer is Muon but paper uses AdamW).
- Memory scaling limitations (uses standard PyTorch DDP instead of DeepSpeed ZeRO-3 as specified in the paper, and lacks `map_location` in checkpoint loading).

---

## 5. Verification Method

To verify these discrepancies:
1. **Model Backbone**: Inspect `src/model/muse.py` line 37-41 and compare with `music.pdf` Page 4.
2. **Loss Masking**: Inspect `src/train/trainer.py` line 114 vs `src/data/pipeline.py` line 18.
3. **Dataset Schema**: Check the structure of `data/AudioSkills/audioskills_xl/MusicCaps.json` and compare it to the dictionary accesses in `src/data/pipeline.py` lines 25-57.
4. **Spectrogram Window/Hop**: Compare `src/data/pipeline.py` lines 9-15 with `music.pdf` Page 4 (Feature Extraction).
5. **Checkpoints without map_location**: Compare `src/train/trainer.py` line 97 and `src/eval/evaluate.py` line 25.
