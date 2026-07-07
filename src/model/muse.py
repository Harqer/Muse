import torch
import torch.nn as nn
from transformers import AutoModelForMultimodalLM, AutoConfig
from huggingface_hub import PyTorchModelHubMixin

class MLPAdaptor(nn.Module):
    """
    MLP Adaptor mapping Whisper features to Gemma-4 LLM embedding space.
    1280 (Whisper large-v3) -> 2048 -> 3840 (Gemma-4-12B hidden dim)
    """
    def __init__(self, in_features=1280, hidden_features=2048, out_features=3840):
        super().__init__()
        # Simplified MLP projection based on research patterns
        self.proj = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.GELU(),
            nn.Linear(hidden_features, out_features)
        )
        
    def forward(self, x):
        return self.proj(x)

class MuseModel(nn.Module, PyTorchModelHubMixin):
    """
    Muse/Audio Flamingo 3 architecture facsimile.
    - Whisper large-v3 encoder
    - MLP Audio Adaptor
    - Gemma-4-12B LLM backbone
    """
    def __init__(self):
        super().__init__()
        
        import whisper
        # Whisper large-v3 (unified speech/music/audio encoder)
        self.whisper = whisper.load_model("large-v3").encoder
        self.whisper.to(torch.bfloat16)  # Cast Whisper to bfloat16
            
        # Gemma-4-12B LLM backbone.
        # IMPORTANT: device_map must be None for Ray Train DDP.
        # Ray's prepare_model() handles device placement — one model copy per worker GPU.
        self.llm = AutoModelForMultimodalLM.from_pretrained(
            "google/gemma-4-31B-it",
            device_map=None,              # required for DDP
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,       # stream weights to avoid peak CPU OOM
        )

        # MLP adaptor: Whisper 1280-dim -> Gemma-4 3840-dim
        self.adaptor = MLPAdaptor(in_features=1280, hidden_features=2048, out_features=3840)
        self.adaptor.to(torch.bfloat16)

    def inject_lora(self):
        """
        Injects LoRA adapters into the LLM backbone using PEFT.
        Freezes the base LLM weights and adds trainable LoRA adapters.
        """
        try:
            from peft import get_peft_model, LoraConfig, TaskType
            
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            )
            
            # PEFT automatically freezes base model weights and adds small trainable LoRA layers.
            # Base 12B weights remain frozen; only LoRA adapters (~40M params) are trainable.
            self.llm = get_peft_model(self.llm, lora_config)
            print("Successfully injected LoRA into LLM.")
            self.llm.print_trainable_parameters()
        except ImportError:
            print("PEFT library not found. Cannot inject LoRA adapters.")
            raise

    def forward(self, audio_features, text_tokens=None, attention_mask=None):
        """
        Forward pass for Muse.
        audio_features: [batch, 128, T] mel spectrograms (bfloat16)
        text_tokens:    [batch, seq_len] input IDs (long)
        attention_mask: [batch, seq_len] optional text attention mask (0/1)
        """
        
        # 1. Encode Audio with Whisper large-v3
        # Input:  [B, 128, T] mel spectrogram
        # Output: [B, seq_a, 1280]
        audio_embeds = self.whisper(audio_features)
            
        # 2. Project audio features into Gemma-4 embedding space
        # [B, seq_a, 1280] -> [B, seq_a, 3840]
        audio_embeds_llm = self.adaptor(audio_embeds)
        
        if text_tokens is not None:
            # 3. Get text embeddings from LLM embedding table
            text_embeds = self.llm.get_input_embeddings()(text_tokens)  # [B, seq_t, 3840]
            
            # 4. Prepend audio tokens to text tokens
            # Full sequence: [audio_prefix | text_tokens] -> [B, seq_a + seq_t, 3840]
            inputs_embeds = torch.cat([audio_embeds_llm, text_embeds], dim=1)
            
            # 5. Build attention mask that covers BOTH audio prefix and text.
            # Audio prefix tokens are always fully attended to (all ones).
            audio_mask = torch.ones(
                audio_embeds_llm.shape[:2],
                dtype=torch.long,
                device=audio_embeds_llm.device
            )  # [B, seq_a]
            
            if attention_mask is not None:
                # Prepend audio mask to existing text mask
                full_mask = torch.cat([audio_mask, attention_mask], dim=1)  # [B, seq_a + seq_t]
            else:
                text_mask = torch.ones(
                    text_embeds.shape[:2],
                    dtype=torch.long,
                    device=text_embeds.device
                )  # [B, seq_t]
                full_mask = torch.cat([audio_mask, text_mask], dim=1)  # [B, seq_a + seq_t]
            
            outputs = self.llm(inputs_embeds=inputs_embeds, attention_mask=full_mask)
        else:
            outputs = self.llm(inputs_embeds=audio_embeds_llm)
            
        return outputs
