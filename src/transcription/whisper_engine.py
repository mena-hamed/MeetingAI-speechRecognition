
import torch
from safetensors.torch import load_file
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from peft import LoraConfig, get_peft_model, TaskType


class WhisperEngine:

    def __init__(self, model_choice="Fine-tuned Whisper"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_choice

        if model_choice == "Fine-tuned Whisper":
            self.model, self.processor = self._load_finetuned()
        else:
            self.model, self.processor = self._load_baseline()

        self.model.to(self.device)
        self.model.eval()

        self.model.generation_config.language = None
        self.model.generation_config.task = "transcribe"
        self.model.generation_config.forced_decoder_ids = None

    def _load_finetuned(self):
        checkpoint = "./whisper_lora_best"

        print("Loading original Whisper Small architecture...")

        base_model = WhisperForConditionalGeneration.from_pretrained(
            "openai/whisper-small",
            torch_dtype=torch.float32,
            low_cpu_mem_usage=False
        )

        base_model.config.use_cache = True

        # Reconstruct the exact LoRA configuration used during training.
        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.SEQ_2_SEQ_LM
        )

        print("Reconstructing LoRA layers...")

        peft_model = get_peft_model(base_model, lora_config)

        # The Kaggle trainer saved the underlying Whisper model,
        # including its injected LoRA layers.
        print("Loading saved fine-tuned weights...")

        state_dict = load_file(
            f"{checkpoint}/model.safetensors",
            device="cpu"
        )

        whisper_model = peft_model.base_model.model

        result = whisper_model.load_state_dict(
           state_dict,
           strict=False
        )

        if result.unexpected_keys or result.missing_keys != ["proj_out.weight"]:
           raise RuntimeError(
            f"Checkpoint mismatch. Missing: {result.missing_keys}, "
            f"Unexpected: {result.unexpected_keys}"
        )

        whisper_model.tie_weights()

        print("Checkpoint loaded:", result)

        processor = WhisperProcessor.from_pretrained(
            checkpoint,
            local_files_only=True
        )

        return whisper_model, processor

    def _load_baseline(self):
        name = "openai/whisper-small"

        processor = WhisperProcessor.from_pretrained(name)

        model = WhisperForConditionalGeneration.from_pretrained(
            name,
            low_cpu_mem_usage=False
        )

        return model, processor

    def transcribe(self, audio, language=None):
        inputs = self.processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt"
        )

        input_features = inputs.input_features.to(
            device=self.device,
            dtype=next(self.model.parameters()).dtype
        )

        with torch.inference_mode():
            predicted_ids = self.model.generate(
                input_features,
                language=language,
                task="transcribe",
                max_new_tokens=225
            )

        return self.processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True
        )[0].strip()
