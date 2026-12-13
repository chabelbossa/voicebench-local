"""Two local engines share a feature extractor. Both use single-clip greedy decoding."""

import os


def decoder_prompt(processor, language):
    """Resolve the language against the actual checkpoint vocabulary."""
    from transformers.models.whisper.tokenization_whisper import (
        LANGUAGES,
        TO_LANGUAGE_CODE,
    )

    requested = language.lower()
    code = TO_LANGUAGE_CODE.get(requested, requested)
    if code not in LANGUAGES:
        raise ValueError(f"Unknown Whisper language: {language}")
    prefix = processor.get_decoder_prompt_ids(
        language=code, task="transcribe", no_timestamps=True
    )
    tokenizer = processor.tokenizer
    start = tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    prompt = [start] + [v for _, v in prefix]
    # Transformers computes the language ID as an offset. On 99-language
    # checkpoints the next offset is the translation task, not Cantonese.
    names = tokenizer.convert_ids_to_tokens(prompt)
    allowed = {f"<|{code}|>"}
    if code == "he":
        allowed.add("<|iw|>")  # spelling in some early Whisper vocabularies
    if (
        start != 50258
        or [rank for rank, _ in prefix] != [1, 2, 3]
        or names[0] != "<|startoftranscript|>"
        or names[1] not in allowed
        or names[2:] != ["<|transcribe|>", "<|notimestamps|>"]
    ):
        raise ValueError(
            f"Checkpoint lacks a compatible transcription prompt for {language}"
        )
    return prompt


def load(config, model_path):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import numpy as np
    import torch
    from transformers import WhisperProcessor

    device = config["device"]
    threads = config["threads"]
    # WhisperProcessor can use torch for feature extraction even for NumPy output.
    # Each measurement starts in a fresh CLI process.
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    processor = WhisperProcessor.from_pretrained(model_path, local_files_only=True)
    prompt = decoder_prompt(processor, config["language"])
    language_count = (
        processor.tokenizer.convert_tokens_to_ids("<|translate|>") - prompt[0] - 1
    )
    if (
        language_count not in (99, 100)
        or not prompt[0] < prompt[1] <= prompt[0] + language_count
    ):
        raise ValueError("Expected a multilingual Whisper tokenizer")

    if config["backend"] == "torch":
        from transformers import GenerationMixin, WhisperForConditionalGeneration

        if device == "mps" and (
            not torch.backends.mps.is_available()
            or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"
        ):
            raise RuntimeError("MPS unavailable or automatic fallback enabled")
        model = (
            WhisperForConditionalGeneration.from_pretrained(
                model_path,
                local_files_only=True,
                weights_only=True,
                dtype=torch.float32,
                attn_implementation="sdpa",
            )
            .eval()
            .to(device)
        )
        model.generation_config.forced_decoder_ids = None
        # Standard Whisper has 1,501 timestamp IDs after <|notimestamps|>.
        # Some older processors omit those strings from their saved tokenizer.
        expected_vocab_size = prompt[-1] + 1 + 1501
        if (
            model.config.decoder_start_token_id != prompt[0]
            or model.config.vocab_size != expected_vocab_size
            or model.config.num_mel_bins != processor.feature_extractor.feature_size
            or getattr(model.generation_config, "is_multilingual", True) is False
        ):
            raise ValueError(
                "Incompatible multilingual Whisper checkpoint or processor"
            )
        if model.device.type != device:
            raise RuntimeError("Requested execution settings unavailable")

        def decode(samples):
            feat = processor(
                samples,
                sampling_rate=16000,
                return_tensors="pt",
                return_attention_mask=True,
            )
            with torch.inference_mode():
                # Bypass the long-form pipeline and its automatic temperature retries.
                ids = GenerationMixin.generate(
                    model,
                    input_features=feat.input_features.to(device),
                    attention_mask=feat.attention_mask.to(device),
                    decoder_input_ids=torch.tensor([prompt], device=device),
                    max_new_tokens=128,
                    num_beams=1,
                    do_sample=False,
                    use_cache=True,
                )
            if device == "mps":
                torch.mps.synchronize()
            tokens = ids[0].tolist()
            if tokens[: len(prompt)] != prompt:
                raise RuntimeError("Unexpected decoder prefix")
            return tokens[len(prompt) :]
    else:
        import ctranslate2 as ct

        if ct.__version__ != "4.8.1":
            raise RuntimeError("The Whisper decoder budget requires CTranslate2 4.8.1")
        model = ct.models.Whisper(
            str(model_path),
            device="cpu",
            compute_type="float32",
            inter_threads=1,
            intra_threads=threads,
        )
        if (
            not model.is_multilingual
            or model.num_languages != language_count
            or model.n_mels != processor.feature_extractor.feature_size
        ):
            raise ValueError("Incompatible multilingual CT2 checkpoint or processor")
        if (
            model.compute_type != "float32"
            or model.device != "cpu"
            or model.num_workers != 1
        ):
            raise RuntimeError("Requested CTranslate2 execution settings unavailable")

        def decode(samples):
            f = processor(
                samples, sampling_rate=16000, return_tensors="np"
            ).input_features
            result = model.generate(
                ct.StorageView.from_array(f),
                [prompt],
                beam_size=1,
                sampling_topk=1,
                # In 4.8.1 the first decoding window is limited to half max_length.
                # The four-token prompt also leaves more than 128 slots available.
                max_length=2 * 128,
                return_no_speech_prob=False,
            )[0]
            return result.sequences_ids[0]

    if torch.get_num_threads() != threads or torch.get_num_interop_threads() != 1:
        raise RuntimeError("Requested PyTorch thread settings unavailable")

    def run(pcm):
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        tokens = decode(samples)
        text = processor.tokenizer.decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return text, len(tokens)

    return run
