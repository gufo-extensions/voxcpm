# VoxCPM Gufo extension

A community [Gufo](https://github.com/gufo-org/gufo) extension for
[VoxCPM2](https://github.com/OpenBMB/VoxCPM), OpenBMB's tokenizer-free
multilingual text-to-speech model, on AMD Strix Halo (`gfx1151`).

> **Status:** 0.2.2 builds against Gufo 0.37.0 (extension API 0.3.24).
> Speech synthesis runs through `gufo serve tts` with an automatic voice,
> voice design and voice cloning, matches the reference implementation
> ([quality](docs/models/voxcpm2/QUALITY.md)) and is 1.8–1.9 times as fast as
> audio.cpp with the same Q8_0 file, 2.4–2.5 times with bfloat16 weights
> ([benchmarks](docs/models/voxcpm2/BENCHMARKS.md)).

## Model

| Provider | Model | Files |
| --- | --- | --- |
| `voxcpm2` | VoxCPM2 (2B parameters, 30 languages, 48 kHz output) | The Hugging Face directory [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2), or one of audio.cpp's VoxCPM2 GGUFs |

VoxCPM2 generates speech as continuous latents, one **patch** of four latent
frames (160 ms of audio) at a time. A 28-layer MiniCPM4 language model reads
the text and the patches so far; an 8-layer residual language model adds
acoustic detail; a 12-layer local diffusion transformer turns both into the
next patch in 10 Euler steps with classifier-free guidance; a 12-layer local
encoder feeds the patch back. AudioVAE V2 decodes the latents to 48 kHz audio
and encodes reference recordings at 16 kHz.

The provider loads either layout:

- the Hugging Face directory: `config.json`, `model.safetensors` (bfloat16),
  `audiovae.pth` (float32, read without PyTorch) and `tokenizer.json`;
- one GGUF file of audio.cpp's VoxCPM2 packages
  ([`audio-cpp/audio.cpp-gguf`](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/VoxCPM2-GGUF):
  `voxcpm2-bf16.gguf`, `voxcpm2-orig.gguf`, `voxcpm2-q8_0.gguf`), which embed
  the configuration and tokenizer. Q8_0 matrices stay 8-bit on the GPU: the
  products convert the values exactly and keep the activations in bfloat16
  (prompts of more than 128 rows: see the known limits), so the quantized
  file saves memory and generation time. Float16 and float32 tensors, and
  Q8_0 vectors and embedding tables, are converted to bfloat16 on load.

Other community GGUF conversions of VoxCPM2 use their own layouts and are
not supported.

The weights aren't part of this repository. OpenBMB publishes them under the
Apache-2.0 license. `gufo model install voxcpm2` downloads the four files of
the Hugging Face directory the provider loads (`7936080b`), and
`gufo model install voxcpm2-q8` audio.cpp's Q8_0 file at the revision tested
here (`661a224e`; audio.cpp replaced the file on November 15, and the new
one is not tested). Both check SHA-256 against `models.lock.json`. With
either ID as `--model` the server answers to the model name `voxcpm2`;
`--served-model-name` adds names.

## Use

```sh
MODEL=/models/VoxCPM2   # the Hugging Face directory, an audio.cpp GGUF,
                        # or voxcpm2 / voxcpm2-q8 once installed
gufo serve tts --model "$MODEL" \
  --voice anna=/voices/anna.wav --voice-text anna=/voices/anna.txt
```

- `GET /v1/audio/voices` lists `auto` (the model picks a voice),
  `voice-design` and every preset. Requests without `voice` use `auto`.
- **Voice design and style:** `instructions` describes the voice or the
  delivery in natural language ("A young woman, gentle and sweet voice",
  "slightly faster, cheerful tone"); it is put in parentheses before the
  text, as the reference does.
- **Cloning:** a preset (`--voice NAME=WAV`) or `reference_audio`. Without a
  transcript the recording conditions the voice in isolation: a preset
  without `--voice-text` and without a `.txt` beside the WAV, or
  `reference_audio` with `"voice_clone_mode": "speaker_embedding_only"`,
  which Gufo requires for a request without `reference_text` (VoxCPM2 has
  no speaker embedding; a `reference_text` sent along is not used). With a
  transcript (`--voice-text`, the `.txt` or `reference_text`) the recording
  is also continued, which the reference calls ultimate cloning. Any sample
  rate and channel count works: the recording is mixed down and resampled
  to 16 kHz. A reference is encoded once and cached.
- `seed` selects the diffusion noise; the same seed reproduces the audio
  exactly within one server (see the known limits). `max_new_tokens` caps the patches (6.25 per second); like the
  reference, generation also stops at 6 patches per text token plus 10, and a
  buffered request that reaches that cap is retried with the next seed, up to
  three attempts. Other sampling fields don't apply to VoxCPM2.
- Streams (`response_format: pcm`, SSE) send every 160 ms patch as soon as it
  is decoded.
- The provider asks `gufo serve tts` for two GPU hardware queues instead of
  the one Gufo gives speech models, so that AudioVAE decodes a patch while
  the generator computes the next. `GPU_MAX_HW_QUEUES`, set before starting
  the server, still takes precedence.
- Output is 48 kHz mono.

## Known limits

- Speed: generation takes 0.18–0.20 s per second of audio with the Q8_0
  file and 0.30 s with bfloat16 weights on Strix Halo, and the first audio
  arrives after 0.04–0.18 s ([benchmarks](docs/models/voxcpm2/BENCHMARKS.md)).
  That is 1.8–1.9 times as fast as audio.cpp with the same Q8_0 file and
  2.4–2.5 times with bfloat16 weights. The local DiT's products, with their
  22 activation rows, read Q8_0 weights at about 72 % of the memory
  bandwidth ([experiments](docs/models/voxcpm2/EXPERIMENTS.md)).
- Like the reference, VoxCPM2 sometimes keeps speaking after the text: a
  few extra syllables, now and then the whole sentence again. In 30 takes
  of short sentences the reference did so 4 times, Gufo with the bfloat16
  weights 2 times and with the Q8_0 file 8 times, audio.cpp with the same
  file 9 times ([quality](docs/models/voxcpm2/QUALITY.md#end-of-speech)).
  Another `seed` gives another take.
- One request runs at a time; Gufo queues the others.
- The decoding parameters are the reference's defaults (10 Euler steps,
  guidance 2.0); Gufo's API has no fields for them.
- Prompts of more than 128 rows (text tokens and reference patches) run on
  hipBLASLt, which reads bfloat16: with the Q8_0 file, each matrix of their
  prefill is first expanded to bfloat16 (rounded to 8 significant bits), so
  their prefill computes with slightly different weights than generation.
- Products of more than 32 rows (bfloat16) or 128 rows (Q8_0), such as the
  prefill of a prompt with a reference recording, use the hipBLASLt
  algorithm the server timed as fastest, which can differ from one start to
  the next. Such a take can then come out differently after a restart: on
  Gufo 0.36.0 the cloned benchmark paragraph with the Q8_0 file was 16.64 s
  long in three server starts and 17.12 s in a fourth
  ([benchmarks](docs/models/voxcpm2/BENCHMARKS.md)).
- Not implemented: the reference's optional text normalization and
  denoiser, LoRA adapters, VoxCPM 0.5B and 1.5.
- The tokenizer follows `tokenizer.json` as transformers 4 applies it.
  transformers 5 tokenizes text that starts with a space differently;
  the IDs differ only there.

## Responsible use

Voice cloning produces realistic speech in another person's voice. Clone
only voices you are allowed to use, and don't use the extension for
impersonation, fraud or disinformation; OpenBMB forbids those uses of VoxCPM
and recommends marking generated audio as such
([risks and limitations](https://github.com/OpenBMB/VoxCPM/blob/300e4260b509066151d623dc9c0aa922cf82232b/README.md#%EF%B8%8F-risks-and-limitations)).
The extension adds no watermark or other marking to the audio; laws on
synthetic media, such as labeling duties, may apply where you publish it.

## Build with Gufo

The extension needs extension API 0.3.24 (Gufo 0.36.0 or a later 0.3
release; 0.1.1 builds against Gufo 0.34.0 and 0.35.0); `flake.nix` pins the
revision it was built and tested with.

```sh
git clone https://github.com/gufo-org/gufo
cd gufo
cmake --preset release -DGUFO_EXTENSION_DIRS=/path/to/voxcpm
cmake --build --preset release --parallel 4
./build/release/gufo diagnose --section extensions
```

With Nix, `nix build` in this repository builds the pinned Gufo revision with
this extension.

## Tests

CPU tests (configuration, probe, tokenizer, weight readers) run without the
model, and so does the GPU test of the matrix-core products and weight tiles
(`voxcpm.products`, against a double-precision sum of the same operands).
The model tests read `GUFO_VOXCPM_MODEL` (the Hugging Face directory) and
`GUFO_VOXCPM_GGUF` (an audio.cpp GGUF) and are skipped without them; they
compare the generator and the AudioVAE with tensors that
`tools/reference/generator_golden.py` recorded from OpenBMB's
implementation.

`voxcpm_synthesize MODEL OUT.wav TEXT [--instruct TEXT] [--reference AUDIO
[--reference-text TEXT]] [--seed N] [--cfg G] [--timesteps N] [--repeat N]
[--stream]` is the development driver; `voxcpm_gemm_bench [REPEATS [q8]]`
times the product kernels at the model's shapes.

## Release history

- 0.2.2 (2026-11-27): cloning without a transcript works over HTTP. Gufo
  marks such a clone `speaker_embedding_only` (a preset without a
  transcript, or `voice_clone_mode` in the request), and the runner
  rejected that flag, so `gufo serve tts` answered 500; it now conditions
  on the recording alone. Cloning with a transcript and the other modes are
  unchanged.
- 0.2.1 (2026-11-26): `flake.nix` pins Gufo 0.37.0 (`684b716a`); the
  tests and Gufo's TTS suite pass on it. The extension's code is unchanged.
- 0.2.0 (2026-11-24): builds against Gufo 0.36.0 (`4a7d8c6d`) and needs
  extension API 0.3.24; Gufo 0.35.0 and earlier keep 0.1.1. The provider
  declares two hardware queues, so `gufo serve tts` decodes AudioVAE
  alongside generation without `GPU_MAX_HW_QUEUES`: 4–5 % faster with the
  Q8_0 file, 3–4 % with bfloat16 weights
  ([benchmarks](docs/models/voxcpm2/BENCHMARKS.md)). Synthesis is unchanged.
- 0.1.1 (2026-11-18): `flake.nix` pins Gufo 0.35.0 (`0260e116`), whose TTS
  suite takes the sample rate from the server; the tests and the suite pass
  unchanged. `gufo model install voxcpm2` (or `voxcpm2-q8`) installs the
  tested weights. The extension's code is unchanged and still builds
  against Gufo 0.34.0, which ignores the model list.
- 0.1.0 (2026-11-15): first release. VoxCPM2 from the Hugging Face directory
  or audio.cpp's GGUFs through `gufo serve tts`: automatic voice, voice
  design and voice cloning. Builds against Gufo 0.34.0 (`2845939b`) with
  extension API 0.3.

## License

The extension source is MIT licensed ([LICENSE](LICENSE)). Code adapted from
other projects keeps their licenses; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

This is an independent community project, not affiliated with or endorsed
by OpenBMB or AMD. Model, product and company names belong to their owners
and only identify the models and hardware the extension supports.

Maintainer: [@mduka](https://github.com/mduka).
