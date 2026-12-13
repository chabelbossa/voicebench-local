# VoiceBench Local

**Did my transcription change make the same clips faster, and did it change the words?** VoiceBench measures local Whisper inference and compares matched runs. It checks the audio, references and execution settings before showing the difference. A single report lets you inspect every timed request. A paired report calls out predictions that changed.

## Try the packaged example

The [v0.1.0 release](https://github.com/chabelbossa/voicebench-local/releases/tag/v0.1.0) contains a wheel, a source archive and SHA-256 checksums. Using Python 3.12, install the wheel in an empty environment. The example requires PyYAML but no speech model, network at runtime or GPU.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install https://github.com/chabelbossa/voicebench-local/releases/download/v0.1.0/voicebench_local-0.1.0-py3-none-any.whl
voicebench --version
voicebench example --out example.html
```

Open `example.html` locally. For machine-readable results, run `voicebench example` without the output flag. The tool recalculates the table from [160 measured timings and edit counts](src/voicebench/example.json). No recorded speech, transcript or model is included.

## Measure your own clips

The basic package reads and compares saved results. Install the optional inference dependencies for new measurements. These commands start from a fresh source checkout on macOS or Linux. The live example was tested on Apple Silicon with Python 3.12.13. The ASR dependencies need compatible platform wheels.

```sh
git clone --branch v0.1.0 https://github.com/chabelbossa/voicebench-local.git
cd voicebench-local
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[asr]'
```

Create a local file named `clips.json`. Each audio file must be a distinct mono PCM16 WAV at 16 kHz, at most 30 seconds long. Give each a unique string ID and a scoreable reference. The **first clip** measures the first request separately. All others are timed on each pass. The minimum is two clips in total. WAV paths resolve relative to the manifest.

```json
[
  {"id":"warm","wav":"audio/first.wav","reference":"A first recording."},
  {"id":"a","wav":"audio/a.wav","reference":"Please call me on Tuesday."},
  {"id":"b","wav":"audio/b.wav","reference":"I received both files."}
]
```

Save a YAML file named `local.yaml`. Paths to the manifest and model resolve relative to the YAML file. Use a trusted, self-contained **multilingual Whisper** checkpoint with its matching processor and a standard 99- or 100-language token layout. For a CTranslate2 directory, include the compatible Whisper tokenizer and feature extractor as in [the staging script](examples/stage.py).

Quote the language name or code in YAML. VoiceBench checks the resolved language, task and timestamp tokens before timing. The older 99-language vocabulary in the example cannot encode Cantonese (`yue`). The CLI rejects that pairing. English-only checkpoints and long-form transcription are outside this release.

```yaml
backend: torch
device: cpu
threads: 1
language: "en"
model: models/whisper
manifest: clips.json
repeats: 2
```

Run each condition in a separate process. Keep the input order fixed. Change `threads` to 4 in `local.yaml` between the two runs.

```sh
voicebench run --config local.yaml --out runs/one.json
# Edit only the thread count before the next command.
voicebench run --config local.yaml --out runs/four.json
voicebench report runs/four.json --out runs/four.html
voicebench compare runs/one.json runs/four.json --out runs/pair.html
```

Each new output needs an unused path. `report` without `--out` prints recomputed metrics. `compare` always prints JSON. A negative p90 difference means the second run had the lower p90. The two runs may differ in at most one of device or requested thread count. A changed backend, host record or model directory requires an explicit `--systems` comparison. Even this mode rejects mismatched clip order, audio hashes, references, first clip, decoder language or pass count.

**Local data.** The raw JSON and HTML can include identifiers, predictions, references and runtime metadata. Review them before sharing. Run files carry a schema version and directory fingerprint. Validation catches inconsistent inputs, not intentional editing. Use trusted local files and models.

## What is timed?

```mermaid
flowchart LR
    A[Configuration and WAVs] --> B[Check and stage PCM]
    B --> C[Hash model directory]
    C --> D[Load one engine]
    D --> E[Time first clip]
    E --> F[Time remaining clips in order]
    F --> G[Run JSON]
    G --> H[Recompute edits and rates]
    H --> I[Single or paired HTML]
```

* Input decoding, hashing and loading are outside warm latency. Load time includes importing the backend. File hashing can warm the filesystem cache. The first clip is separate from warm observations and their error rates.
* Each timed request starts with PCM conversion and ends after text decoding. It covers feature extraction, greedy generation and synchronization on MPS. There is no queue, server, concurrency or network in this path. The prompt specifies a language, the transcription task and no timestamps. Both engines have a budget of 128 new IDs. [CTranslate2 4.8.1 halves the length setting in this decoding window](https://github.com/OpenNMT/CTranslate2/blob/v4.8.1/src/models/whisper.cc#L267-L275), so the adapter passes 256. Engines can count a final special token differently. A result at the limit is a reason to inspect the transcript for truncation.
* Backends are PyTorch FP32 on CPU or Apple MPS and CTranslate2 FP32 on CPU. The thread setting controls Torch intra-op parallelism for both backends, including feature extraction. It also sets CT2 intra-op parallelism. Torch inter-op threads and CT2 inter-worker concurrency are set to one. OS thread counts and GPU cores are outside these controls. Feature extraction and decoding implementations can differ across backends. Use `--systems` for that comparison.
* Median is the ordinary sample median. p90 and p95 use the nearest rank, sorted observation ceil(p × n). The real-time factor is total warm request time divided by total timed audio duration. Audio seconds per second is its reciprocal. Requests per second describes serial processing with no queue.
* Peak resident set size is the process high-water mark, including imports and buffers. It is not a GPU allocation measurement. macOS reports bytes and Linux reports KiB. Both are converted to MiB.
* WER and CER pool Levenshtein edit counts over reference words or characters. The normalizer case-folds and applies NFC, preserves Unicode letters, marks and numbers, and splits on everything else. Character scoring removes spaces and compares code points. Insertions can take a rate over 100%. Inspect identifiers, negation and numbers separately. A repeated recording is still one recording.
* The model fingerprint hashes relative file names and contents except paths with a `.cache` component. Use a dedicated model directory. The host record compares OS, architecture, CPU string, Python and selected package versions. It cannot identify physical machines uniquely or control their load.

## What happened on this Mac?

A shared Apple M3 Pro running macOS 27.2.1 and Python 3.12.13 ran the Kinyarwanda example in the following order and then in reverse. Each timing cell uses 20 requests on the same ten clips. CTranslate2 had the lowest warm p90 in the first order. Four-thread PyTorch CPU had the lowest in the second. The same ordering of the clips in every process makes it possible to inspect this change request by request. Reversing the configuration order once leaves background load and time of day uncontrolled.

| Engine | Warm p90 forward | Warm p90 reverse | WER, both runs |
|---|---:|---:|---:|
| Torch CPU, 1 thread | 1.622 s | 2.032 s | 11.11% |
| Torch CPU, 4 threads | 1.508 s | 1.047 s | 11.11% |
| Torch MPS, 4 CPU threads | 2.663 s | 1.985 s | 11.11% |
| CTranslate2 CPU, 4 threads | 1.219 s | 1.272 s | 11.11% |

The decoded text matched exactly across the eight processes for each paired request. Each process scored 24 word edits in 216 reference words and 32 character edits in 1,340 reference characters, counting two passes. These ten studio-read examples come from a training shard. They do not measure out-of-sample Kinyarwanda accuracy. All timings reflect other work running on this machine. The experiment cannot rank these engines for other devices or workloads.

## Reproduce the example with real inference

Use the activated source environment above, plus Git, uv and FFmpeg. The pinned preparation project uses native Apple Silicon. The original manifest used FFmpeg 9.0.1. Expect downloads of roughly 575 MB for speech data and 967 MB for weights, plus dependencies and a locally converted copy of the model. Use a new `work` directory. The code pins the checkpoint files by SHA-256. If you already have the exact eight files in `work/models/torch`, use `--offline` on the staging command.

```sh
mkdir -p work
git clone https://github.com/chabelbossa/kinyarwanda-asr-benchmark.git work/source
(
  cd work/source || exit 1
  git checkout --detach 5f8337d4e492b91d4cdc08b3af40c7525e73f28e
  uv sync --locked
  .venv/bin/python -m rwbench prepare --count 50 --seed 20261129 --out work/data
)
python examples/prepare.py work/source/work/data work/clips.json
python examples/stage.py work/models
```

The manifest uses the designated warm-up and the first ten evaluation items. The checkpoint was fine-tuned using Whisper's Swahili language token, so these configurations set `language: sw` even though the recordings are Kinyarwanda. For a CPU-only run omit `metal` from both loops. The final evidence export expects all eight processes.

```sh
for mode in cpu1 cpu4 metal ct2
do voicebench run --config "examples/$mode.yaml" --out "work/runs/forward-$mode.json" || exit 1
done
for mode in ct2 metal cpu4 cpu1
do voicebench run --config "examples/$mode.yaml" --out "work/runs/reverse-$mode.json" || exit 1
done
voicebench compare work/runs/forward-cpu4.json work/runs/forward-ct2.json --systems --out work/paired.html
python examples/freeze.py work/runs work/my-evidence.json
```

The export is specific to this example. It checks the original suite fingerprint and retains measurements and edit counts without the audio or text. A different resampler, clip order or reference may change that fingerprint. The complete source manifest SHA-256 was `35dd4cefa69eb18d2dc6ad427df71ad6fa9559a1ed627ca73d2e246124c53578`. For an independent check, manually sort the 20 times of any run and compare the 18th and 19th values to its reported p90 and p95.

### Tests

From the source checkout with the package installed, run `python -m unittest discover -s tests -v`. The optional integration tests require the prepared ten-clip example and both CPU models. They also join the evaluation clips into a 30-second signal to check the CT2 token budget and CPU thread settings during feature extraction.

```sh
VOICEBENCH_INTEGRATION=1 python -m unittest discover -s tests -v
```

### Credits and reuse

The example uses [Bateesa's Rw Tts Dataset](https://huggingface.co/datasets/Bateesa/rw-tts-dataset/tree/94c2d411a30a01e84addae6def3e067b3d26d113) and [Digital Umuganda and Mbaza NLP's Whisper Small Kinyarwanda](https://huggingface.co/DigitalUmuganda/whisper_small_kinyarwanda/tree/e29a6667dc1dad18ae9c2177492cd0022c6e5ad5), each under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Selected audio was resampled to mono 16 kHz, the checkpoint was converted locally for CTranslate2 and only numeric results are packaged. The input data and model retain their own terms. No license is granted here for the new VoiceBench code.
