## VoiceBench Local 0.1.0

Measure and compare short Whisper transcriptions on your own machine. Run PyTorch on CPU or Apple MPS and CTranslate2 on CPU. The CLI pairs recordings by PCM digest, order and reference, then recomputes latency percentiles, real-time factor, word and character error rates from stored observations.

Install the wheel in a Python 3.12 environment. Try `voicebench example --out example.html` to inspect 160 real measurements without a model download. The source archive includes configuration files, a pinned checkpoint preparation script and the tests. The README describes the hardware, scoring assumptions and limits.

The example contains numeric results only. No model or audio files are attached. This release is published without a code license.
