# DSPlib

A lightweight, header-only C++20 DSP library for learning DSP and building audio plugins.

### Build

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

### Documentation

API documentation is published via GitHub Pages at [aaronstrachardt.github.io/DSPlib](https://aaronstrachardt.github.io/DSPlib/).

To generate it locally (requires Doxygen and Graphviz):

```sh
cmake --build build --target docs
```

Output is written to `docs/doxygen/html/index.html`.

### API Conventions

- **Namespaces**: Processors and core types live in `dsp::`; filter design factories live in `dsp::filter::`; math helpers live in `dsp::math::`.
- **Precision**: Templated processors default to `float` (`std::floating_point Sample = float`); sample rates are always `double` (default `48000.0`).
- **Real-time safety**: Audio processing (`processSample`, `process`, `reset`) is `noexcept` and non-allocating. Out-of-place `process(in, out)` and in-place `process(buffer)` overloads are provided consistently.

#### Supported

- **Filters (`dsp/filter/`)**: Direct Form I `dsp::Biquad`, `dsp::FilterChain`, configurable `dsp::DCBlocker`, and RBJ + Butterworth factories (`dsp::filter::biquad`, `dsp::filter::biquadCoeffs`, `dsp::filter::designBand`, `dsp::filter::butterworthLowpass/Highpass`).
- **EQ (`dsp/eq/`)**: Multi-band `dsp::ParametricEQ` (default 8 bands) with octave-domain parameter smoothing and analytical magnitude response query.
- **Distortion (`dsp/distortion/`)**: Cubic `dsp::SoftClipper`.
- **Modulation (`dsp/modulation/`)**: Multi-waveform `dsp::LFO` (sine, triangle, saw, square).
- **Utilities (`dsp/util/`)**: Radix-2 `dsp::fft`, `dsp::SpectrumAnalyzer`, `dsp::cascadeMagnitudeDb`, `dsp::OnePole` smoother, `dsp::dryWetMix`, and `dsp::math::dbToGain` / `dsp::math::gainToDb`.

### AI

AI is used only for documentation and tests.
