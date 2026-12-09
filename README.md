# SignalML-CE

Embedded digital signal processing and machine learning on the TI-84 Plus CE, implemented in C for the eZ80 architecture. The project explores numerical algorithms, performance measurement, and executable-size optimization on resource-constrained hardware.

![Held-out signal classification on actual hardware](media/classifier.jpg)

## Features

- **SIGNALML:** synthetic signal generation, direct DFT, radix-2 FFT, inverse FFT, adjustable ideal low/high-pass frequency-domain filters, and on-device timing and error comparisons.
- **MLCE:** linear and logistic regression, batch gradient descent, loss visualization, adjustable learning rate, and multivariable classification of synthetic signals.
- Separate executables and fixed-size buffers; no desktop ML framework is required for on-device training.

## Hardware results

Tested on a TI-84 Plus CE running OS 5.4.0.0034 using the CE C/C++ toolchain. Times and errors below are recorded from the calculator display.

| Measurement | Result |
|---|---:|
| Mean initial FFT speedup (3 trials, 128 samples) | 55.87× |
| Initial maximum absolute magnitude-spectrum deviation | 2.98 × 10⁻⁶ |
| Optimized FFT speedup (1 trial) | 56.74× |
| Optimized maximum absolute magnitude-spectrum deviation | 3.34 × 10⁻⁶ |
| DSP compressed .8xp file size | 8,711 → 4,279 bytes (50.88% reduction) |
| Held-out synthetic classification | 12/12 correct at 60 epochs |
| Classifier training BCE at 60 epochs | 0.4587 |

Raw readings are in `results/`. The initial speedup is the mean of the displayed trial ratios. The size comparison concerns stored executables, not peak runtime RAM. DFT/FFT agreement is not an independent ground-truth accuracy test.

## Signal classifier

The classifier generates 128-sample synthetic waveforms with varying frequencies, amplitudes, phases and deterministic 43 Hz interference. It extracts three features: normalized spectral band contrast (Goertzel bins 2–7 versus 10–17), scaled zero crossings, and centered mean squared amplitude. Logistic regression learns three weights and a bias from 16 training signals, using binary cross-entropy and batch gradient descent. Twelve separately generated test signals are excluded from gradient updates.

Confusion matrix at 60 epochs (rows actual, columns predicted):

| | Low | High |
|---|---:|---:|
| Low | 6 | 0 |
| High | 0 | 6 |

The synthetic classes have well-separated frequency bands. Perfect accuracy on this small test set does not establish real-world generalization or superiority over a simple spectral threshold baseline. The two programs are separate executables; the classifier uses its own Goertzel feature extraction rather than calling SIGNALML.

## Build and run

Install the [CE C/C++ toolchain](https://github.com/CE-Programming/toolchain) and ensure its bin directory is on PATH. Install compatible [CE C libraries](https://github.com/CE-Programming/libraries) on the calculator, including LibLoad and GraphX. From the repository root:

```sh
(cd dsp && make)
(cd ml && make)
```

Transfer `dsp/bin/SIGNALML.8xp` and `ml/bin/MLCE.8xp` using TI Connect CE. Tested on OS 5.4; newer OS versions can restrict native program execution. Back up calculator data before troubleshooting. Do not reset or update the calculator solely to install these programs.

### Controls

| Key | SIGNALML | MLCE |
|---|---|---|
| ENTER | Reset | Train 1 epoch |
| GRAPH | Time/spectrum | Train 10 epochs |
| TRACE | Mix tones | Loss view |
| ZOOM | DFT/FFT | Confusion matrix (signal mode) |
| MODE | Filter toggle | Cycle model modes |
| WINDOW | Benchmark | — |
| Y= | Interference toggle | — |
| DEL | Low/high-pass | Reset model |
| + / − | Cutoff | Learning rate |
| Arrows | Amplitude/frequency | Inspect held-out signals |
| CLEAR | Exit | Exit |

## Repository layout

- `dsp/` — optimized DSP source and makefile
- `ml/` — machine learning source and makefile
- `results/` — recorded hardware measurements
- `media/` — hardware photographs

## Limitations and future work

More sample sizes, repeated optimized benchmarks, independent numerical reference checks, larger and harder datasets, baseline comparisons, and repeated runtime-memory tests would strengthen the evaluation. Loss history is limited to the first 100 epochs. No live sensor acquisition is implemented.

## Development note

Developed with AI-assisted code generation and debugging; compiled, transferred, and experimentally tested on physical calculator hardware by Mariana Restrepo.
