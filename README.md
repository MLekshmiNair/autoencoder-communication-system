# Autoencoder-Based Communication System

An end-to-end communication system in which the **transmitter and receiver are learned together as one neural network** (an autoencoder), instead of being designed block by block. Two architectures, a fully connected (linear) autoencoder and a 1D convolutional autoencoder, are trained over an AWGN channel and compared with conventional uncoded M-PSK. An extension applies the same idea to sending real text: the 128 ASCII characters.

The approach follows the idea of learning the physical layer end to end introduced by O'Shea and Hoydis (2017).

## How it works

```
message s ──► one-hot ──► Transmitter ──► Normalization ──► + AWGN ──► Receiver ──► ŝ
                          └──────────── trained end to end as one network ────────────┘
```

- **Messages:** one of **M = 2^k** messages (k bits), fed to the network as a one-hot vector of length M.
- **Transmitter (encoder):** maps the message to **n** real channel values. The code rate is **R = k/n** bits per channel use.
- **Channel:** the encoded message is normalized to unit energy per channel use, then additive white Gaussian noise is added with variance σ² = 1 / (2R · Eb/N0).
- **Receiver (decoder):** maps the noisy values to a score for each of the M messages, and picks the highest.
- **Training:** cross-entropy loss and the Adam optimizer, at a fixed **Eb/N0 of 7 dB**, for 20 epochs on 100,000 random messages (80% train, 10% validation, 10% test).

| Model | Transmitter | Receiver |
|---|---|---|
| **Linear autoencoder** | Linear(M→M) → ReLU → Linear(M→n) | Linear(n→M) → ReLU → Linear(M→M) |
| **1D CNN autoencoder** | Conv1d → MaxPool → Conv1d → Linear(→n) | Linear → ConvTranspose1d → Upsample → ConvTranspose1d → Linear(M→M) |

**Configurations:** M = 4, 16 and 256, each at R = 1 and R = 1/2.

| M | k (bits) | n at R = 1 | n at R = 1/2 |
|---|---|---|---|
| 4 | 2 | 2 | 4 |
| 16 | 4 | 4 | 8 |
| 256 | 8 | 8 | 16 |

**Baseline:** uncoded M-PSK with Gray coding and maximum-likelihood detection. Each M-PSK symbol carries one message in a single complex symbol (2 real dimensions).

All results are plotted against **Eb/N0** (energy per bit), so the autoencoders and M-PSK are compared on the same scale.

## Results

Block error rate (BLER) is the fraction of messages decoded wrongly. With 10,000 test messages, the smallest measurable BLER is 10⁻⁴, so curves stop there.

| | |
|---|---|
| ![BLER, M = 4](Images/bler_M4.png) | ![BLER, M = 16](Images/bler_M16.png) |
| ![BLER, M = 256](Images/bler_M256.png) | ![Learned constellation, M = 4, R = 1](Images/constellation_M4.png) |

BLER at selected Eb/N0 values:

| M | System | 0 dB | 4 dB | 6 dB |
|---|---|---:|---:|---:|
| 4 | Linear AE, R = 1 | 0.153 | 0.024 | 0.0041 |
| 4 | Linear AE, R = 1/2 | 0.123 | 0.015 | 0.0025 |
| 4 | 1D CNN AE, R = 1 | 0.161 | 0.028 | 0.0049 |
| 4 | 1D CNN AE, R = 1/2 | 0.128 | 0.015 | 0.0020 |
| 4 | Uncoded QPSK | 0.150 | 0.025 | 0.0050 |
| 16 | Linear AE, R = 1/2 | 0.209 | 0.019 | 0.0020 |
| 16 | 1D CNN AE, R = 1/2 | 0.215 | 0.022 | 0.0017 |
| 16 | Uncoded 16-PSK | 0.583 | 0.381 | 0.27 |
| 256 | Linear AE, R = 1/2 | 0.337 | 0.026 | 0.0030 |
| 256 | 1D CNN AE, R = 1/2 | 0.353 | 0.031 | 0.0048 |
| 256 | Uncoded 256-PSK | 0.961 | 0.938 | 0.92 |

### Observations

- **The autoencoder rediscovers QPSK.** For M = 4 and R = 1 (one complex symbol per message, the same as QPSK), both autoencoders match QPSK's BLER. The learned constellation is four equally spaced points on a circle, a rotated QPSK, found without being told anything about modulation.
- **Lower rate helps.** For every M, R = 1/2 performs better than R = 1, by about 1 dB, because each message is spread over twice as many channel uses and the network learns a code with more distance between messages.
- **Large gains over M-PSK at higher M.** For M = 16 and 256, the autoencoders are far better than M-PSK. Part of this gain comes from the autoencoders using n channel uses per message, while M-PSK packs all k bits into a single complex symbol, so its constellation points become very close together.
- **Linear vs 1D CNN:** both architectures perform similarly. The linear autoencoder is slightly better in most configurations and is much simpler.

## Extension: sending ASCII text

The linear autoencoder is applied to real data: the **128 ASCII characters** (M = 128, k = 7 bits) sent over **n = 4** channel uses, a rate of R = 1.75 bits per channel use. It is trained at 7 dB on 128,000 samples (1,000 per character) and evaluated using the symbol (character) error rate and bit error rate, compared with the theoretical performance of 128-QAM and 128-PSK.

![SER and BER for ASCII transmission](Images/ascii_ser_ber.png)

- The character error rate falls from 7.2% at 7 dB to 0.5% at 10 dB, and no errors were measured from 14 dB.
- At 10 dB, the test sentence *"Hello! This message was sent through a noisy channel by an autoencoder."* was received with no errors.
- A sampled sine wave, quantized to 128 levels and sent as ASCII characters, was received with no errors at 14 dB:

![Sine wave sent through the autoencoder](Images/ascii_sine.png)

Note that 128-QAM and 128-PSK send each character in one complex symbol (2 real channel uses), while the autoencoder uses 4, so they are shown as references rather than an equal comparison.

## Repository structure

```
├── 01_linear_autoencoder.ipynb        # set M and R in the configuration cell
├── 02_cnn1d_autoencoder.ipynb         # set M and R in the configuration cell
├── 03_mpsk_baseline.ipynb             # set M in the configuration cell
├── 04_compare_bler.ipynb              # plots all saved results together
├── 05_ascii_text_transmission.ipynb   # extension: sending text
├── Images/                            # result plots used in this README
└── README.md
```

## Getting started

```bash
pip install torch numpy pandas matplotlib scipy
```

1. Run `01_linear_autoencoder.ipynb` and `02_cnn1d_autoencoder.ipynb` for each configuration: set `M` (4, 16 or 256) and `R` (1 or 1/2) in the configuration cell and run all cells. Each run saves its BLER results to a CSV file.
2. Run `03_mpsk_baseline.ipynb` for each M.
3. Run `04_compare_bler.ipynb` to plot all the results together.
4. Run `05_ascii_text_transmission.ipynb` for the text extension.

No dataset is needed: all messages are generated randomly. Each configuration takes about 1–3 minutes on a CPU.

## Reference

> T. O'Shea and J. Hoydis, "An Introduction to Deep Learning for the Physical Layer," *IEEE Transactions on Cognitive Communications and Networking*, vol. 3, no. 4, pp. 563–575, 2017.

## Authors

- **M. Lekshmi Nair**: [GitHub](https://github.com/your-username) · [LinkedIn](https://www.linkedin.com/in/your-profile)
- **K. Sathvik Kamath**: [GitHub](https://github.com/coauthor-username)
- **Ameenudeen P. E.**
