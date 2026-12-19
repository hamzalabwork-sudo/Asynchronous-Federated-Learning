<p align="center">
  <img src="docs/project-icon.svg" alt="Summary-Driven Asynchronous Federated Learning for IoT" width="120">
</p>

<p align="center">
  <a href="docs/RESEARCH.md"><img src="https://img.shields.io/badge/Research-Guide-2463C5.svg" alt="Research Guide"></a>
  <a href="sdafl/"><img src="https://img.shields.io/badge/Source-Code-0B806F.svg" alt="Source Code"></a>
  <a href="experiments/"><img src="https://img.shields.io/badge/Run-Experiments-7247B5.svg" alt="Run Experiments"></a>
  <a href="results/"><img src="https://img.shields.io/badge/Study-Results-AC521E.svg" alt="Study Results"></a>
</p>

# Summary-Driven Asynchronous Federated Learning for IoT

> Independent reproduction of *Summary-Driven Asynchronous Federated Learning: A Lightweight Approach for Secure IoT Inference* by Ahn, Kim and Lee.
>
> **SDA-FL** asks two questions about each device. Should it upload a model update? If it arrives late, how much should it contribute?
>
> - 🧮 **Screening** uses an Isolation Forest to check a compact summary of the device's data before a full upload.
> - 🕒 **Aggregation** weights accepted updates by their age and how closely the device's data resemble the global distribution.

## 📦 What's included

- [x] [SDA-FL implementation](sdafl/) and FedAvg, FedAsync, Krum and Trimmed Mean baselines
- [x] [Experiment runners](experiments/) for delay, robustness and communication cost
- [x] [Sample plots and CSV tables](results/) from the synthetic runs

[Full research guide](docs/RESEARCH.md)

## 🚀 Quick start

<details>
<summary>Clone the repository</summary>

```bash
git clone https://github.com/hamzalabwork-sudo/Asynchronous-Federated-Learning.git
cd Asynchronous-Federated-Learning
```

</details>

Use Python 3.10 or newer. From the repository root, run the Stafford simulation to see how a single slow device changes the training curve.

```bash
python -m pip install -r requirements.txt
python -m experiments.run_stafford
```

Run `python -m experiments.run_all` to regenerate all three experiments. Each runner writes plots and CSV files to `results/`.

## 📊 Reading the results

| Experiment | What to look for |
|---|---|
| [Stafford convergence](results/stafford_convergence.png) | One device takes six times as long to train. Synchronous FedAvg waits for it while asynchronous methods continue updating. |
| [HCRL robustness](results/hcrl_accuracy_vs_attack.png) | As the fraction of unreliable clients rises, the simulated FedAsync baseline loses accuracy more quickly than SDA-FL, Krum and Trimmed Mean. |
| [Communication cost](results/mh_communication.png) | The paper's assumptions of ten clients, 2 MB updates and 68-byte summaries yield a reduction from 20.0 MB to 14.1 MB per round. |

The included runs use **synthetic data** patterned on the three datasets in the paper. The loaders also accept local CSVs. The communication chart applies the paper's size assumptions, so it does not measure network traffic from this implementation.

## 📜 License

The reproduction is available under the [MIT License](LICENSE). It is independent of the original paper's authors.

## 📬 Contact

For questions about the study or its implementation, [open an issue](https://github.com/hamzalabwork-sudo/Asynchronous-Federated-Learning/issues).
