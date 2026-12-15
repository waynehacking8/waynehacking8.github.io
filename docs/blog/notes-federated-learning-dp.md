---
description: "FedAvg under Non-IID data, DP-SGD, and secure aggregation and measured negative results."
date: "2026-05-31"
updated: "2026-07-21"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/federated-dp.webp"
tags:
  - Privacy
  - Federated Learning
  - Differential Privacy
---

# FedAvg Under Non-IID Data: What DP-SGD and Secure Aggregation Protect

*2026-05-31 · updated 2026-07-21 · privacy-preserving ML*

<figure class="pb-article-hero">
  <img src="/assets/blog/federated-dp.webp" alt="Google Research figure on federated learning with differential privacy" loading="eager" decoding="async">
  <figcaption><strong>Figure 1.</strong> Federated learning with formal differential-privacy guarantees. Noise perturbs every model update, so the trained model drifts from the unnoised path (black). In Google’s example the DP-FTRL model (blue) ends closer to unnoised training than the DP-SGD model (orange).<span class="pb-cap-src">Source: <a href="https://research.google/blog/federated-learning-with-formal-differential-privacy-guarantees/">Google Research</a>.</span></figcaption>
</figure>

Federated learning keeps raw examples on each client, yet two problems remain. Non-IID client data (each client's data follows a different distribution) pulls the local updates apart, and the updates themselves can still leak information. The [**federated-learning-lab**](https://github.com/waynehacking8/federated-learning-lab) implements FedAvg, FedProx, SCAFFOLD, DP-SGD, and secure aggregation from scratch. Its tests and experiments show where Non-IID data causes client drift and where extra communication rounds matter more than a different optimizer. They also show which privacy threat each defense covers.

The repository includes 33/33 passing tests and cross-checks the implementations against the cited literature.

## The FedAvg training loop

Raw training examples remain on each client, while model updates are sent to an aggregation server. The canonical FedAvg loop ([McMahan et al., 2017](https://proceedings.mlr.press/v54/mcmahan17a.html)) is:

1. The server broadcasts the global model.
2. Each client runs a few local SGD epochs on its own data.
3. Each client returns its updated weights.
4. The server computes a data-size-weighted average to produce the next global model.

FedAvg keeps raw examples local, but heterogeneous client distributions make the local updates drift in different directions.

## The Non-IID problem: client drift

FedAvg works best when participating clients sample similar distributions. Real clients differ: one hospital sees a different case mix from another, and one phone’s keyboard sees different language. Under Non-IID data, the average of those local updates can land in a region that is poor for many clients. This is client drift.

The lab implements and measures two common corrections:

- **FedProx** adds a proximal term that penalizes movement too far from the global model. It can stabilize training when clients are heterogeneous ([Li et al., 2020](https://proceedings.mlsys.org/paper_files/paper/2020/hash/1f5fe83998a09396ebe6477d9475ba0c-Abstract.html)).
- **SCAFFOLD** tracks control variates that estimate and subtract the drift direction. It communicates more state, but corrects bias that FedProx only damps ([Karimireddy et al., 2020](https://proceedings.mlr.press/v119/karimireddy20a.html)).

On the label-skewed MNIST split in this repository, FedProx and SCAFFOLD did not consistently outperform FedAvg by a large margin. Increasing communication rounds sometimes had more effect.

## Differential privacy: local data can still leak

Keeping raw data on-device does not by itself provide privacy. Model updates can expose information through membership inference (testing whether a record was in the training set) or gradient inversion (rebuilding training inputs from gradients). DP-SGD ([Abadi et al., 2016](https://dl.acm.org/doi/10.1145/2976749.2978318)) adds a formal differential-privacy bound to training.

DP-SGD changes each training step in two ways:

1. **Per-sample gradient clipping** bounds each example’s contribution to a maximum norm `C`.
2. **Gaussian noise** adds noise calibrated to `C` to the summed gradients.

An $(\varepsilon,\delta)$-DP bound limits how much the output distribution can change when one example is added or removed. Lower $\varepsilon$ generally requires more noise, so the report must show privacy budget and utility together.

## Secure aggregation hides individual updates

DP limits what the final model can reveal. Secure aggregation addresses a different threat: an aggregation server inspecting each client’s update. Clients mask their updates so the server can recover only the sum. The individual masks cancel when aggregated ([Bonawitz et al., 2017](https://research.google/pubs/practical-secure-aggregation-for-privacy-preserving-machine-learning/)).

The two mechanisms are complementary. DP bounds model leakage, while secure aggregation limits what the server observes during training.

## Implementation checks

A clipping bug or miscalibrated noise multiplier can invalidate the intended privacy bound. The lab therefore checks four things:

- Implementations cover FedAvg, FedProx, SCAFFOLD, FedPer, Byzantine-robust aggregation, FedAdam, and FedLoRA.
- DP tests check clipping and noise behavior rather than only final accuracy.
- Literature cross-checks verify that measured behavior is consistent with the cited methods.
- The 33/33 tests and negative results remain in the repository with reproduction commands.

→ Implementations, tests, and negative results:
[github.com/waynehacking8/federated-learning-lab](https://github.com/waynehacking8/federated-learning-lab)

## Exercises

1. A hospital network trains with FedAvg. One hospital sees a very different case mix from the others. What happens to the averaged update?
2. FedProx and SCAFFOLD both address drift. Which one communicates more state, and what does it correct that the other only damps?
3. A model trains on-device, so no raw data leaves the client. Name two ways its updates can still expose information.
4. Which threat does DP-SGD limit, and which does secure aggregation limit?
5. Why does a DP test check clipping and noise behavior, and not only final accuracy?

??? success "Answers"
    1. The average of the local updates can land in a region that is poor for many clients. This is client drift.
    2. SCAFFOLD. Its control variates estimate and subtract the drift direction, which corrects bias that FedProx only damps.
    3. Membership inference and gradient inversion.
    4. DP-SGD bounds what the model can leak. Secure aggregation limits what the aggregation server observes of each client's update during training.
    5. A clipping bug or a miscalibrated noise multiplier can invalidate the intended privacy bound, so the test must check those steps directly.

## References

1. McMahan et al. [Communication-Efficient Learning of Deep Networks from Decentralized Data](https://proceedings.mlr.press/v54/mcmahan17a.html). AISTATS, 2017.
2. Li et al. [Federated Optimization in Heterogeneous Networks](https://proceedings.mlsys.org/paper_files/paper/2020/hash/1f5fe83998a09396ebe6477d9475ba0c-Abstract.html). MLSys, 2020.
3. Karimireddy et al. [SCAFFOLD: Stochastic Controlled Averaging for Federated Learning](https://proceedings.mlr.press/v119/karimireddy20a.html). ICML, 2020.
4. Abadi et al. [Deep Learning with Differential Privacy](https://dl.acm.org/doi/10.1145/2976749.2978318). ACM CCS, 2016.
5. Bonawitz et al. [Practical Secure Aggregation for Privacy-Preserving Machine Learning](https://research.google/pubs/practical-secure-aggregation-for-privacy-preserving-machine-learning/). ACM CCS, 2017.
6. [Federated Learning Lab](https://github.com/waynehacking8/federated-learning-lab), GitHub repository. Implementations, tests, and measured negative results discussed here.
