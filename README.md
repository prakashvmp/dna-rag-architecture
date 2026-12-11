# DNA-RAG: Isomorphic Causal Signal Indexing for Cross-Domain Retrieval and Antipattern Grounding

**Author:** Prakash Palanisamy  
**DOI Citation:** [https://doi.org/10.5281/zenodo.25082397](https://doi.org/10.5281/zenodo.25082397)  
**White Paper:** [dna_rag_white_paper.pdf](./dna_rag_white_paper.pdf)

## Overview
Standard and Cyclic RAG architectures retrieve context based on semantic or lexical similarity, binding retrieval to surface-level domain vocabulary and introducing confirmation bias. 

**DNA-RAG** introduces a dual-layer pattern index above standard vector stores:
1. **Domain-Stripped Signal Extraction ($E$):** Converts unstructured events into canonical, entity-agnostic signal primitives (e.g., `UPSTREAM_SCARCITY`, `PARADIGM_INFLECTION`, `SOCIETAL_DISRUPTION`).
2. **Bi-Directional DNA Records ($D$):** Maps each signal signature to both **Supporting Precedents ($P^+$)** and **Historical Antipatterns ($P^-$)**, enabling deterministic cross-domain analogy retrieval and counter-factual risk grounding in a single lookup.

## Controlled Cross-Domain Benchmark Results ($N=36$)

| Retrieval Architecture | Cross-Domain Recall ($R_{\text{struct}}$) | Antipattern Recall (ASR) | Joint Retrieval ($P^+ \land P^-$) | Retrieval Hops |
| :--- | :---: | :---: | :---: | :---: |
| **Standard RAG (Top-4)** | 0.0% | 41.7% | 0.0% | 1 |
| **Cyclic / Iterative RAG (2-Hop Top-4)** | 25.0% | 41.7% | 16.7% | 2 |
| **DNA-RAG (Top-2 Signal Signatures)** | **100.0%** | **100.0%** | **100.0%** | **1** |

## Quickstart
```bash
pip install numpy scikit-learn
python dna_rag_benchmark_2.py
