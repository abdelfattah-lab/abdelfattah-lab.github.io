---
title: 'AutoCache: Agentic Search for LLM Prefix Cache Compression'
authors:
  - key: chichih
  - key: chienyu
  - key: yahya
  - key: ziang
  - key: zihaolin
  - key: xilai
  - key: xuan
  - key: kaichiang
  - key: carolejean
  - key: yangsong
  - key: qifan
  - key: ziheng
  - key: mohamed
venue: preprint
year: 2026
date: 2026-12-02
teaser: ''
tags:
  - llm
  - dnn compression
  - automl
materials:
  - name: PDF
    url: https://arxiv.org/pdf/2612.03651
    type: file-pdf
preprint:
    server: arxiv
    id: 2612.03651
---
We present AutoCache, an agent-driven framework that automatically discovers compression and reconstruction programs for prefix caches. Given a model, dataset, and accuracy target, AutoCache searches a large combinatorial space of compression techniques to compose cache-compression recipes, refine existing methods, and discover new data- and architecture-specific compressors. An abstraction that decouples compression design from the serving system lets the search extend beyond KV caches to the recurrent states of hybrid models. Across four hybrid models and long-context benchmarks, AutoCache finds compressors adapted to each architecture and workload; by exploiting a previously unexploited low-rank structure in recurrent states, it achieves 222.6x compression of the total cache memory footprint.
