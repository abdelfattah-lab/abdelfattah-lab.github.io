---
title: 'HBQ: Hierarchical Scaling Block Quantization with Hardware-Efficiency-Aware Design for Accurate LLM Inference'
authors:
  - key: chunting
  - key: dongmin
  - key: hangyeol
  - key: jake
  - key: arnab
  - key: amit
  - key: mark
  - key: mohamed
  - key: jaesun
venue: microconf
year: 2026
date: 2026-10-01
teaser: ''
tags:
  - llm
  - quantization
  - hardware
materials:
  - name: PDF
    url: https://arxiv.org/pdf/2609.00450
    type: file-pdf
  - name: Code
    url: https://github.com/SeoLabCornell/HBQ
    type: code
preprint:
    server: arxiv
    id: 2609.00450
---
Block quantization makes LLM inference efficient by quantizing both weights and activations, but its design space remains underexplored. HBQ pairs large quantization blocks, which are cheap in hardware, with low-overhead hierarchical significand scaling that recovers the accuracy normally lost with large blocks, across weights, activations, and the KV cache. Implemented in a 28nm ASIC accelerator, HBQ has lower area and energy cost than NVFP4 and prior block-quantization formats, and a partial-sum technique further reduces external memory access energy.
