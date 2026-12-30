# External arrival sequences and attribution

Microsoft Azure Public Dataset, Azure LLM inference trace 2023. Data obtained through the GitHub connector. The original CSVs are retained, including their line endings. We renamed the files locally. No prompt content is present. The data and accompanying license are attributed to Microsoft. Neither Microsoft nor the authors endorse this study.

* [Dataset documentation](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md)
* [Original conversation file](https://github.com/Azure/AzurePublicDataset/blob/master/data/AzureLLMInferenceTrace_conv.csv), Git blob 5b9219f2caf93bbbf95ec29894e206115658e235. Local conv.csv has 19366 rows plus its header.
* [Original coding file](https://github.com/Azure/AzurePublicDataset/blob/master/data/AzureLLMInferenceTrace_code.csv), Git blob 62bd8109d0f2b1bc48206d397ecca48d8de03aab. Local code.csv has 8819 rows plus its header.
* [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/), [upstream terms](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE) and [license text](LICENSE).
* Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, Ricardo Bianchini. [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/). ISCA, 2024.

## Modifications at evaluation time

These traces are isolated stress tests. Keep all interarrival gaps relative to the first event. Convert the timestamp to microseconds and do not sort simultaneous requests differently. Use each file as one continuous arrival stream including all quiet intervals. Quantize context lengths to the nearest member of 256, 512, 1024, breaking ties down. Report how often context lengths are outside this span. The original number of generated tokens is not simulated. Each job emits 128 tokens under the original course model. Assign synthetic user groups by an independent uniform draw, repeated for several fixed group seeds. No result from these traces may affect the choice of programs. This is a workload-driven simulation. It does not measure Azure performance, hardware savings, user satisfaction or actual group membership.
