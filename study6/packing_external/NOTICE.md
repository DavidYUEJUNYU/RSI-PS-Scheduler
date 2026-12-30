# External evaluation data only

The OR3 and Weibull 5k integer sequences are from the [Google DeepMind FunSearch example notebook](https://github.com/google-deepmind/funsearch/blob/main/bin_packing/bin_packing.ipynb). Upstream git blob ca20ad3bebe330b88c8120a143c53e36876d5fe3. Copyright 2023 DeepMind Technologies Limited. The notebook credits [OR-Library](http://people.brunel.ac.uk/~mastjjb/jeb/orlib/binpackinfo.html) for OR3. The non-software material is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We converted the two dictionaries into CSV, retained capacities and arrival order, and shortened the Weibull dataset name. There is no endorsement. The upstream notebook credits are reproduced below.

```
- Copyright 2023 DeepMind Technologies Limited
- All software is licensed under the Apache License, Version 2.0 (Apache 2.0); you may not use this file except in compliance with the Apache 2.0 license. You may obtain a copy of the Apache 2.0 license at: https://www.apache.org/licenses/LICENSE-2.0
- All other materials are licensed under the Creative Commons Attribution 4.0 International License (CC-BY).  You may obtain a copy of the CC-BY license at: https://creativecommons.org/licenses/by/4.0/legalcode
- Unless required by applicable law or agreed to in writing, all software and materials distributed here under the Apache 2.0 or CC-BY licenses are distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the licenses for the specific language governing permissions and limitations under those licenses.
- This is not an official Google product
```

The evaluation uses independently implemented priority and feasibility calculations. The original notebook's two published bin priority rules are included solely as attribution-labelled comparators with their respective suites. See [Apache-2.0](LICENSE-Apache.txt) for the upstream software licence. Do not use these streams to train or choose a program.
