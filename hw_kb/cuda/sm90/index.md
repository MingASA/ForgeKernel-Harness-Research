# Hopper CUDA architecture starting point

The pinned upstream ForgeKernel checkout has a Hopper CuTe DSL knowledge base
and a Blackwell CUDA knowledge base. This CUDA Hopper index starts without
certified recipes. Use the CUDA headers and SM90a PTX definitions, and use
ForgeKernel hardware probes to certify any new CUDA C++ recipes in this run.
The same-architecture mechanism notes live in `../../cutedsl/sm90/index.md`;
their CuTe DSL spellings and timings are architecture hints, not CUDA evidence.
