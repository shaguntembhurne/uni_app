# University Project — MCP-Based AI Application

## Description

A domain-restricted AI application developed as a university project, designed exclusively for interacting with the data.gov.in MCP server.

NVIDIA Nemotron handles content safety and topic control, ensuring that only MCP-related queries are forwarded to Gemma.

## Model Deployment

| Model | Port | Purpose |
|---|---|---|
| Gemma | `8890` | Main LLM |
| NVIDIA Nemotron | `8891` | Content safety and topic control |

## MCP Server — data.gov.in

Provides intelligent access to Indian government datasets through:

- Semantic search using all-MiniLM-L6-v2 and FAISS.
- Multi-query dataset discovery.
- Dataset inspection, retrieval and filtering.
- Automatic pagination up to 100,000 records.
- Multi-dataset analysis.

**Note:** Semantic search depends on a precomputed metadata registry. Newly published datasets that are not reflected in the registry can still be accessed directly using their resource IDs.
