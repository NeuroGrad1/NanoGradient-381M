<p style="font-family: monospace; font-size: 35px;">NanoGradient 1.0 - Early-Stage Development</p>

| Field(s) | Value(s) |
|---|---|
| Text-language model name | NanoGradient |
| Checkpoint filename or immutable identifier | 'nanogradient_381m_on.pt' |
| Checkpoint hash |  |
| Parameter count | 381M |
| Context window | 512 tokens |
| Tokens per episode (Training) | 16,384 |
| Tokenizer name and version | tiktoken (OpenAI) |
| Vocabulary size | 50,257 |
| Number of layers | 12 |
| Hidden size | 1,536 |
| Attention heads | 24 |
| Training-token count at this checkpoint | 2.2 billions (B) |
| Training data summary | **Primary Contributions**: *HuggingFaceFW/fineweb-edu* & *codeparrot/codeparrot-clean* |
| Framework and version | PyTorch 2.5.1 |
| Hardware | CUDA |
| Precision | float-32 bits |
| Evaluation date | 28th November, 2026 |

| Caveat(s) | Clarification(s) |
| --- | --- |
| System Prompt Training | NanoGradient has not yet been trained on system prompts to follow a user's instructions; it has only learned multi-turn conversations between user and assistant. |
| Knowledge Limitation | NanoGradient is currently considered a lightweight model with a short range of knowledge. It is **NOT** intended for life advice or any medical suggestions. 
| Ethics & Legality | NanoGradient is **NOT** utilized to generate any harmful contents or sensitive personal information for the user.
| Context-Window Memory | NanoGradient cannot remember past conversations once exceeding 512 tokens. |
| Sophisticated Reasoning Skill | At this early stage, for **complex tasks** (e.g., coding a complete website, solving differentiation/integration/complex numbers, or etc), NanoGradient is not ideal base on its number of neural layers. |
| Real-Time Data Access | NanoGradient is incapable of fetching real-time data or sources from the internet, at the early stage. |
| Language Comprehension | NanoGradient, in present, can only understand English, asking or sending messages in different languages would potentially lead to hallucinations. |

### Note: This model will not be compared to OpenAI's GPT-2 Medium because of unidentical amount of parameters, heads, and transformer layers.

> **MODEL'S ARCHITECTURE PREVIEW**. Navigate to '*architecture/simplified-architecture-dependency-tree*' for each section's break-down. **Interact with the tools on the top-right corner - if available.**

```mermaid
flowchart LR
    %% --- Color Definitions (High contrast for Dark & Light mode) ---
    classDef data fill:#1e3a5f,stroke:#4ea8de,stroke-width:2px,color:#ffffff
    classDef init fill:#3c2a4d,stroke:#b56576,stroke-width:2px,color:#ffffff
    classDef math fill:#1b4332,stroke:#52b788,stroke-width:2px,color:#ffffff
    classDef train fill:#5c3a21,stroke:#f4a261,stroke-width:2px,color:#ffffff
    classDef infer fill:#4a1c40,stroke:#e56b6f,stroke-width:2px,color:#ffffff

    %% --- 1. Dataset Pipeline ---
    subgraph Data_Pipeline [1. Dataset Preparation]
        direction TB
        FHD[Fetch-Datasets] --> OPH[Open-Sourced-from<br/>HuggingFace]
        FHD --> CDSI[Custom-Dataset-for<br/>Self-Introduction]
        OPH --> IT[Independent-Loop<br/>Tokenization]
        CDSI --> IT
        IT --> CL[Two-Tokenization<br/>Approaches]
        CL --> TI["Convert-Text-to-Integers<br/>Directly-Using-'.tobytes'<br/>or-Tiktoken-GPT2"]
        CL --> TI2["Convert-Text-to-Integers<br/>After-Storing-to<br/>'Conversation-1D-List'"]
        TI2 --> MemMap[Generating/Appending<br/>to-File-Using-Memory-Map]
        MemMap --> FT[File-with-Tokens]
        TI --> FT
    end

    %% --- 2. Core Architecture ---
    subgraph Model_Core [2. Core Model & Forward Pass]
        direction TB
        MWI[Model-Weights<br/>Initialization] --> ML[Model-Parameters<br/>Loader]
        MWI --> MS[Model-Parameters<br/>Saver]
        MWI --> MM[Complex-Matrix<br/>Multiplications]

        MM --> PE[Sinusoidal<br/>Positional-Encoding]
        MM --> LN[Layer<br/>Normalization]
        MM --> MHA[Multi-Head-Causal<br/>Self-Attention]
        MM --> FFN[Feed-Forward-Network<br/>Expansion-&-Compression]
        MM --> VOC[Vocabulary-Logits<br/>Projection]
    end

    %% --- 3. Training Loop ---
    subgraph Training_Loop [3. Training Engine]
        direction TB
        BS[Random-Batch-Selector<br/>from-SSD] --> TP[Training-Phase]
        TP --> CEL[Cross-Entropy-Loss &<br/>Gradient-Accumulation]
        TP --> LR[Cosine-Annealing<br/>LR-Scheduler]
        TP --> GC[Euclidean-Gradient<br/>Norm-Clipping]
        TP --> ADAM[Custom-Adam-Optimizer<br/>Weight-Updates]
        TP --> LST[Training-Loss<br/>Score-Tracker]
    end

    %% --- 4. Inference & UI ---
    subgraph Inference_UI [4. Generation & Terminal UI]
        direction TB
        ARG[Auto-regressive<br/>Generation] --> RP[Recent-Tokens<br/>Repetition-Penalty]
        ARG --> TS[Temperature-Scaling<br/>& Softmax]
        TS --> TPS[Top-K-Token<br/>Probability-Selector]
        ARG --> MAIN[Main-Execution &<br/>Live-Streaming-Chat-OPTIONAL]
    end

    %% --- Cross-Section Connections ---
    FT --> BS
    MWI --> TP
    MM --> TP
    TP --> MS
    MWI --> ARG
    MM --> ARG
    ML --> MAIN
    TP --> MAIN

    %% --- Apply Colors ---
    class FHD,OPH,CDSI,IT,CL,TI,TI2,MemMap,FT data
    class MWI,ML,MS init
    class MM,PE,LN,MHA,FFN,VOC math
    class BS,TP,CEL,LR,GC,ADAM,LST train
    class ARG,RP,TS,TPS,MAIN infer
```

| Content(s) | Info |
| --- | --- |
| Data-Flow | Navigate to '*architecture/data-flow*' (file) |
| Parameterization | Navigate to '*architecture/parameterization*' (file) |
| Model Architectures | Navigate to 'architecture' (folder) |
| Libaries | Navigate to '*libraries*' (folder) |
| Model Response Performance | Navigate to '*results*' (folder) |
| Model Training Details | Navigate to '*training*' (folder) |
| Dataset Credits | Navigate to '*datasets*' (folder) |
| Model Evaluations | Navigate to '*evaluation*' (folder) |
| Governance | Navigate to '*governance*' |
| Model Reasoning Clarification | Navigate to '*reasoning* (folder)' |
| Model Release Log | Navigate to '*release*' (folder) |
| Model Reproducibility | Navigate to '*reproducibility*' |
| Model Research/Decisions | Navigate to '*research*' |

> What problem does DeepGradient solve, and for whom?

> What does DeepGradient currently do?

> What does DeepGradient not do?

> What is the current model version, parameter count, context window, and training status?

> Where should a reader begin?

