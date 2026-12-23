> <p style = "font-size: 18px; text-align: left;">Below is a dependency-tree showing how the datasets are prepared by using Python code.</p>
```mermaid
flowchart LR
    %% 1. (Dataset Pipeline)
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
```

---

> <p style = "font-size: 18px; text-align: left;">Below is a dependency-tree showing where the model initializations are passed to, and which direction the sub-components go during forward-pass.</p>
```mermaid
flowchart LR
    %% (2. Core Architecture)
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
```

---

> <p style = "font-size: 18px; text-align: left;">Below is a dependency-tree showing the randomly extracted batches are passed to the training function, and processed/calculated by Adaptive Moment Estimation, Euclidean Normalization, and Cosine Annealing. The rest of the components calculate the loss-scores and gradients for model improvement.</p>
```mermaid
flowchart LR
    %% (3. Training Loop)
    subgraph Training_Loop [3. Training Engine]
        direction TB
        BS[Random-Batch-Selector<br/>from-SSD] --> TP[Training-Phase]
        TP --> CEL[Cross-Entropy-Loss &<br/>Gradient-Accumulation]
        TP --> LR[Cosine-Annealing<br/>LR-Scheduler]
        TP --> GC[Euclidean-Gradient<br/>Norm-Clipping]
        TP --> ADAM[Custom-Adam-Optimizer<br/>Weight-Updates]
        TP --> LST[Training-Loss<br/>Score-Tracker]
    end
```

---

> <p style = "font-size: 18px; text-align: left;">Below is a dependency-tree showing how the auto-regressive-generation function is separated into three sections: the model receives the user's tokenized sentence before going through the complex matrix-multiplication function to calculate the next-tokens. The probability varies base on the value of temperature and the custom repeat-penalty. The number of top-tokens are restricted to a certain value so the model outputs near-common words to answer user's question without generating jargons or unclear words. The model may seem to hallucinate when picking extremely rare words, outputting gibberish.</p>
```mermaid
flowchart LR
    %% (4. Inference & UI)
    subgraph Inference_UI [4. Generation & Terminal UI]
        direction TB
        ARG[Auto-regressive<br/>Generation] --> RP[Recent-Tokens<br/>Repetition-Penalty]
        ARG --> TS[Temperature-Scaling<br/>& Softmax]
        TS --> TPS[Top-K-Token<br/>Probability-Selector]
        ARG --> MAIN[Main-Execution &<br/>Live-Streaming-Chat-OPTIONAL]
    end
```

---

> <p style = "font-size: 18px; text-align: left;">Below is a simplified, complete dependency-tree of how the entire model engine work. <br><br><strong>Note: You can interact with the small gadgets on the top-right corner - if available.</strong></p>
```mermaid
flowchart LR
    %% (Color Definitions (High contrast for Dark & Light mode))
    classDef data fill:#1e3a5f,stroke:#4ea8de,stroke-width:2px,color:#ffffff
    classDef init fill:#3c2a4d,stroke:#b56576,stroke-width:2px,color:#ffffff
    classDef math fill:#1b4332,stroke:#52b788,stroke-width:2px,color:#ffffff
    classDef train fill:#5c3a21,stroke:#f4a261,stroke-width:2px,color:#ffffff
    classDef infer fill:#4a1c40,stroke:#e56b6f,stroke-width:2px,color:#ffffff

    %% (1. Dataset Pipeline)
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

    %% (2. Core Architecture)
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

    %% (3. Training Loop)
    subgraph Training_Loop [3. Training Engine]
        direction TB
        BS[Random-Batch-Selector<br/>from-SSD] --> TP[Training-Phase]
        TP --> CEL[Cross-Entropy-Loss &<br/>Gradient-Accumulation]
        TP --> LR[Cosine-Annealing<br/>LR-Scheduler]
        TP --> GC[Euclidean-Gradient<br/>Norm-Clipping]
        TP --> ADAM[Custom-Adam-Optimizer<br/>Weight-Updates]
        TP --> LST[Training-Loss<br/>Score-Tracker]
    end

    %% (4. Inference & UI)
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

*[End of file]*