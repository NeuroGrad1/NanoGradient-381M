**(Note: I have used PyTorch's 'randn()' to include both positives and negatives for gradient stability, preventing exploding gradient, like 'rand').**

---

> How many parameters does each component contain?

> **AI Embedding layer**: The model's embedding layer has 77,194,752 parameters/weights. The number of rows is followed by the maximum amount of tokens that Tiktoken's GPT-2 model has, which is 50,257 unique tokens (from 0 to 50,256). I choose GPT-2's token scale due to hardware constraints, such as computer memory (RAM - 63.7 GB) and VRAM (24.0 GB), using this engine allows the text-language model to process a large portion of foundamental vocabularies. It is also worth to note that even when the complicated words are not incorporated in GPT-2, the developers' pre-written Rust code still tokenize unfamiliar vocabularies by distributing a word into multiple pieces/chunks it recognizes. For example, "uncharacteristically", GPT-2 breaks the word into three parts and return them as a 1-dimensional list: ["un", "character", "istically"] with its 256 individual bytes tokens as a fallback. This single word builds up the context window of the utility, which has a maximum amount of 1,024 tokens. So, choosing GPT-2 for my model is a feasible range while considering the limitation of the hardware. For the columns/features, it sets as 1,536. I am trying to follow GPT-2-Medium's feature count, 1,024 (512 * 2), but I want the model to improve the number of contexts by adding another 512 tokens. This resulting my model's total parameter count exceeds GPT-2 Medium's (1,536 > 1,024). Thus, the number of parameters for the embedding layer is 77,194,752.

> **Vocabulary Weights**: First, in deep learning, we need to match two matrices's inner dimensions - the number of **columns** on the first matrix MUST match the number of **rows** on the second matrix - this is a very foundamental linear algebra concept. Otherwise, PyTorch returns 'RuntimeError', meaning mat1 and mat2 shapes do not match during multiplications. By taking that knowledge, in my code, the calculated normalized matrix  - referring to layer normalization - has the same features count as the rows from the vocabulary weights, which is mathematically possible to produce the final unnormalized-logits result. For the specific dimensions, the number of rows is 1,536 and the amount of features is 50,257. Why 50,257 again? Because unnormalized-logits compares raw probabilities (before softmax) from row to column. In other words, let's say for the first token, it looks at the probabilities on its own row for the next likely word. The result does not compare to features anymore after this matrix multiplication. Ultimately, the total number of parameters for Vocabulary Weights is 77,194,752 (1,536 * 50,257). 

> **Query Parameters**: The query's matrix dimension is defined as 1,536 times 1,536, where the number of rows is 1,536 to follow three times (512 * 3) the context window that GPT-2 Medium has (explained in AI Embedding Layer), and the columns is 1,536 as well, representing the number of features. So, the total parameter for Query is 2,359,296 (1,536 * 1,536). 

> **Key Parameters**: Key has a dimension of 1,536 times 1,536. When Query multiplies Key during matrix multiplication, Query searches for the information that each word needs from Key. Because their inner dimensions must be identical during this computation, it produces a resulting shape of [1,536, 1,536] for the next calculation. So, the total number of parameters is 2,359,296 (1,536 * 1,536). 

> **Value Parameters**: The Value matrix has the identical dimension as Query and Key's because after calculating the attention score from Q-to-K, they produce a new matrix that compares words-to-words after the transpose on Key. Later, Value does another matrix multiplication on the calculated attention score to turn to words-to-features. Because both matrices's inner dimensions match, there is no need to use another transpose. Thus, Value has a total of 2,359,296 parameters (1,536, 1,536).

> **Feature Expansion**: Feature expansion is used to extend every word's context. Its number of rows is 1,536 to ensure the matrix multiplication does not produce 'RuntimeError', and the number for the columns is 3,072, which is two times of 1,536. So, the total parameter count is 4,718,592 (1,536 * 3,072).

> **Feature Compression**: Again, feature decompression's rows need to match the expansion's rows following linear algebra rule, while the columns is compressed back to 1,536 - this happens after the model has calculated more deep contextual meanings in those 3,072 features. However, before compression occurs, the model goes through ReLU (Rectified Linear Units) where the code changes negatives to 0.0 (no semantic/contextual meaning) while preserving positives as they are. The purpose is to determine how related is each feature. Thus, the total number of parameters is 4,718,592 (3,072 * 1,536). 

> **Output Weights**: Output weights has a dimension of 1,536 times 1,536. This matrix is used to mix and calculate multiple heads' contextual findings - simply reconnecting them by using the reshape method does not interconnect each other. The rows must be identical to the "heads-reconnection" matrix, while the number of features stays as 1,536 in the final output. Therefore, the total amount of parameters for Output Weights is 2,359,296 (1,536 * 1,536). 

> **Gamma & Beta (In Attention, FFN & Final-Normalization)**: Each neural layer requires their own specific value in Gamma & Beta, meaning they cannot share or utilize the same 1D value. This prevents cross-contamination where every change from different layer affect the entire model's calculation during backpropgation. So, each modification respects to their own layer. G&B are used during pre-LN (layer normalization) to stabilize the weights to prevent constant growing. So, Gamma is set to 1,536 of ones and Beta is 1,536 of zeros. 

| Component(s)/Code Variable(s) | (Vector Shape/Matrix) | Total Parameters |
| :--- | :---: | ---: |
| Model Embedding Layer (*self.complete_ai_embedding_layer*) | *50,257 ⋅ 1,536* | 77,194,752 |
| Vocabulary Weights (*self.DG_vocabulary_weights*) | *1,536 * 50,257* | 77,194,752 |
| Raw Query Weights (*self.DG_raw_query_weights*) | *1,536 ⋅ 1,536* | 2,359,296 |
| Raw Key Weights (*self.DG_raw_key_weights*) | *1,536 ⋅ 1,536* | 2,359,296 |
| Raw Value Weights (*self.DG_raw_value_weights*) | *1,536 ⋅ 1,536* | 2,359,296 |
| Feature Expansion (*self.raw_feature_expansion_grid*) | *1,536 ⋅ 3,072* | 4,718,592 |
| Feature Compression/Contraction (*self.raw_feature_compression_grid*) | *3,072 ⋅ 1,536* | 4,718,592 |
| Output Weights (*self.DG_raw_output_weights*) | *1,536 ⋅ 1,536* | 2,359,296 |
| Gamma: Attention (*self.attention_gamma_values*) | *1,536* | 1,536 |
| Beta: Attention (*self.attention_beta_values*) | *1,536* | 1,536 |
| Gamma: FFN (*self.ffn_gamma_values*) | *1,536* | 1,536 |
| Beta: FFN (*self.ffn_beta_values*) | *1,536* | 1,536 |
| Gamma: Final-Normalization (*self.normalization_gamma_values*) | *1,536* | 1,536 |
| Beta: Final-Normalization (*self.normalization_beta_values*) | *1,536* | 1,536 |
| MODEL'S TOTAL PARAMETERS (*P(total)*) | *226,566,144 (12 layers) + 154,392,576 (outer layer)* | 380,958,720 (*381M (3sf)*) |

---

> What dimensions, layer counts, attention heads, and vocabulary size are used?

| Component(s) | Count |
| :--- | ---: |
| Vocabulary Size (*V*) | 50,257 tokens |
| Embedding / Hidden Dimension (*d(model)*) | 1,536 |
| Feed-Forward Dimension (*d(ffn)*) | 3,072 |
| Layer Count (*L*) | 12 decoder layers |
| Attention Heads (*h*) | 24 heads per neural layer |

---

> How does the parameter total reach the reported model size?

I used **GPT-2 Medium** as the reference model, which has approximately 355-million parameters. However, I want to slightly extend the number of parameters to around 380 millions so it is above the Medium model. That is ~6.2% towards GPT-2 Large (774M) from 355M, so I increase the number of features from 1,024 to 1,536 on the model's embedding layer, which is 1.5 times greater than 1,024. Because this change in features must be consistent to other components, resulting the total parameter count to 381M - close enough to 380. 

*[End of file]*