> <p style="font-family: monospace; font-weight: bold;">How does text move from tokenization to model output?</p>

***(Note: Each section's explanation has been covered from the start to finish).***

> **Embedding Layer**: Model's embedding layer is used for each word (after tokenization; in integer) on the batche(es) to search up their respective row for a set amount of features (e.g., 512, 1024, or etc). Every row is initially generated with random numbers containing positives and negatives, this is used to estalish the first matrix and calculate the every word's Q ("What is the property am I searching for on other words (e.g., noun, adjective, adverb, or etc)") K ("What property do I offer?"), and V ("What is my real definition; the actual meaning of the word itself"). This is relevant when we come to calculate the QK-attention-score and the general, semantic meanings. 

> **Positional Encoding (Sinusoidal)**: The purpose of Positional Encoding allows the model to understand English grammar rules by identifying which word belongs to which. P.E. uses Cosine and Sine, as part of the entire calculation, for creating a unique "wavelengths" or "timestamps" for each word so no words will be numerically identical. Cosine and Sine apply to odd and even numbers, respectively. At the early stage of the sentence, the math identifies the obvious, quick grammar match, which results the wavelength oscillating or changing the time sequences rapidly. When the match becomes too far away - 40 words, 100 words, 1 paragraph, or etc (even these are unlikely to occur) - the wavelength changes smoothly without creating chaotic numbers - a fast change in time sequence leads disrupting or ruining the comprehension of the sentence. Let's walk through an example: consider the phrase, "Human will be replaced by AI.". The word "Human" is obvious a subject, "will be" is a future passive verb phrase, and "replaced" is a past participal to create that passive tone. The model learns those words connecting together forms a grammatically correct sentence, and it is able to distinguish that **AI** would be the one that replaces humanity, not the other way around. However, if the sentence changes to "AI will be replaced by human.", the model cannot identify the difference without P.E.. In other words, because this new phrase is constructed with the same words, the model interprets with identical meaning as the previous sentence. With P.E., each word is now assigned with a unique time sequence, and the model is able to learn that those two sentences are contextually different even using the same vocabularies. 

> **Query-to-Key (Attention)**: Using the Query and Key matrices to calculate the attention score, which compares words-to-words rather than words-to-features. As mentioned above in 'Embedding Layer', the Query words have to look what the property it requires in order to find the relationship, while the Key words offer the property. The purpose of this is to ensure the model understands the sentence it generates; without Q and K (including V - even though it is not being mentioned here), the words cannot find the relationship between each other, resulting the model not speaking logically. If it outputs a phrase that perfectly makes sense, it still cannot comprehend what it is saying to the user. Additionally, Q, K, and V must be defined independently to prevent cross-contamination on their weights. Sharing one matrix for all three elements is a misconception, because if we only want to alter the Key's weights, for example, Query and Value's weights are also changed with the same modification. 

> **Casual Masking on Attention**: The purpose of casual masking to prevent the text-language model looking into the future words without learning and predicting by itself. By creating a 1D row and a 1D column by using the shape of QK-attention-score, we are able to compare if every number in the column is greater than the row. If it is, it returns True - a future token - if not, it outputs False - current or past token. We use 'qk_attention_score + (is_blocked * -1e9)' to turn the covered tokens (True - 1) to a massive negative number while keeping the revealed tokens (False - 0)as they are. Then, use the softmax equation to turn the negatives into 0.0 (the computer's graphic card rounds the huge negative numbers to 0.0 after the exponential calculation). Lastly, use every row's numbers to divide by the sum in order to calculate the final percentage or probability.

> **Attention-to-Value**: After completing Casual Masking, we need to calculate the general, contextual meanings of the specific sentence. We achieve this by using matrix multiplication with the calculated QK-attention-score and value matrix. Value matrix contains every word's real meaning, and it is utilized after computing QK-attention-score. The purpose of this step is letting the model understand the definitions in a batch by comparing words-to-features. 

> **Multi-heads Attention**: Multi-head attention becomes crucial when we want the text-language model to calculate or process multiple grammar rules or semantic meanings. Unlike a single-head, it processes one semantic meaning but the time it takes is roughly the same as processing multiple heads simultaneously. Multi-head is achieved by splitting the columns/features into a desired amount of heads (e.g., 8, 12, 24, or etc) from a batch/sentence, each of them has their own "role" that figures out the topics or grammars. It is uncertain that a specific head always responsible for calculating one thing. For example, let's say that there is a total of 3 heads calculating a sentence, "The user appears a bit disappointed.". The 1st head might identify the grammar, 2nd head figures out the emotion (in this case, it is the emotion of disappointment), and 3rd head processes the topic. Numerous modern transformers use multi-head attention because it allows the model to figure out multiple meaning at once, without utilizing single-head which is only able to figure out one meaning at a time. After this step, it is important to connect the heads together or combine their "findings" into a single matrix. Conducting through another matrix multiplication with a pre-defined output-weight matrix for a deeply analyzed result. 

> **Attention Layer-Normalization**: Calculating the query-to-key-attention score and the general semantic meaning increase every scalar's size. We apply pre-layer-normalization to minimum/decrease the scalars to a stable range around 0.0. Without LN, after computing the attention scores, exploding gradient would most likely to occur because it gradually grows from the final layer to the first few layers; after the backward-pass/backpropagation has calculated to the first layer, the resulting gradient might be NaN or Inf. Additionally, Gamma (Γ) and Beta (β) highlight which features are important to notice, an intuitive explanation is that they "save" some of the features from converting to 0.0 during FFN. Simply put, LN helps avoiding NaN (Not a Number) or Inf - these mathematical errors happen when the gradient is massive, while Residual Connection is applied after LN, to regain every word's raw identity to the current result, not just understanding the relationship between words. 

> **Feed-Forward Network**: FFN is used to expand the number of features to transfer from general, semantic meanings to more deep, complex analyses. This allows the model to understand abstract or sophisticated questions without misinterpreting user's intention. The process goes through a feature expansion, prepare it for ReLU (this will be explained below), and compress the number of features back to its original amount. FFN requires two pre-defined matrices: expansion and decompression with randomly generated float-numbers. The expansion matrix is what results more deep understanding on the sentences, and the compression matrix is to decrease the features amount back for Layer-Normalization process or logits conversion. 

> **Rectified Linear Units/Activations**: Rectified Linear Units is used to turn unrelated features to 0.0 while preserving the important features as they are. In other words, the model keeps the useful data and removes the random noises that affects the overall calculation. Additionally, without the activation process, no matter how many linear equations are stacked together, they always simplify to a simple linear equation. On the other hand, with ReLU, because the negatives are converted to 0.0 while positives stay as they are, the straight-line gets curved into a complex shape, allowing the model to study the complex knowledge from the imported batches. In the code, one of approaches is done by using PyTorch's clamp function where its parameter, 'min', is set to 0.0 to convert all the negatives to 0.0.

> **FFN Layer-Normalization**: The second pre-layer-normalization occurs at the beginning of every neural layer. Its Residual Connection is applied at the end of each layer's FFN. R.C. is also implemented because all negative features are turned to 0.0, subsequently reshaping the matrix. Adding the attention matrix back to the current result ensures previously computed attention is included, so the model does not forget the knowledge as it calculates through its layers. 

> Application of Neural Layers: 


> Final-Layer-Normalization: 


> Unnormalized-Logits Multiplication: 


> Training Phase: 


> Autoregressive Generation: 

---

> <p style="font-family: monospace; font-weight: bold;">What are the shapes and data types at each important stage?</p>

| Initialization(s) | Shape | Data Type |
|:--:|:--:|:--:|
| Model embedding layer | [50,257, 1,536] | float32 |
| Vocabulary Weights | [1,536, 50,257] | float32 | 
| Normalized Gamma & Beta | [1,536] | float32 |
| Raw Query Weights | [1,536, 1,536] | float32 |
| Raw Key Weights | [1,536, 1,536] | float32 |
| Raw Value Weights | [1,536, 1,536] | float32 |
| Feature Expansion Weights | [1,536, 3,072] | float32 |
| Feature Compression Weights | [3,072, 1,536] | float32 |
| Attention Gamma & Beta | [1,536] | float32 |
| Feed-Forward Network (FFN) Gamma & Beta | [1,536] | float32 |
| Raw Output Weights | [1,536, 1,536] | float32 |

**Note: During the complex matrix-multiplication, the data type is actually Brain Float Point (bfloat16) instead of float32, because bfloat16 has the same exponent or range as float32, and it carries twice the weights and activations per second. Moreover, using bfloat16 speeds up the overall calculation speed with GPU's Tensor Core. However, the trade-off is that it has low precision comparing to float32, so the final, unnormalized logit's data type is converted to float32 to keep the high precision.**