Lab Sheet 03: Developing a Tiny Transformer Language Model

1. Laboratory Session

- Laboratory Number: Lab 03
- Title: Developing a Tiny Transformer Language Model
- Topic: Transformer Architecture, Self-Attention and Text Generation
- Programming Language: Python
- Libraries: PyTorch, Hugging Face Datasets, NumPy and Matplotlib
- Dataset: TinyStories

2. Objective

The objective of this practical is to understand the fundamental concepts of Transformer-based language models and gain hands-on experience in building a small Transformer model using PyTorch. The practical focuses on loading and preprocessing a text dataset, creating character-level vocabulary and numerical representations, preparing training sequences, implementing self-attention and multi-head attention mechanisms, training the Transformer model, evaluating its performance, and generating new stories based on a given text prompt.

3. Tasks and Implementation

The following tasks were completed during this practical.

Task 1: Load the Dataset

The TinyStories dataset was loaded using the Hugging Face Datasets library.

Dataset: [TinyStories - Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories)

The dataset contains short stories that can be used to train language models for text generation.

The dataset was loaded using:

from datasets import load_dataset

dataset = load_dataset("roneneldan/TinyStories")

print(dataset)

The dataset contains:

- Training samples: 2,119,719
- Validation samples: 21,990

Several stories were displayed and examined to understand the dataset structure and text characteristics.

Task 2: Preprocess the Text

A small subset of the dataset was selected to make model training more manageable.

- 5,000 stories were selected from the training dataset.
- 500 stories were selected from the validation dataset.

The selected training stories were combined into a single text sequence.

train_stories = dataset["train"].select(range(5000))

valid_stories = dataset["validation"].select(range(500))

text = "\n".join(train_stories["text"])

The combined text was examined by calculating its character and word counts.

Task 3: Create Character-Level Vocabulary

A character-level vocabulary was created by identifying all unique characters in the combined text.

chars = sorted(list(set(text)))

vocab_size = len(chars)

print("Vocabulary size:", vocab_size)

The vocabulary contained 90 unique characters.

Two mappings were created:

- stoi: Converts characters into numerical indices.
- itos: Converts numerical indices back into characters.

Encoding and decoding functions were implemented to convert text into numerical representations and reconstruct the original text.


stoi = {ch: i for i, ch in enumerate(chars)}

itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s if c in stoi]

decode = lambda l: ''.join([itos[i] for i in l])

Task 4: Prepare Training Data

The combined text was converted into a PyTorch tensor.

data = torch.tensor(encode(text), dtype=torch.long)

The data was divided into training and validation portions.

- Training data: 90%
- Validation data: 10%

The input and target sequences were prepared using a block size of 128 and a batch size of 32.

The target sequence was created by shifting the input sequence one character forward. This allows the model to learn next-character prediction.

Task 5: Build the Transformer Architecture

The Transformer architecture was implemented using PyTorch.

The following components were developed:

1. Attention Head

Implemented self-attention using query, key and value transformations. A lower triangular mask was applied to prevent the model from accessing future characters.

2. Multi-Head Self-Attention

Multiple attention heads were combined to allow the model to learn different relationships between characters.

3. Feed-Forward Network

A neural network with linear layers and ReLU activation was implemented to process the attention outputs.

4. Transformer Block

The attention mechanism and feed-forward network were combined using residual connections and layer normalization.

5. Tiny Transformer Model

The complete model was created by combining token embeddings, positional embeddings, Transformer blocks and a final linear output layer.

Task 6: Initialize the Transformer Model

The model was initialized using the selected configuration.

| Configuration                |            Value |
| ---------------------------- | ---------------: |
| Embedding dimension          |              128 |
| Number of attention heads    |                4 |
| Number of Transformer layers |                2 |
| Block size                   |              128 |
| Batch size                   |               32 |
| Dropout                      |              0.1 |
| Learning rate                |            0.001 |
| Optimizer                    |            AdamW |
| Loss function                | CrossEntropyLoss |

The model was executed using the available CUDA device.

The total number of model parameters was calculated.

Total parameters: 435,546

Task 7: Train the Transformer Model

A training loop was implemented to train the Transformer model.

The training process included:

- Generating input and target batches.
- Forward propagation.
- Calculating the loss.
- Clearing previous gradients.
- Backpropagation.
- Updating model parameters using the AdamW optimizer.

Training and validation losses were estimated at regular intervals.

The recorded training logs covered 3,000 iterations, from step 0 to step 2900, with an evaluation interval of 100.

Task 8: Monitor Training Performance

Training and validation losses were stored and visualized using Matplotlib.

A loss curve was generated to observe how the model's performance changed during training.

The graph was used to examine the reduction in training and validation losses over the training iterations.

Task 9: Evaluate the Model

The model was evaluated using validation loss and perplexity.

Perplexity was calculated by taking the exponential of the validation loss.

validation_loss = losses["val"]

perplexity = np.exp(validation_loss)

print("Validation Loss:", validation_loss)
print("Perplexity:", perplexity)


The recorded evaluation output was:

- Validation Loss: 1.4939
- Perplexity: 4.4546

Task 10: Generate Stories

A text generation function was implemented to generate new characters based on an initial text prompt.

The model predicts the next character using the previously generated sequence.

The prompt used for story generation was:

Once upon a time

The model was configured to generate 300 additional characters.

The generated text was decoded into readable text and displayed as the output.

Task 11: Save the Trained Model

The trained model parameters and configuration details were saved in a PyTorch checkpoint file.

checkpoint = {
    "model_state_dict": model.state_dict(),
    "vocab_size": vocab_size,
    "n_embd": n_embd,
    "n_head": n_head,
    "n_layer": n_layer,
    "block_size": block_size,
    "chars": chars
}

torch.save(checkpoint, "tiny_transformer.pth")


The trained model was successfully saved as tiny_transformer.pth and downloaded from Google Colab.

4. Results and Evidence

Dataset and Model Results

| Item                        |    Result |
| --------------------------- | --------: |
| Training dataset samples    | 2,119,719 |
| Validation dataset samples  |    21,990 |
| Selected training stories   |     5,000 |
| Selected validation stories |       500 |
| Vocabulary size             |        90 |
| Training data characters    | 3,763,565 |
| Validation data characters  |   418,174 |
| Total model parameters      |   435,546 |
| Input batch shape           | (32, 128) |
| Target batch shape          | (32, 128) |

Training Results

The recorded training logs showed a reduction in both training and validation losses.

| Training Step | Training Loss | Validation Loss |
| ------------- | ------------: | --------------: |
| 0             |        1.4694 |          1.5039 |
| 500           |        1.3433 |          1.3566 |
| 1000          |        1.2776 |          1.2821 |
| 1500          |        1.2185 |          1.2373 |
| 2000          |        1.1776 |          1.2005 |
| 2500          |        1.1587 |          1.1950 |
| 2900          |        1.1477 |          1.1723 |

Recorded evaluation output:

- Validation Loss: 1.4939
- Perplexity: 4.4546


Story Generation Result

The model generated text using the prompt "Once upon a time".

The generated output contained some recognizable words and sentence-like structures. However, the story was not completely coherent, indicating that the model still had limitations in generating meaningful text.

Model Saving Result

The model checkpoint was successfully saved as:

'tiny_transformer.pth'


5. Observations

This practical demonstrated how a small Transformer language model can be developed using PyTorch. Character-level encoding converted text into numerical representations that could be processed by the model.

The implementation of self-attention and multi-head attention helped demonstrate how Transformer models learn relationships between characters in a sequence. The training logs showed a gradual reduction in training and validation losses, indicating that the model was learning from the selected dataset.

The generated story contained some recognizable words but was not fully meaningful or grammatically consistent. This showed that the model had limitations in generating coherent text with the selected training data and model configuration.

The practical also demonstrated the importance of selecting suitable model parameters, monitoring training performance and evaluating the model before using it for text generation.

6. Learning Outcomes

Through this practical, I gained knowledge and practical experience in:

- Understanding the basic concepts of Transformer-based language models.
- Loading and exploring text datasets using the Hugging Face Datasets library.
- Preprocessing text and creating character-level vocabularies.
- Converting text into numerical representations using encoding and decoding techniques.
- Preparing input and target sequences for language model training.
- Understanding and implementing self-attention and multi-head self-attention.
- Building feed-forward networks and Transformer blocks using PyTorch.
- Understanding token embeddings and positional embeddings.
- Training a Transformer model using backpropagation and the AdamW optimizer.
- Monitoring training and validation losses using Matplotlib.
- Evaluating language models using validation loss and perplexity.
- Generating text using a trained language model.
- Saving trained model parameters and configuration details using PyTorch.


