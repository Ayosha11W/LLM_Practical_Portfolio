Laboratory Session: Fine-Tuning an LLM Using LoRA/QLoRA

Laboratory Session

Laboratory Number: 04
Title: Fine-Tuning an LLM Using LoRA/QLoRA\
Platform: Google Colab\
Application Domain: Restaurant Customer Support

1. Objective

The objective of this practical was to fine-tune a small, instruction-tuned causal language model for a specific domain using parameter-efficient fine-tuning. A
restaurant customer-support dataset was created and used to adapt the Qwen/Qwen2.5-0.5B-Instruct model using 4-bit quantization (QLoRA), LoRA adapters, and Hugging Face TRL's SFTTrainer. The original and fine-tuned models were then tested with the same questions, including questions not included in the training dataset, to observe the effect of fine-tuning.

2. Tasks and Implementation

2.1 Install the required libraries

The following libraries were installed in Google Colab:

!pip install -q -U transformers datasets peft trl accelerate bitsandbytes

The libraries were used for model loading, dataset preparation, parameter-efficient fine-tuning, supervised fine-tuning, hardware acceleration, and 4-bit quantization.

A PyArrow dependency warning was encountered because the installed cudf-cu13 package required pyarrow below version 24, while a newer version had been installed. PyArrow was adjusted using:

!pip install -q "pyarrow>=19,<24"

The notebook subsequently imported the required libraries successfully.

2.2 Check GPU availability and memory

The GPU was checked using:

import torch

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU memory: {gpu_memory:.2f} GB")


Observed hardware:- CUDA available: True 
                  - GPU: Tesla T4 
                  - GPU memory: 14.56 GB

A GPU is useful for LLM fine-tuning because it can perform many mathematical operations in parallel, reducing the time required for model training compared with CPU-only execution.

2.3 Select the language model

The selected model was:

-Model: Qwen/Qwen2.5-0.5B-Instruct
-Type: Instruction-tuned causal language model
-Model source: [Hugging Face --Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

The tokenizer was loaded using AutoTokenizer.from_pretrained().

2.4 Create the restaurant customer-support dataset

A small dataset containing 40 question-and-answer pairs was created using the Hugging Face `datasets` library. The fictional restaurant was named "Food Paradise".

The dataset covered: - Opening hours and location - Breakfast, lunch, and dinner 
                     - Menu items and prices 
                     - Vegetarian and dietary requests 
                     - Online ordering and delivery 
                     - Order cancellation and modification 
                     -Payment methods 
                     - Table reservations 
                     - Restaurant facilities 
                     - Customer complaints and support

The dataset was created as a Hugging Face Dataset:

from datasets import Dataset

dataset = Dataset.from_list(qa_data)
print("Total examples:", len(dataset))


The 40 examples were converted into the Qwen chat format using tokenizer.apply_chat_template() before training.

Note: Food Paradise and the details in this dataset are fictional and were created for this practical.

2.5 Configure LoRA/QLoRA

Since a CUDA GPU was available, the notebook loaded the model using 4-bit quantization with BitsAndBytesConfig.

The quantization configuration used: - load_in_4bit=True -bnb_4bit_quant_type="nf4" - bnb_4bit_compute_dtype=torch.float16 - bnb_4bit_use_double_quant=True

The model was prepared for k-bit training using prepare_model_for_kbit_training().

The LoRA configuration used:

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ]
)


The model reported:

-   Trainable parameters: 4,399,104
-   Total parameters: 498,431,872
-   Trainable percentage: 0.8826%

This shows that only a small proportion of the model parameters were trained through the LoRA adapters.

2.6 Fine-tune using SFTTrainer

Hugging Face TRL's SFTTrainer was used for supervised fine-tuning. The training configuration included:

  Parameter                               Value
  ----------------------------- ---------------
  Number of training epochs                   3
  Per-device batch size                       2
  Gradient accumulation steps                 4
  Learning rate                          0.0002
  Logging steps                               5
  Maximum sequence length                   256
  Save strategy                      Each epoch
  Optimizer                         adamw_torch

During the first training attempt, a precision-related error occurred:

NotImplementedError:
_amp_foreach_non_finite_check_and_unscale_cuda
not implemented for 'BFloat16'


The training configuration was revised to disable FP16 and use BF16 when
supported by the GPU:

use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

training_args = SFTConfig(
    output_dir="/content/restaurant_llm_output",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    logging_steps=5,
    save_strategy="epoch",
    save_total_limit=2,
    fp16=False,
    bf16=use_bf16,
    max_length=256,
    dataset_text_field="text",
    report_to="none",
    optim="adamw_torch"
)


The GPU check reported BF16 support as True. After updating the configuration and recreating the trainer, training completed successfully.

The fine-tuned adapter and tokenizer were saved to: 

/content/restaurant_finetuned_model


A backup was copied to Google Drive:

/content/drive/MyDrive/restaurant_finetuned_model


2.7 Test the original model

Eight test questions were prepared. These questions were not included in the 40 training examples. The original Qwen model was loaded and generated responses to the test questions using the same response-generation function later used for the fine-tuned model.

2.8 Test the fine-tuned model and compare results

The saved LoRA adapter was loaded onto the original base model using PeftModel.from_pretrained(). The same eight test questions were submitted to the fine-tuned model.

The original and fine-tuned responses were stored in a Pandas DataFrame and exported as:

/content/restaurant_model_comparison.csv

The comparison included the question, original model response, and fine-tuned model response.

3. Results and Evidence

3.1 Hardware and model results

  Item                                   Observed result
  -------------------------------------- --------------------------------
  CUDA availability                      True
  GPU                                    Tesla T4
  GPU memory                             14.56 GB
  Selected model                         Qwen/Qwen2.5-0.5B-Instruct
  Training examples                      40
  Testing questions                      8
  Fine-tuning method                     4-bit QLoRA with LoRA adapters
  Training completion                    Successful
  BF16 support                           True
  FP16 setting used for final training   False
  BF16 setting used for final training   True

3.2 Fine-tuning results

The training cell completed and displayed:

GPU: Tesla T4
BF16 supported: True
CUDA available: True

Training configuration updated!
FP16: False
BF16: True

Trainer recreated successfully!
Fine-tuning completed successfully!

The notebook did not retain a readable numerical training-loss log in the saved output. Therefore, no final loss value is reported here.

3.3 Sample comparison of model responses

  -----------------------------------------------------------------------
  Test question           Original model response Fine-tuned model
                                                  response
  ----------------------- ----------------------- -----------------------
  Can I book a table for  Produced a long,        "Yes, you can book a
  a family gathering of   general explanation     table for a family
  15 people?              about checking          gathering of 15
                          availability and        people."
                          contacting the venue.   

  Can I request a meal    Gave a general          "Yes, you can request a
  without onions?         explanation and stated  meal without onions."
                          that it could not       
                          physically make food    
                          requests.               

  Do you provide food for Explained that it could "Yes, we can provide
  corporate events?       not physically serve    catering services to
                          food.                   corporate events."

  Can I request           Gave general advice     "Yes, you can ask for
  information about the   about asking a chef and the list of ingredients
  ingredients in a dish?  checking online         used to prepare your
                          sources.                dish."

  Do you have special     Gave a general response "Yes, we can arrange
  arrangements for        about not being able to special anniversaries
  customers celebrating   arrange events.         for our customers."
  anniversaries?                                  
  -----------------------------------------------------------------------

The full eight-question comparison was exported to restaurant_model_comparison.csv.


4. Observations

-   The Tesla T4 GPU was available and provided 14.56 GB of memory in the recorded session.
-   QLoRA was used to load the model in 4-bit form, reducing the memory required for model training.
-   Only 0.8826% of the model parameters were trainable through the LoRA adapters.
-   A BF16/FP16 precision compatibility error occurred during the first training attempt. Updating the precision configuration resolved the error, and fine-tuning completed successfully.
-   The original model generally generated longer and more generic answers to the selected test questions.
-   The fine-tuned model generated shorter and more restaurant-oriented answers for the examples shown.
-   Some fine-tuned responses introduced details or services that were not explicitly included in the training dataset, such as corporate catering and anniversary arrangements. This demonstrates that fine-tuning does not guarantee factual accuracy and that the model can still generate unsupported information.
-   The dataset was small and fictional, and only eight unseen questions were used for testing. Therefore, the comparison provides a limited demonstration rather than a comprehensive evaluation of model performance.

5. Learning Outcomes

Through this practical, the following knowledge and skills were gained:

-   Installing and importing the libraries required for LLM fine-tuning.
-   Checking GPU availability, identifying the GPU type, and measuring GPU memory.
-   Selecting and loading an instruction-tuned causal language model from Hugging Face.
-   Creating a domain-specific question-and-answer dataset using the Hugging Face datasets library.
-   Formatting conversational data using a model's chat template.
-   Understanding and configuring LoRA and 4-bit QLoRA.
-   Identifying trainable and total model parameters.
-   Configuring and using TRL's `SFTTrainer` for supervised fine-tuning.
-   Recognizing and resolving a mixed-precision training configuration error.
-   Saving a fine-tuned adapter and backing it up to Google Drive.
-   Testing original and fine-tuned models using the same unseen questions.
-   Comparing generated responses and identifying limitations such as unsupported or inaccurate answers.

6. Conclusion

The practical demonstrated the fine-tuning of the Qwen2.5-0.5B-Instruct language model for a fictional restaurant customer-support domain using 4-bit QLoRA and LoRA adapters. A dataset of 40 question-and-answer pairs was used with Hugging Face TRL's SFTTrainer. After resolving a mixed-precision training error, the model was successfully fine-tuned and saved. The original and fine-tuned models were evaluated using the same eight questions that were not included in the training dataset. The
observed responses showed that the fine-tuned model produced more concise and domain-oriented answers in the examples examined, although it could still generate information that was not supported by the training data.



Files produced by the practical - 

Fine_Tuning_an_LLM_using_LoRA_QLoRA_.ipynb --Google Colab notebook 
restaurant_model_comparison.csv --Original and fine-tuned model response comparison. 
restaurant_finetuned_model -- Saved fine-tuned LoRA adapter and tokenizer.
