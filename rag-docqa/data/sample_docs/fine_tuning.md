# Fine-Tuning Language Models

Fine-tuning adapts a pretrained model to a specific task using a smaller labelled dataset. Full fine-tuning updates every weight, which is expensive for large models because the optimiser must store extra state for each parameter.

Parameter-efficient fine-tuning methods update only a small number of parameters. LoRA, which stands for Low-Rank Adaptation, freezes the original weights and learns two small matrices whose product is added to selected weight matrices, typically the attention projections. With a rank of 8, LoRA often trains less than one percent of the parameters while reaching accuracy close to full fine-tuning.

QLoRA goes further by loading the frozen base model in 4-bit precision, which allows models with billions of parameters to be fine-tuned on a single consumer GPU.

Overfitting is the main risk when the dataset is small. Useful defences include early stopping based on validation loss, weight decay, dropout, and keeping the learning rate low, for example 2e-5 for full fine-tuning of BERT-sized models or 2e-4 for LoRA adapters.

Evaluation should use a held-out test set that is never used for model selection. For classification, report accuracy together with macro F1, because accuracy alone can hide poor performance on minority classes.
