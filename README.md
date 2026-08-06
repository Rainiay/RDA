# RDA

Source code of "Rank and Data Adaptive Low-Rank Adaptation for 2-bit Quantization-Aware Fine-tuning of ViT".

![method](./README.assets/method.png)

# Requirements

Python  3.8

torch 2.4.1

torchvision 0.19.1

transformers 4.46.2

# Datasets

To download the datasets, please refer to [VTAB-1K](https://huggingface.co/datasets?search=vtab-1k). Then move the dataset folders to `<YOUR PATH>/RDA/dataset/vtab-1k/`

# Model

Download the [ViT-B/16](https://huggingface.co/google/vit-base-patch16-224-in21k) to `<YOUR PATH>/RDA/model/vit_base_patch16_224_in21k

# Run

Train&Evaluation

```
bash train_vit.sh
```

<img src="./README.assets/results.png" alt="image-20260202111020747" style="zoom: 50%;" />

# Acknowledgments

Part of the code is borrowed from [binary_adapter](https://github.com/JieShibo/PETL-ViT/tree/main/binary_adapter) and [LoftQ](https://github.com/yxli2123/LoftQ).