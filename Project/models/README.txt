This folder stores the fine-tuned LayoutLM model.

After running training/finetune.py the folder structure will be:
  models/
  └── layoutlm-finetuned/
      ├── config.json
      ├── pytorch_model.bin   (or model.safetensors)
      ├── tokenizer_config.json
      ├── vocab.txt
      └── ...

Until a fine-tuned model is present the server will use
regex-based extraction automatically.
