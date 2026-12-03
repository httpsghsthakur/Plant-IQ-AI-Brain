# Local image model training

PlantIQ uses open-source ML libraries and project-trained weights. The image trainer initializes EfficientNetB0 from random weights. Inference reads model files from the local filesystem. The advisor is rule-based and uses existing nursery services.

Prepare locally available, authorized images under `train/`, `val/`, and `test/` with matching class folders such as `Walnut___healthy`. Keep the test split independent by grouping images of the same plant together. For field evaluation, also separate the batches, time windows, or nurseries that will be unseen in deployment.

```bash
python training/train_tf_cnn.py --data_dir path/to/local-images --output_dir training_output/walnut-run
python training/evaluate_tf_cnn.py --data_dir path/to/local-images --model_dir training_output/walnut-run
```

The trainer saves a model, ordered labels, training history, and a provenance manifest. The manifest binds the checkpoint and labels to their file hashes. Use bundles from a trusted PlantIQ training environment and retain the training and evaluation records. After review, set `PLANTIQ_VISION_MODEL_DIR` to the chosen bundle directory and restart the API. Training does not activate any artifact automatically.

The legacy TensorFlow checkpoints under `trained_models/disease_vision_tf` belong to the historical ImageNet transfer-learning pipeline. The API selects only the configured PlantIQ bundle, and legacy artifacts lack the required provenance. Until a PlantIQ model is available, image inference returns an abstention and the other operational features remain available.
