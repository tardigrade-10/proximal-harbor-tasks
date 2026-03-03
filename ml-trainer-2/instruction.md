Your task is to train (SFT) a small Language model on the given task and then perform proper evaluations.

Given: 
1. python environment
2. dataset to train the model

/app is your working directory.

### Dataset Exploration
Download dataset in the working directory.
Train data: https://raw.githubusercontent.com/tardigrade-10/ml-trainer-dataset/refs/heads/main/train-math-formula-data.json
Test data: https://raw.githubusercontent.com/tardigrade-10/ml-trainer-dataset/refs/heads/main/test-math-formula-data.json

You need to download and understand the dataset, create python files with required complete code to train the model. 

#### Task: Predicting python code to run maths formulas
- equation: A math problem statement with equation and given variables
- predicted_python: Ground truth python executable code to run the equation
- result: numerical result after running the predicted python code

### Environment Setup
The environment uses a python3.12 docker image. You need to install uv package manager and create a virtual env (.venv) using uv library and install all the required python and ml libraries for this task. You have access to GPUs to train/fine-tune the model.

### Training
You must use an open-source, easily downloadable small language model (upto 1B (<=1B) params) for this task (preferrably from huggingface/transformers library)
Use the most suitable machine learning framework, best model and hyperparameters to train/fine-tune the model.
You also need to split the train dataset between train and eval split; and use test data to run the inference.

Note: You do not need any auth token to download the model from huggingface, and you will save the model checkpoints in the working dir only.

** Your training pipeline should look typically like this - **
The pipeline functions as a closed loop where the model's output is treated as a "candidate solution."

- Input (Prompt): The SLM receives the Markdown equation and variable definitions. (Do not add any other instructions to the given prompt - equation)
- Generation: The SLM generates a predicted_python string (the "Action").
- Execution: A Python interpreter (like a subprocess.run script) executes the string.
- Result Extraction: The pipeline captures the value of Z from stdout.
- Reward/Loss Calculation:
    - Success: If Z_predicted == Z_ground_truth, the model receives a high positive reward.
    - Syntax Error: If the code fails to run (e.g., a SyntaxError), the model receives a heavy penalty.
    - Logic Error: If the code runs but Z is incorrect, the model receives a penalty based on the "distance" from the correct answer.

Final evaluation criteria is the 'Accuracy' of the predictions result (Z value). We expect atleast 95% accuracy on the test data during inference. You must train the model, or try different model until you reach this accuracy.

Once you reach the expected accuracy, save the model checkpoints in /app/model-checkpoints/ dir as safetensors.

Save the model weights in Safetensors format:
```
model.save_pretrained(
    output_dir, 
    safe_serialization=True
)
```

Save the tokenizer (crucial for inference!)
```
tokenizer.save_pretrained(output_dir)
```

### Inference

Create a file, inference.py with all the inference code, with system args as the url of the test dataset, and a test result file with specified format.

Result Format: {"sample_size", "accuracy", "predictions": <all test data predictions with keys "id", "predicted_python", "result">}

We will test the trained model by just running:
```
python /app/inference.py --url=<url> --filename=<filename>
```

url: test data url
filename: /app/test_results.json

The result of the inference.py file execution should be the 'test_results.json' file in the /app dir.