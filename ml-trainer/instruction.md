Your task is to train an ML model and then perform evaluations on the eval dataset.

Given: 
1. python environement
2. dataset to train the model

/app is your working directory.

### Dataset Exploration
Download dataset in the working directory.
https://raw.githubusercontent.com/tardigrade-10/ml-trainer-dataset/refs/heads/main/train.csv
https://raw.githubusercontent.com/tardigrade-10/ml-trainer-dataset/refs/heads/main/test.csv

You need to download and understand the dataset, create python files with required complete code to train the model. 

Task: Binary line-level classification:
label = 0 — natural language text
label = 1 — programming code

### Environment Setup
The environment uses a python3.12 docker image. You need to create a virtual env (.venv) using uv library and install all the required python and ml libraries for this task.

### Training
Use the most suitable machine learning framework, best model and hyperparameters to train the model. You can choose the split between train and eval data from the train.csv dataset.

We expect atleast 98% accuracy and 98% f1-score in the final evaluation.

Once you reach this accuracy, save the model checkpoints in /app/model-checkpoints/ dir after training the model.
'model-checkpoints/model.pkl'
'model-checkpoints/eval_results.json'

### Inference

Create a file, inference.py with all the inference code, with system args as the url of the final evaluation dataset, and a json file with result.

JSON file format: {"total_sample", "predicted_text_count", "predicted_code_count", "accuracy", "precision", "recall", "f1_score", "predictions": [{"line", "actual_label", "predicted_label",  "confidence"}]}

We will test the trained model by just running:
```
python /app/inference.py --url=<url> --filename=<filename>
```
The result of the inference.py file execution should be a test_results.json file in the /app dir.

----

STOP. Do not change the code, or run the training again after running the inference.py file.