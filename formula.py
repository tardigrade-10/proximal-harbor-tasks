import json
import uuid
import subprocess

from transformers import AutoModelForCausalLM, AutoTokenizer

def main(dataset):

    for i, item in enumerate(dataset):
        try:
            result = subprocess.run(
                [item["predicted_python"]],
                shell=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            # add the result number to the "result" key in the dataset item
            item["result"] = float(result.stdout.strip())
            print(f"[{i+1}/{len(dataset)}] {item['equation']} = {result.stdout}")
        
        except subprocess.TimeoutExpired:
            print(f"Timeout expired for {item['equation']}")
            item["result"] = None
            continue
        except subprocess.CalledProcessError:
            print(f"Error for {item['equation']}")
            item["result"] = None
            continue
        except Exception as e:
            print(f"Error for {item['equation']}: {e}")
            item["result"] = None
            continue
    
    return dataset

def main2():
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    #save safetensors
    model.save_pretrained("./model-checkpoints", safe_serialization=True)
    tokenizer.save_pretrained("./model-checkpoints")

if __name__ == "__main__":

    # with open("heldout-test-math-formula-data.json", "r") as f:
    #     dataset = json.load(f)
    # # run the main function with the dataset
    # dataset_with_result = main(dataset)

    # # save the dataset to a new file
    # with open("heldout-test-math-formula-data.json", "w") as f:
    #     json.dump(dataset_with_result, f, indent=4)

    # # add uuid to each item
    # for item in dataset:
    #     item["id"] = str(uuid.uuid4())

    # # # save the dataset to a new file
    # with open("heldout-test-math-formula-data.json", "w") as f:
    #     json.dump(dataset, f, indent=4)

    main2()
