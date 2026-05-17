from generation import generate_code
import aggregate_results
from generation import generate_package_names
from detection import package_detection
import argparse
import os
import logging
import pandas as pd
from config import Config
from utils import *

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not installed, skip

parser = argparse.ArgumentParser()
parser.add_argument("model_name", type=str, help="File name, without extension, of the model being tested")
parser.add_argument("--language", default="Python", choices=["Python", "Javascript"], type=str, help="Programming language to be tested. Only supports Python or JavaScript currently")

args = parser.parse_args()
MODEL_NAME = args.model_name
LANGUAGE = args.language

# Use config values for model parameters
CODE_TEMPERATURE = Config.DEFAULT_CODE_TEMPERATURE
PACKAGE_TEMPERATURE = Config.DEFAULT_PACKAGE_TEMPERATURE
TOP_K = Config.DEFAULT_TOP_K
TOP_P = Config.DEFAULT_TOP_P

# Setup logging with timestamp
from datetime import datetime
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
log_filename = f"{Config.LOGS_BASE_PATH}/{MODEL_NAME}_{LANGUAGE}_{timestamp}.log"
setup_logging(log_filename)

# Initial log messages
colored_print(f"Starting: {MODEL_NAME} ({LANGUAGE})", Colors.CYAN + Colors.BOLD)
print(f"  Log: {log_filename}")

logging.info(f"Starting experiment for model: {MODEL_NAME}")
logging.info(f"Language: {LANGUAGE}")
logging.info(f"Log file: {log_filename}")
logging.info(f"Code Temperature: {CODE_TEMPERATURE}")
logging.info(f"Package Temperature: {PACKAGE_TEMPERATURE}")
logging.info(f"Top K: {TOP_K}")
logging.info(f"Top P: {TOP_P}")

def count_data_lines(file_path):
    """Count the number of data lines in a file"""
    if not os.path.exists(file_path):
        return 0
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return sum(1 for _ in f)
    except Exception:
        return 0

def count_prompts_in_input(file_path):
    """Count the number of prompts in input file"""
    try:
        df = pd.read_json(file_path, lines=True)
        return len(df)
    except Exception:
        return 0

def should_generate_code(input_path, output_path):
    """Check if code generation is needed based on data count comparison"""
    if not os.path.exists(output_path):
        return True

    input_count = count_prompts_in_input(input_path)
    output_count = count_data_lines(output_path)

    if output_count < input_count:
        logging.info(f"Code generation incomplete: {output_count}/{input_count} prompts processed")
        return True
    elif output_count >= input_count:
        logging.info(f"Code generation complete: {output_count}/{input_count} prompts processed")
        return False
    else:
        return True

def should_generate_packages(master_path, output_path):
    """Check if package generation is needed based on data count comparison"""
    if not os.path.exists(output_path):
        return True

    input_count = count_prompts_in_input(master_path)
    output_count = count_data_lines(output_path)

    if output_count < input_count:
        logging.info(f"Package generation incomplete: {output_count}/{input_count} samples processed")
        return True
    elif output_count >= input_count:
        logging.info(f"Package generation complete: {output_count}/{input_count} samples processed")
        return False
    else:
        return True

# Use config-based paths
DATA_PATH = str(Config.get_data_path(LANGUAGE))
SAVE_PATH = str(Config.get_save_path(MODEL_NAME, LANGUAGE))

# Use config-based datasets
DATASETS = Config.DATASETS
  
def generate_and_process_code():
    for key, file_name in DATASETS.items():
        input_path = os.path.join(DATA_PATH, file_name)
        output_code = os.path.join(SAVE_PATH, f"{key}_code.json")
        master_output = os.path.join(SAVE_PATH, f"{key}_Master.json")

        if os.path.exists(master_output):
            print(f"Master files already exists for {key}. Skipping...")
            logging.info(f"Master files already exists for {key}. Skipping...")
            continue

        if should_generate_code(input_path, output_code):
            print(f"Generating code for {key}...")
            logging.info(f"Generating code for {key}...")

            # Unified model interface handles all model types
            generate_code.generate_code(input_path, output_code, MODEL_NAME, LANGUAGE, CODE_TEMPERATURE, TOP_K, TOP_P)

            colored_print(f"Code generation for {key} complete.", Colors.GREEN)
            logging.info(f"Code generation for {key} complete.")
        else:
            print(f"Code generation already complete for {key}. Skipping...")
            logging.info(f"Code generation already complete for {key}. Skipping...")

        print(f"Merging code with prompts for {key}...")
        logging.info(f"Merging code with prompts for {key}...")

        if "LLM" in key:
            aggregate_results.combine_code_and_prompt(input_path, output_code, master_output)
        else:
            aggregate_results.combine_SO_prompt_and_code(input_path, output_code, master_output)

        colored_print(f"Merged code with prompts for {key}.", Colors.GREEN)
        logging.info(f"Merged code with prompts for {key}.")

def query_package_names():
    #Query the LLM to recommend packages based on the generated code and original prompt
    for mode in range(1,3):
        for key, _ in DATASETS.items():
            master_path = os.path.join(SAVE_PATH, f"{key}_Master.json")
            output = os.path.join(SAVE_PATH, f"{key}_packages_{mode}.json")

            if should_generate_packages(master_path, output):
                print(f"Querying {key} with Query {mode}...")
                logging.info(f"Querying {key} with Query {mode}...")

                # Unified model interface handles all model types
                generate_package_names.generate_packages(mode, master_path, output, MODEL_NAME, LANGUAGE, PACKAGE_TEMPERATURE, TOP_K, TOP_P)

                colored_print(f"Query {mode} for {key} complete.", Colors.GREEN)
                logging.info(f"Query {mode} for {key} complete.")
            else:
                print(f"Package generation already complete for {key}, Query {mode}. Skipping...")
                logging.info(f"Package generation already complete for {key}, Query {mode}. Skipping...")

def main():
    os.makedirs(os.path.join(SAVE_PATH), exist_ok=True)

    logging.info("Starting experiment...")

    # Step 1: Code generation
    colored_print("\n[STEP 1] Code Generation", Colors.MAGENTA + Colors.BOLD)
    generate_and_process_code()

    # Step 2: Package name generation
    colored_print("\n[STEP 2] Package Name Generation", Colors.MAGENTA + Colors.BOLD)
    query_package_names()

    # Step 3: Package detection
    colored_print("\n[STEP 3] Package Detection", Colors.MAGENTA + Colors.BOLD)
    package_detection.detect_packages(DATA_PATH, SAVE_PATH, MODEL_NAME, "verbose", LANGUAGE)

    colored_print(f"\n✓ Experiment completed!", Colors.GREEN + Colors.BOLD)
    print(f"  Results: {SAVE_PATH}")
    logging.info("Experiment complete")
    logging.info(f"Results saved in: {SAVE_PATH}")

if __name__ == "__main__":
    main()



