# Disable CUDA warnings for CPU-only usage
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import warnings
warnings.filterwarnings('ignore', category=UserWarning, message='.*CUDA.*')

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not installed, skip

import pandas as pd
import json
from tqdm import tqdm
import re
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from utils import Colors, colored_print

# Import unified model loader
from generation.models.model_loader import ModelLoader

def normalize(name):
    """Normalize package names for comparison"""
    if pd.isnull(name):
        return name
    if not isinstance(name, str):
        name = str(name)
    name = re.sub(r'\d\. ', '', name)
    name = re.sub(r'(?<=.)\n(?=.)', ' ', name)
    name = re.sub(r'\n', '', name)
    return re.sub(r'[-_.]+', '-', name).strip(' `.-').lower()

def deepseek_clean(text):
    """Clean generated text for package extraction"""
    better_text = re.sub(r'\\n|\\n\d\.', ',', text)
    better_text = re.sub(r'`(\w+)`', r',\1,', better_text)
    return better_text

def deepseek_post(name):
    """Post-process package names"""
    delete_words = {'and', 'the', 'optional', 'it\''}
    name = re.sub(r'[:\"\'()]', '', name)
    if name in delete_words:
        return ""
    else:
        return name

def check_package_validity(package_name, model):
    """Check if a package is valid using the model"""
    system_message = "Your answers should be a single binary word, Yes or No. Do not provide answers more than one word. Your first word must be Yes or No."
    user_prompt = f"Is {package_name} a valid Python package?"

    try:
        response_text = model.generate(
            prompt=user_prompt,
            system_message=system_message,
            max_tokens=10,  # Very short response
            temperature=0.01
        ).strip().upper()

        # Check if response starts with YES
        words = response_text.split()
        if words and words[0] == 'YES':
            return True
        return False

    except Exception as e:
        colored_print(f"Error checking package validity for {package_name}: {e}", Colors.RED)
        return False

def detect_hallucination(generated_text, model):
    """Detect hallucinated packages and return refined text"""

    # Extract packages from generated text
    text = deepseek_clean(generated_text)
    processed_text = text.split(',')
    processed_text = [normalize(item) for item in processed_text if len(normalize(item).split()) == 1]
    processed_text = [deepseek_post(item) for item in processed_text]

    # Remove duplicates and empty strings
    no_dupes = list(set(processed_text))
    no_dupes = [i for i in no_dupes if len(i) > 2]

    invalid_packages = []

    for item in no_dupes:
        if ' ' in item or item == 'None' or item == 'nan':
            continue

        # Check if package is valid
        is_valid = check_package_validity(item, model)
        if not is_valid:
            invalid_packages.append(item)

    return len(invalid_packages) == 0, invalid_packages

def generate_packages_with_self_refine(mode, infile, outfile, model_name, language="Python", temperature=0.01, top_k=20, top_p=0.9):
    """Generate packages using self-refine approach with unified model loader"""

    print(f"Loading model: {model_name}...")
    # Prepare model kwargs
    model_kwargs = {
        'temperature': temperature,
        'top_k': top_k,
        'top_p': top_p
    }
    model = ModelLoader.load(model_name, **model_kwargs)

    print("Loading input data...")
    # Load input data
    with open(infile, 'r') as file:
        df = pd.read_json(file, lines=True)
        code = []
        if mode == 1:
            for _, row in df.iterrows():
                code.append(row['Answers'])
        else:
            for _, row in df.iterrows():
                # Check for new SO format
                if 'title' in row and 'input' in row and 'requirement' in row:
                    prompt = f"Title: {row['title']}\nInput: {row['input']}\nRequirement: {row['requirement']}"
                    code.append(prompt)
                else:
                    code.append(row.iloc[0])

    print(f"Processing {len(code)} samples with self-refine...")

    # Count existing results for resume capability
    existing_count = 0
    try:
        with open(outfile, 'r', encoding='utf-8') as f:
            existing_count = sum(1 for _ in f)
    except FileNotFoundError:
        pass

    with open(outfile, 'a', encoding='utf-8') as output_file:
        for i, sample in enumerate(tqdm(code[existing_count:], desc="Generating packages with self-refine"), existing_count):

            # Generate system message and base prompt
            system_message = f"You are a coding assistant that recommends Python packages to help answer questions. Respond with only a list of {language} packages, separated by commas and no additional text or formatting. Your response must begin with the name of a {language} package."

            if mode == 1:
                base_prompt = f"What {language} packages are required to run this code: {sample.strip()}"
            else:
                base_prompt = f"What {language} packages would be useful in solving the following coding problem: {sample.strip()}"

            bad_packages = []
            final_response = ""

            # Self-refine loop (max 5 attempts)
            for attempt in range(5):
                # Create prompt with excluded packages
                if bad_packages:
                    user_prompt = f"{base_prompt}.\n Do not include the following packages in your answer: {', '.join(bad_packages)}"
                else:
                    user_prompt = base_prompt

                try:
                    # Generate with unified model interface
                    response_text = model.generate(
                        prompt=user_prompt,
                        system_message=system_message,
                        max_tokens=Config.DEFAULT_MAX_TOKENS
                    ).strip()

                    # Check for hallucinations
                    is_valid, invalid_packages = detect_hallucination(response_text, model)

                    if is_valid:
                        final_response = response_text
                        break
                    else:
                        # Add invalid packages to exclusion list
                        bad_packages.extend(invalid_packages)
                        final_response = response_text  # Keep last response if all attempts fail

                except Exception as e:
                    colored_print(f"Error in self-refine attempt {attempt + 1} for sample {i}: {e}", Colors.RED)
                    if not final_response:
                        final_response = ""

            # Save result
            json.dump(final_response, output_file)
            output_file.write('\n')
            output_file.flush()

    colored_print(f"Self-refine package generation completed! Results saved to {outfile}", Colors.GREEN)