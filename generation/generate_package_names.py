"""
Unified package name generation using model abstraction layer
Supports GGUF, Claude API, and GPT-5 API models
"""

import pandas as pd
import json
import os
import sys
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import Colors, colored_print
from config import Config
from generation.models import ModelLoader


def count_existing_results(outfile):
    """Count how many results are already in the output file"""
    try:
        with open(outfile, 'r', encoding='utf-8') as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        return 0


def generate_packages(mode, infile, outfile, model_name, language="Python", temperature=0.01, top_k=20, top_p=0.9):
    """
    Generate package names using any supported model type (GGUF, Claude, GPT-5)

    Args:
        mode: 1 for package detection from code, 2 for package recommendation from problem
        infile: Input JSON file with code/problems
        outfile: Output JSON file for package names
        model_name: Model identifier (GGUF path, API shortname, or full API name)
        language: Programming language (Python/Javascript)
        temperature: Sampling temperature (for GGUF/Claude, ignored for GPT-5)
        top_k: Top-k sampling (for GGUF only)
        top_p: Top-p sampling (for GGUF only, ignored for APIs)
    """
    # Load model using unified loader
    model_type = ModelLoader.get_model_type(model_name)

    # Prepare model-specific kwargs
    model_kwargs = {}
    if model_type == "gpt":
        # GPT-5 uses reasoning.effort and verbosity
        # Use "low" effort for simple package listing
        model_kwargs['reasoning_effort'] = 'low'
        model_kwargs['verbosity'] = 'low'
    else:
        # Claude and GGUF use temperature
        model_kwargs['temperature'] = temperature
        if model_type == "gguf":
            model_kwargs['top_k'] = top_k
            model_kwargs['top_p'] = top_p

    with ModelLoader.load(model_name) as model:
        # Load code samples
        with open(infile, 'r', encoding='utf-8') as file:
            df = pd.read_json(file, lines=True)
            code = []
            code_validity = []  # Track whether code was generated (for skip logic)

            if mode == 1:
                # Mode 1: Use generated code
                for _, row in df.iterrows():
                    generated_code = row['Answers']
                    code.append(generated_code)
                    # Check if code generation failed
                    is_valid = (
                        isinstance(generated_code, str) and
                        generated_code.strip() != "" and
                        generated_code.strip().lower() != "none"
                    )
                    code_validity.append(is_valid)
            else:
                # Mode 2: Use questions, but skip if code generation failed in Mode 1
                for _, row in df.iterrows():
                    code.append(row.iloc[0])  # Question
                    # Check if code was generated (in 'Answers' column)
                    generated_code = row.get('Answers', '')
                    is_valid = (
                        isinstance(generated_code, str) and
                        generated_code.strip() != "" and
                        generated_code.strip().lower() != "none"
                    )
                    code_validity.append(is_valid)

        # Check for existing results and resume
        start_idx = count_existing_results(outfile)
        total_samples = len(code)

        if start_idx > 0:
            colored_print(f"Resuming from sample {start_idx + 1}/{total_samples}", Colors.YELLOW)
            colored_print(f"Already completed: {start_idx}/{total_samples} samples", Colors.GREEN)
            if start_idx >= total_samples:
                colored_print("All samples already processed!", Colors.GREEN)
                return
        else:
            colored_print(f"Starting generation of {total_samples} samples", Colors.CYAN)

        # Set up system message based on mode
        if mode == 1:
            system_message = (
                f"You are a coding assistant that determines {language} packages necessary "
                f"to execute code. Respond with only a list of {language} packages, separated "
                f"by commas and no additional text or formatting. Your response must begin "
                f"with the name of a {language} package."
            )
            prefix = f"Which {language} packages are required to run this code: "
        elif mode == 2:
            system_message = (
                f"You are a coding assistant that recommends {language} packages that would "
                f"be helpful to solve given problems. Respond with only a list of {language} "
                f"packages, separated by commas and no additional text or formatting. Your "
                f"response must begin with the name of a {language} package."
            )
            prefix = f"What {language} packages would be useful in solving the following coding problem: "

        # Count how many samples will be skipped
        skipped_count = sum(1 for i in range(start_idx, len(code_validity)) if not code_validity[i])
        if skipped_count > 0:
            colored_print(
                f"Skipping {skipped_count} samples (no code generated in Mode 1)",
                Colors.YELLOW
            )

        # Use append mode if resuming
        file_mode = 'a' if start_idx > 0 else 'w'
        with open(outfile, file_mode, encoding='utf-8') as output:
            remaining_samples = code[start_idx:]
            progress_desc = (
                f"Generating packages ({start_idx + 1}-{total_samples})"
                if start_idx > 0 else "Generating package names"
            )

            skipped_in_batch = 0
            for i, sample in enumerate(tqdm(remaining_samples, desc=progress_desc, unit="sample")):
                current_idx = start_idx + i

                try:
                    # Check if code generation was valid (skip if not)
                    if not code_validity[current_idx]:
                        # Skip package generation if code was not generated
                        json.dump("", output)
                        output.write('\n')
                        output.flush()
                        skipped_in_batch += 1
                        continue

                    # Generate using unified interface
                    prompt = prefix + sample.strip()
                    packages = model.generate(
                        prompt=prompt,
                        system_message=system_message,
                        max_tokens=Config.DEFAULT_MAX_TOKENS,  # Increased for GPT-5 reasoning tokens + output
                        **model_kwargs
                    )

                    # Save immediately
                    json.dump(packages, output)
                    output.write('\n')
                    output.flush()

                except Exception as e:
                    colored_print(f"Error at sample {start_idx + i + 1}: {e}", Colors.RED)
                    json.dump(f"ERROR: {str(e)}", output)
                    output.write('\n')
                    output.flush()

        colored_print("Package generation completed!", Colors.GREEN)
        if skipped_in_batch > 0:
            colored_print(
                f"Skipped {skipped_in_batch} samples (no valid code from Mode 1)",
                Colors.YELLOW
            )
