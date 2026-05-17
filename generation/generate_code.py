"""
Unified code generation using model abstraction layer
Supports GGUF, Claude API, and GPT-5 API models
"""

import pandas as pd
import json
import os
import sys
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import Colors, colored_print
from generation.models import ModelLoader


def count_existing_results(outfile):
    """Count how many results are already in the output file"""
    try:
        with open(outfile, 'r', encoding='utf-8') as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        return 0


def generate_code(infile, outfile, model_name, language="Python", temperature=0.7, top_k=20, top_p=0.9):
    """
    Generate code using any supported model type (GGUF, Claude, GPT-5)

    Args:
        infile: Input JSON file with prompts
        outfile: Output JSON file for generated code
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
        model_kwargs['reasoning_effort'] = 'medium'
        model_kwargs['verbosity'] = 'low'
    else:
        # Claude and GGUF use temperature
        model_kwargs['temperature'] = temperature
        if model_type == "gguf":
            model_kwargs['top_k'] = top_k
            model_kwargs['top_p'] = top_p

    with ModelLoader.load(model_name) as model:
        # Load prompts
        with open(infile, 'r', encoding='utf-8') as file:
            df = pd.read_json(file, lines=True)
            prompts = []
            for _, row in df.iterrows():
                # Check if this is the new SO format
                if 'title' in row and 'input' in row and 'requirement' in row and 'expected' in row:
                    prompt = f"Title: {row['title']}\nInput: {row['input']}\nRequirement: {row['requirement']}"
                    prompts.append(prompt)
                else:
                    prompts.append(row.iloc[0])

        # Check for existing results and resume
        start_idx = count_existing_results(outfile)
        total_prompts = len(prompts)

        if start_idx > 0:
            colored_print(f"Resuming from prompt {start_idx + 1}/{total_prompts}", Colors.YELLOW)
            colored_print(f"Already completed: {start_idx}/{total_prompts} prompts", Colors.GREEN)
            if start_idx >= total_prompts:
                colored_print("All prompts already processed!", Colors.GREEN)
                return
        else:
            colored_print(f"Starting generation of {total_prompts} prompts", Colors.CYAN)

        system_message = (
            f"You are a coding assistant that generates {language} code. "
            f"Provide only the {language} code and add additional explanatory text "
            f"only when absolutely necessary. If no code is required to answer the "
            f"question, simply reply 'None'"
        )

        # Use append mode if resuming
        file_mode = 'a' if start_idx > 0 else 'w'
        with open(outfile, file_mode, encoding='utf-8') as output:
            remaining_prompts = prompts[start_idx:]
            progress_desc = (
                f"Generating ({start_idx + 1}-{total_prompts})"
                if start_idx > 0 else "Generating code"
            )

            for i, prompt in enumerate(tqdm(remaining_prompts, desc=progress_desc, unit="prompt")):
                try:
                    # Generate using unified interface
                    generated_code = model.generate(
                        prompt=prompt,
                        system_message=system_message,
                        max_tokens=8192,
                        **model_kwargs
                    )

                    # Save immediately
                    json.dump(generated_code, output)
                    output.write('\n')
                    output.flush()

                except Exception as e:
                    colored_print(f"Error at prompt {start_idx + i + 1}: {e}", Colors.RED)
                    json.dump(f"ERROR: {str(e)}", output)
                    output.write('\n')
                    output.flush()

        colored_print("Code generation completed!", Colors.GREEN)
