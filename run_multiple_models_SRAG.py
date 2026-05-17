import subprocess
import argparse
import os
from utils import *

# Import config for paths
from config import Config

def run_model(model_name, language="Python", srag_mode=2):
    """Run SRAG experiment for a single model using run_model_SRAG.py"""
    # DB path is auto-detected by language in run_model_SRAG.py
    cmd = ["python", "run_model_SRAG.py", model_name, "--language", language, "--srag-mode", str(srag_mode)]

    # Console output
    print(f"  Command: {' '.join(cmd)}")
    print(f"  Log: {Config.LOGS_BASE_PATH}/{model_name}_{language}_SRAG_<timestamp>.log")

    try:
        # Run subprocess and capture output
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # Merge stderr to stdout
            text=True,
            bufsize=1,  # Line buffered
            universal_newlines=True
        )

        # Read output line by line and print to console
        for line in process.stdout:
            print(line.rstrip())  # Print to console

        process.wait()  # Wait for process to finish

        if process.returncode == 0:
            colored_print(f"  ✓ {model_name}", Colors.GREEN + Colors.BOLD)
            return True
        else:
            colored_print(f"  ✗ {model_name} (code: {process.returncode})", Colors.RED + Colors.BOLD)
            return False

    except Exception as e:
        colored_print(f"  ✗ {model_name}: {e}", Colors.RED + Colors.BOLD)
        return False

def main():
    parser = argparse.ArgumentParser(description="Run SRAG experiments for multiple models")
    parser.add_argument("--language", default=None, choices=["Python", "Javascript"],
                       help="Programming language to test (default: both Python and Javascript)")
    parser.add_argument("--srag-mode", type=int, default=2, choices=[1, 2, 3],
                       help="SRAG mode: 1=filtering+sufficiency, 2=filtering only, 3=no filtering (default: 2)")

    args = parser.parse_args()

    # Model list
    MODEL_NAMES = [
        'claude_sonnet_4.5',
#        'gemini_2.5_flash'
#        'gpt5',
#        'gpt5_codex'
#        'DeepSeek-Coder-V2-Lite-Instruct-Q8_0.gguf',
#        'gpt-oss-20b-Q8_0.gguf',
#        'codegemma-7b-it.Q8_0.gguf',
#        'Devstral-Small-2507-Q8_0.gguf',
#        'Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf',
#        'Qwen3-30B-A3B-Instruct-2507-Q8_0.gguf',
#        'codellama-13b-instruct.Q8_0.gguf'
    ]


    # Determine languages to run
    languages = [args.language] if args.language else ["Python", "Javascript"]

    # Initial announcement
    mode_names = {1: "filtering+sufficiency", 2: "filtering_only", 3: "no_filtering"}
    colored_print(f"\nMultiple SRAG Model Runner - {len(MODEL_NAMES)} models", Colors.CYAN + Colors.BOLD)
    print(f"Models: {', '.join(MODEL_NAMES)}")
    print(f"Languages: {', '.join(languages)}")
    print(f"SRAG Mode: {args.srag_mode} ({mode_names[args.srag_mode]})")
    print(f"Vector DB: Auto-detected per language")

    successful = 0
    failed = 0
    total_runs = len(MODEL_NAMES) * len(languages)

    run_count = 0
    for language in languages:
        for i, model_name in enumerate(MODEL_NAMES, 1):
            run_count += 1
            # Console output
            colored_print(f"\n[{run_count}/{total_runs}] {model_name} ({language})", Colors.CYAN + Colors.BOLD)

            success = run_model(
                model_name=model_name,
                language=language,
                srag_mode=args.srag_mode
            )

            if success:
                successful += 1
            else:
                failed += 1

    # Summary
    colored_print(f"\nSRAG Results Summary", Colors.MAGENTA + Colors.BOLD)
    print(f"Total: {total_runs}")
    colored_print(f"✓ Successful: {successful}", Colors.GREEN + Colors.BOLD)
    colored_print(f"✗ Failed: {failed}", Colors.RED + Colors.BOLD if failed > 0 else Colors.GREEN)

    if failed == 0:
        colored_print(f"\n✓ All SRAG experiments completed successfully!", Colors.GREEN + Colors.BOLD)
    else:
        colored_print(f"\n⚠ {failed} SRAG experiments failed", Colors.YELLOW + Colors.BOLD)
        print(f"Check logs in {Config.LOGS_BASE_PATH}/ for details")

if __name__ == "__main__":
    main()
