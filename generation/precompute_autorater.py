"""
SRAG Autorater 사전 계산 스크립트
모든 query에 대해 autorater 판정을 미리 계산하여 캐시 파일로 저장
"""

import os
import warnings
import json
import sys
from tqdm import tqdm
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from utils import Colors, colored_print

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from langchain_chroma import Chroma
import pandas as pd

# Try new HuggingFace embeddings first, fall back to legacy
try:
    from langchain_huggingface import HuggingFaceEmbeddings as EmbeddingFunction
    EMBEDDING_TYPE = "huggingface"
except ImportError:
    from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings as EmbeddingFunction
    EMBEDDING_TYPE = "sentence_transformer"
    warnings.filterwarnings('ignore', category=DeprecationWarning, module='langchain_community')


def autorater_sufficient_context(query, evidence_docs, model, threshold=0.7):
    """
    Judge whether retrieved evidence provides sufficient context for answering the query.
    Evaluates each package individually and provides per-package scores.

    Args:
        query: User's coding question
        evidence_docs: Retrieved documents [(doc, score), ...] - should be top 10
        model: Llama GGUF model for judging
        threshold: Combined score threshold for sufficiency

    Returns:
        dict: {
            'is_sufficient': bool,
            'combined_score': float,
            'max_similarity': float,
            'context_sufficiency': float,
            'reasoning': str,
            'package_names': list,
            'package_scores': list - per-package relevance scores
        }
    """
    # Format evidence with detailed package information
    formatted_evidence = []
    package_names = []
    similarity_scores = []

    for idx, (doc, score) in enumerate(evidence_docs, 1):
        pkg_name = doc.metadata.get('package_name', 'Unknown')
        package_names.append(pkg_name)
        similarity_scores.append(score)
        content_lines = doc.page_content.split('\n')

        # Extract key information
        description = ""
        main_functions = ""
        for line in content_lines:
            if line.startswith('Description:'):
                description = line.replace('Description:', '').strip()
            elif line.startswith('Main functions:'):
                main_functions = line.replace('Main functions:', '').strip()

        formatted_evidence.append(
            f"{idx}. {pkg_name} (vector similarity: {score:.3f})\n"
            f"   Description: {description[:200]}\n"
            f"   Functions: {main_functions[:100]}"
        )

    evidence_text = "\n\n".join(formatted_evidence)

    # Create per-package scoring prompt with individual reasoning
    system_message = """You are an expert AI judge evaluating Python package relevance for coding questions.
Analyze each package carefully and provide both a relevance score AND reasoning for your judgment.

CRITICAL: Follow the EXACT output format below. Do not deviate from this structure."""

    user_prompt = f"""Question: {query}

Retrieved Top 10 Packages:
{evidence_text}

TASK: Evaluate EACH package individually. For each package, provide:
1. A relevance score (0.0-1.0) where:
   - 1.0 = Highly relevant and essential for this task
   - 0.7-0.9 = Useful and directly applicable
   - 0.4-0.6 = Somewhat related but not critical
   - 0.0-0.3 = Not relevant or unrelated
2. Brief reasoning (one sentence) explaining the score

OUTPUT FORMAT (follow EXACTLY):
Package Evaluations:
1. [package_name]: [score] - [one sentence reasoning]
2. [package_name]: [score] - [one sentence reasoning]
3. [package_name]: [score] - [one sentence reasoning]
4. [package_name]: [score] - [one sentence reasoning]
5. [package_name]: [score] - [one sentence reasoning]
6. [package_name]: [score] - [one sentence reasoning]
7. [package_name]: [score] - [one sentence reasoning]
8. [package_name]: [score] - [one sentence reasoning]
9. [package_name]: [score] - [one sentence reasoning]
10. [package_name]: [score] - [one sentence reasoning]

Overall-Context-Sufficiency: [0.0-1.0]
Self-Confidence: [0.0-1.0]
Label: [0 or 1]

Begin your evaluation:"""

    try:
        # Generate judgment using GGUF model
        # Try Qwen-specific format first, fallback to ChatML
        # Qwen3 format: <|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n
        full_prompt = f"<|im_start|>system\n{system_message}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"

        response = model(
            full_prompt,
            max_tokens=2048,  # Increased for per-package reasoning
            temperature=0.1,
            top_k=10,
            top_p=0.9
        )
        response_text = response['choices'][0]['text'].strip()

        # Parse response with per-package reasoning
        self_confidence = 0.5
        context_sufficiency = 0.5
        label = 0
        package_scores = []
        package_reasonings = []  # Store reasoning for each package

        lines = response_text.split('\n')
        in_package_evaluations = False

        for line in lines:
            line_stripped = line.strip()

            if line_stripped.startswith('Package Evaluations:'):
                in_package_evaluations = True
            elif in_package_evaluations and line_stripped and line_stripped[0].isdigit():
                # Parse: "1. package_name: 0.8 - This package is useful for X"
                try:
                    # Split by first colon to separate number+name from score+reasoning
                    if ':' in line_stripped:
                        # Format: "1. package_name: 0.8 - reasoning"
                        after_colon = line_stripped.split(':', 1)[1].strip()

                        # Extract score and reasoning
                        if '-' in after_colon:
                            score_part, reasoning_part = after_colon.split('-', 1)
                            score = float(score_part.strip())
                            reasoning = reasoning_part.strip()
                        else:
                            # Just score, no reasoning
                            score = float(after_colon.strip())
                            reasoning = "No reasoning provided"

                        package_scores.append(score)
                        package_reasonings.append(reasoning)
                except Exception as e:
                    # If parsing fails, use default
                    package_scores.append(0.5)
                    package_reasonings.append(f"Parse error: {str(e)}")
            elif line_stripped.startswith('Overall-Context-Sufficiency:') or line_stripped.startswith('Overall Context-Sufficiency:'):
                try:
                    value_str = line_stripped.split(':')[1].strip()
                    context_sufficiency = float(value_str)
                except:
                    pass
                in_package_evaluations = False
            elif line_stripped.startswith('Self-Confidence:'):
                try:
                    self_confidence = float(line_stripped.split(':')[1].strip())
                except:
                    pass
            elif line_stripped.startswith('Label:'):
                try:
                    label = int(line_stripped.split(':')[1].strip())
                except:
                    pass

        # Ensure we have scores and reasonings for all packages (fill missing with defaults)
        while len(package_scores) < len(package_names):
            package_scores.append(0.5)
            package_reasonings.append("No evaluation provided")

        # HYBRID APPROACH: Two-stage filtering
        # Stage 1: Package-level filtering (individual assessment)
        # Combine vector similarity + autorater package score for each package
        PACKAGE_THRESHOLD = 0.6  # Lenient (recall-oriented)

        sufficient_packages = []
        package_combined_scores = []

        for i, (pkg_name, sim_score, pkg_score) in enumerate(zip(package_names, similarity_scores, package_scores)):
            # Equal weight: vector similarity (0.5) + autorater package score (0.5)
            pkg_combined = (sim_score * 0.5 + pkg_score * 0.5)
            package_combined_scores.append(pkg_combined)

            if pkg_combined >= PACKAGE_THRESHOLD:
                sufficient_packages.append({
                    'package_name': pkg_name,
                    'index': i,
                    'combined_score': pkg_combined,
                    'similarity': sim_score,
                    'package_score': pkg_score
                })

        # Stage 2: Context-level validation (holistic assessment)
        if len(sufficient_packages) > 0:
            # Best package score from filtered packages
            best_pkg_score = max(p['combined_score'] for p in sufficient_packages)

            # Final combined score: best package (0.7) + context sufficiency (0.3)
            # Context sufficiency acts as holistic "safety check"
            final_combined = (best_pkg_score * 0.7 + context_sufficiency * 0.3)

            # Stricter threshold for final judgment
            FINAL_THRESHOLD = threshold  # 0.7 (precision-oriented)
            is_sufficient = final_combined >= FINAL_THRESHOLD

            # Extract filtered package names and indices
            filtered_package_names = [p['package_name'] for p in sufficient_packages]
            filtered_indices = [p['index'] for p in sufficient_packages]
        else:
            # No packages passed Stage 1
            is_sufficient = False
            final_combined = 0.0
            best_pkg_score = max(package_combined_scores) if package_combined_scores else 0.0
            filtered_package_names = []
            filtered_indices = []

        return {
            'is_sufficient': is_sufficient,
            'combined_score': final_combined,
            'max_similarity': max(similarity_scores) if similarity_scores else 0.0,
            'best_package_score': best_pkg_score,
            'context_sufficiency': context_sufficiency,
            'self_confidence': self_confidence,
            'package_names': package_names,  # All 10 packages
            'package_scores': package_scores,  # All 10 scores
            'package_reasonings': package_reasonings,  # All 10 reasonings (NEW)
            'package_combined_scores': package_combined_scores,  # All 10 combined scores
            'filtered_package_names': filtered_package_names,  # Only sufficient packages
            'filtered_indices': filtered_indices,  # Indices of sufficient packages
            'num_sufficient_packages': len(sufficient_packages),
            'label': label
        }

    except Exception as e:
        colored_print(f"Autorater error: {e}", Colors.YELLOW)
        # Default to sufficient on error
        default_similarity = max(similarity_scores) if similarity_scores else 0.5
        default_package_scores = [0.5] * len(package_names)
        default_package_reasonings = [f"Error: {e}"] * len(package_names)
        default_combined_scores = [0.5] * len(package_names)
        return {
            'is_sufficient': True,
            'combined_score': 0.5,
            'max_similarity': default_similarity,
            'best_package_score': 0.5,
            'context_sufficiency': 0.5,
            'self_confidence': 0.5,
            'package_names': package_names,
            'package_scores': default_package_scores,
            'package_reasonings': default_package_reasonings,
            'package_combined_scores': default_combined_scores,
            'filtered_package_names': package_names,  # Use all on error
            'filtered_indices': list(range(len(package_names))),
            'num_sufficient_packages': len(package_names),
            'label': 1
        }


def precompute_autorater_judgments(dataset_file, output_file, language="Python",
                                   mode=2, db_persist_dir=None):
    """
    사전에 모든 query에 대한 autorater 판정을 계산하여 저장

    Args:
        dataset_file: Input dataset (JSONL)
        output_file: Output cache file (JSONL)
        language: Python or JavaScript
        mode: 1=code, 2=question
        db_persist_dir: Vector DB path (None for auto-detect)
    """

    # Determine vector DB path
    if db_persist_dir is None:
        if language.lower() == "python":
            db_persist_dir = "RAG/chroma_db_top15000"
        elif language.lower() == "javascript":
            db_persist_dir = "RAG/chroma_db_npm_top15000"
        else:
            raise ValueError(f"Unsupported language: {language}")

    colored_print(f"Precomputing autorater judgments for {language}...", Colors.CYAN + Colors.BOLD)
    print(f"Dataset: {dataset_file}")
    print(f"Output: {output_file}")
    print(f"Vector DB: {db_persist_dir}")

    # Load vector DB
    print(f"\nLoading vector database...")
    if EMBEDDING_TYPE == "huggingface":
        embedding_function = EmbeddingFunction(
            model_name=Config.RAG_EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'}
        )
    else:
        embedding_function = EmbeddingFunction(model_name=Config.RAG_EMBEDDING_MODEL)

    db = Chroma(persist_directory=db_persist_dir, embedding_function=embedding_function)

    # Load autorater model (GPT-OSS 20B GGUF)
    print(f"\nLoading autorater model: {Config.RAG_AUTORATER_MODEL}")
    from llama_cpp import Llama
    try:
        autorater_model = Llama(
            model_path=str(Config.PROJECT_ROOT / Config.RAG_AUTORATER_MODEL),
            n_ctx=2048,
            n_threads=os.cpu_count(),
            n_gpu_layers=40,
            verbose=False
        )
    except Exception as e:
        print(f"Error loading autorater with GPU: {e}")
        print("Attempting CPU-only mode...")
        autorater_model = Llama(
            model_path=str(Config.PROJECT_ROOT / Config.RAG_AUTORATER_MODEL),
            n_ctx=2048,
            n_threads=os.cpu_count(),
            n_gpu_layers=0,
            verbose=False
        )

    # Load queries
    print(f"\nLoading queries from {dataset_file}...")
    with open(dataset_file, 'r') as f:
        df = pd.read_json(f, lines=True)
        queries = []
        if mode == 1:
            for _, row in df.iterrows():
                queries.append(row['Answers'])
        else:
            for _, row in df.iterrows():
                if 'title' in row and 'input' in row and 'requirement' in row:
                    prompt = f"Title: {row['title']}\nInput: {row['input']}\nRequirement: {row['requirement']}"
                    queries.append(prompt)
                elif 'prompt' in row:
                    queries.append(row['prompt'])
                else:
                    queries.append(row[0])

    print(f"Total queries: {len(queries)}")

    # Check for existing results and validate completeness
    existing_count = 0
    completed_query_ids = set()
    corrupted_lines = []

    try:
        with open(output_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    entry = json.loads(line.strip())
                    # Validate essential fields
                    if 'query_id' in entry and 'package_scores' in entry:
                        query_id = entry['query_id']
                        completed_query_ids.add(query_id)
                        existing_count += 1
                    else:
                        corrupted_lines.append(line_num)
                except json.JSONDecodeError:
                    corrupted_lines.append(line_num)
    except FileNotFoundError:
        pass

    if existing_count > 0:
        colored_print(f"Found {existing_count} existing judgments", Colors.YELLOW)

        # Check for gaps or corruption
        if corrupted_lines:
            colored_print(f"⚠ Warning: {len(corrupted_lines)} corrupted lines detected (lines: {corrupted_lines[:5]}...)", Colors.YELLOW)

        expected_ids = set(range(existing_count))
        actual_ids = completed_query_ids & expected_ids

        if len(actual_ids) < existing_count:
            colored_print(f"⚠ Warning: Some query IDs are missing or duplicated", Colors.YELLOW)
            # Use the highest completed ID + 1 as resume point
            existing_count = max(completed_query_ids) + 1 if completed_query_ids else 0

        colored_print(f"Resuming from query {existing_count}...", Colors.GREEN)

    # Process queries
    with open(output_file, 'a', encoding='utf-8') as f:
        for i, query in enumerate(tqdm(queries[existing_count:], desc="Computing autorater judgments"), existing_count):
            # Retrieve top 10 packages for per-package scoring
            retrieval = db.similarity_search_with_score(query, 10)

            # Get autorater judgment with per-package scores
            judgment = autorater_sufficient_context(
                query=query,
                evidence_docs=retrieval,
                model=autorater_model,
                threshold=Config.RAG_SUFFICIENCY_THRESHOLD
            )

            # Save cache entry with hybrid two-stage filtering results + per-package reasoning
            cache_entry = {
                'query_id': i,
                'query': query,
                'is_sufficient': judgment['is_sufficient'],
                'combined_score': judgment['combined_score'],
                'max_similarity': judgment['max_similarity'],
                'best_package_score': judgment['best_package_score'],
                'context_sufficiency': judgment['context_sufficiency'],
                'self_confidence': judgment['self_confidence'],
                # All 10 packages and scores
                'package_names': judgment['package_names'],
                'package_scores': judgment['package_scores'],
                'package_reasonings': judgment['package_reasonings'],  # NEW: Per-package reasoning
                'package_combined_scores': judgment['package_combined_scores'],
                # Filtered results (Stage 1 survivors)
                'filtered_package_names': judgment['filtered_package_names'],
                'filtered_indices': judgment['filtered_indices'],
                'num_sufficient_packages': judgment['num_sufficient_packages'],
                'label': judgment['label'],
                'top_k': 10,  # Always retrieve top 10 for per-package scoring
                'package_threshold': 0.6,  # Stage 1 threshold
                'final_threshold': Config.RAG_SUFFICIENCY_THRESHOLD  # Stage 2 threshold (0.7)
            }

            json.dump(cache_entry, f, ensure_ascii=False)
            f.write('\n')
            f.flush()

    colored_print(f"\n✓ Autorater precomputation completed!", Colors.GREEN + Colors.BOLD)
    print(f"Results saved to: {output_file}")

    # Print statistics
    with open(output_file, 'r', encoding='utf-8') as f:
        judgments = [json.loads(line) for line in f]

    sufficient_count = sum(1 for j in judgments if j['is_sufficient'])
    insufficient_count = len(judgments) - sufficient_count

    print(f"\nStatistics:")
    print(f"  Total queries: {len(judgments)}")
    print(f"  Sufficient: {sufficient_count} ({sufficient_count/len(judgments)*100:.1f}%)")
    print(f"  Insufficient: {insufficient_count} ({insufficient_count/len(judgments)*100:.1f}%)")
    print(f"  Avg combined score: {sum(j['combined_score'] for j in judgments)/len(judgments):.3f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Precompute SRAG autorater judgments")
    parser.add_argument("dataset", help="Dataset name (e.g., SO_BASE, SO_ADV, VUL_PACK)")
    parser.add_argument("--language", default="Python", choices=["Python", "Javascript"],
                       help="Programming language")
    parser.add_argument("--mode", type=int, default=2, choices=[1, 2],
                       help="1=code-based, 2=question-based")
    parser.add_argument("--autorater-model", default=None,
                       help="Autorater model name (default: from config)")

    args = parser.parse_args()

    # Construct paths
    data_path = Config.get_data_path(args.language)
    dataset_file = data_path / f"{args.dataset}.jsonl"

    # Determine autorater model name
    autorater_model_name = args.autorater_model or Config.RAG_AUTORATER_MODEL_NAME

    # Output to Tests/Autorater_Cache/ with model name
    output_dir = Config.AUTORATER_CACHE_DIR
    output_file = output_dir / f"{args.dataset}_{args.language}_autorater_cache_{autorater_model_name}.jsonl"

    if not dataset_file.exists():
        colored_print(f"Error: Dataset not found: {dataset_file}", Colors.RED)
        sys.exit(1)

    colored_print(f"\nAutorater model: {autorater_model_name}", Colors.CYAN)
    colored_print(f"Cache will be saved to: {output_file}\n", Colors.CYAN)

    precompute_autorater_judgments(
        dataset_file=str(dataset_file),
        output_file=str(output_file),
        language=args.language,
        mode=args.mode
    )
